"""
Effect Dispatcher - Central system for applying event effects.

This module provides a single entry point for applying effects to the game state,
handling all effect types consistently and safely.
"""

from typing import Any, Dict, List, Optional
import logging

from effect_schema import EffectV2, EffectType, OperatorType
from character_attribute_mapper import AttributeMapper
from runtime_recovery import WorldIntegrityError, note_attempt_failure
from actions import (
    apply_attribute_change, clamp_need_value, resolve_registered_actor,
    _resolve_action_entity, _validate_numeric_change,
)


def resolve_event_venue(manager, venue):
    """Return the live venue for an explicit object, registered name or UUID."""
    if venue is None or not callable(getattr(type(manager), "resolve_node", None)):
        return venue  # Standalone/legacy adapters lack a node registry.
    resolved, _ = _resolve_action_entity(manager, venue, "location")
    if hasattr(venue, "uuid") and resolved is not venue:
        raise ValueError("Event venue has been replaced")
    return resolved


class EffectDispatcher:
    """
    Central dispatcher for applying effects to game entities.
    
    This class provides a single, consistent interface for applying all types
    of effects, with proper error handling and logging.
    """
    
    def __init__(self, graph_manager=None):
        """
        Initialize the effect dispatcher.
        
        Args:
            graph_manager: Optional GraphManager instance for relationship effects
        """
        self.graph_manager = graph_manager
        self.applied_effects_log = []  # Track applied effects for debugging
    
    def apply_effect(
        self,
        effect: EffectV2,
        event: Any,
        context: Optional[Dict[str, Any]] = None,
        *,
        require_complete: bool = False,
    ) -> bool:
        """
        Apply a single effect to game entities.
        
        This is the main entry point for effect application. It routes the effect
        to the appropriate handler based on effect type.
        
        Args:
            effect: The effect to apply
            event: The event triggering this effect
            context: Optional context dictionary with additional data
            require_complete: For event receipts, accept intentional no-ops but
                fail on any unsuccessful attempted write. No rollback is implied.
            
        Returns:
            bool: Whether the effect applied, or completed without required
                writes when require_complete is set.
            
        Example:
            dispatcher = EffectDispatcher(graph_manager)
            effect = EffectV2(
                type=EffectType.ATTRIBUTE_CHANGE,
                targets=["participants"],
                attribute="happiness",
                change_value=10
            )
            success = dispatcher.apply_effect(effect, event)
        """
        try:
            # Validate the effect
            effect.validate()
            
            # Route to appropriate handler based on effect type
            if effect.type in (EffectType.ATTRIBUTE_CHANGE, EffectType.LOCATION_CHANGE):
                return self._apply_scalar_change(effect, event, context, require_complete)
            elif effect.type == EffectType.RELATIONSHIP_CHANGE:
                return self._apply_relationship_change(effect, event, context, require_complete)
            elif effect.type == EffectType.WORLD_STATE_CHANGE:
                return self._apply_world_state_change(effect, event, context)
            else:
                logging.error(f"Unknown effect type: {effect.type}")
                return False
                
        except WorldIntegrityError:
            raise
        except Exception as e:
            note_attempt_failure(e)
            logging.error(f"Error applying effect {effect.attribute}: {e}")
            return False

    def _effect_entities(self, effect, event, context, require_complete, node_type):
        """Resolve the target list once. An empty group is not a missed explicit target."""
        seen = set()
        for target in effect.targets:
            matches = self._resolve_targets(
                target, event, context, node_type=node_type if require_complete else None,
            )
            if require_complete and not matches and target not in ("participants", "location"):
                raise ValueError(f"No entity for effect target {target!r}")
            for entity in matches:
                if not require_complete or id(entity) not in seen:
                    seen.add(id(entity))
                    yield entity

    def _apply_scalar_change(
        self,
        effect: EffectV2,
        event: Any,
        context: Optional[Dict[str, Any]],
        require_complete: bool,
    ) -> bool:
        """Apply an attribute or location effect including any chained writes."""
        node_type = "location" if effect.type == EffectType.LOCATION_CHANGE else "character"
        entities = list(self._effect_entities(effect, event, context, require_complete, node_type))
        applied_count = 0
        for entity in entities:
            if not effect.should_apply(entity):
                logging.debug("Effect conditions not met for %s, skipping", entity)
                continue
            write_type = ("location" if require_complete and entity is getattr(event, "location", None)
                          else node_type)
            if not self._modify_entity_attribute(
                entity, effect.attribute, effect.change_value, effect.operator, node_type=write_type,
            ):
                if require_complete:
                    return False
                continue
            applied_count += 1
            if require_complete or node_type == "character":
                for attribute in effect.chain or ():
                    if not self._modify_entity_attribute(
                        entity, attribute, effect.change_value, effect.operator, node_type=write_type,
                    ) and require_complete:
                        return False
        if applied_count > 0:
            self._log_effect_application(effect, event, applied_count)
        return require_complete or applied_count > 0
    
    def _apply_relationship_change(
        self,
        effect: EffectV2,
        event: Any,
        context: Optional[Dict[str, Any]],
        require_complete: bool,
    ) -> bool:
        """Apply a relationship change effect between entities."""
        entities = list(self._effect_entities(effect, event, context, require_complete, "character"))
        if require_complete and len(entities) < 2:
            return True
        if not self.graph_manager:
            logging.warning("Cannot apply relationship effect: no graph_manager")
            return False
        
        # Legacy event descriptors express social standing in percentage points.
        standing_deltas = {"relationship_strength", "community_bond", "reputation",
                           "mutual_support", "romantic_interest", "relationship_depth"}
        if effect.attribute not in standing_deltas | {"tension", "trust"}:
            return False
        if effect.operator not in (OperatorType.ADD, OperatorType.SUBTRACT):
            return False
        points = effect.change_value
        if effect.operator == OperatorType.SUBTRACT:
            points = -points
        if effect.attribute == "tension":
            points = -points

        trust_change = {"trust_delta": points / 100} if effect.attribute == "trust" else {}
        impact = 0 if trust_change else points / 10
        applied_count = 0

        # Apply relationship changes between all pairs
        for i, entity1 in enumerate(entities):
            for entity2 in entities[i + 1:]:
                try:
                    # Check if edge exists
                    manager = self.graph_manager
                    lookup = getattr(type(manager), "_relationship_key", None)
                    exists = (lookup(manager, entity1, entity2) is not None if lookup is not None
                              else manager.G.has_edge(entity1, entity2))
                    if exists:
                        # Update the relationship
                        updated = self.graph_manager.update_character_character_edge(
                            entity1,
                            entity2,
                            impact_factor=1,
                            impact_value=impact,
                            **trust_change,
                        )
                        if require_complete and updated is False:
                            return False
                        applied_count += 1
                    else:
                        logging.debug(
                            f"No relationship edge between {entity1} and {entity2}"
                        )
                except WorldIntegrityError:
                    raise
                except Exception as e:
                    note_attempt_failure(e)
                    logging.error(
                        f"Error updating relationship between {entity1} and {entity2}: {e}"
                    )
                    if require_complete:
                        return False
        if applied_count > 0:
            self._log_effect_application(effect, event, applied_count)
        return require_complete or applied_count > 0
    
    def _apply_world_state_change(
        self,
        effect: EffectV2,
        event: Any,
        context: Optional[Dict[str, Any]]
    ) -> bool:
        """Apply a change to global world state."""
        # World state changes typically affect a global state object
        # This would integrate with a WorldState or similar system
        
        if context and "world_state" in context:
            world_state = context["world_state"]
            
            if self._modify_entity_attribute(
                world_state,
                effect.attribute,
                effect.change_value,
                effect.operator
            ):
                self._log_effect_application(effect, event, 1)
                return True
        else:
            logging.warning(
                "World state change effect applied but no world_state in context"
            )
        
        return False
    
    def _resolve_targets(
        self,
        target_spec: str,
        event: Any,
        context: Optional[Dict[str, Any]],
        *,
        node_type: Optional[str] = None,
    ) -> List[Any]:
        """
        Resolve a target specification to actual entities.
        
        Args:
            target_spec: Target specification string ("participants", "location", etc.)
            event: The event context
            context: Additional context
            
        Returns:
            List of resolved entities
        """
        entities = []
        
        if target_spec == "participants":
            # Get event participants
            if hasattr(event, 'participants'):
                entities = event.participants
        
        elif target_spec == "location":
            # Get event location
            if hasattr(event, 'location') and event.location:
                entities = [event.location]
        
        elif target_spec == "world":
            # Get world state if available
            if context and "world_state" in context:
                entities = [context["world_state"]]
        
        elif self.graph_manager:
            if node_type and callable(getattr(type(self.graph_manager), "resolve_node", None)):
                resolver = resolve_event_venue if node_type == "location" else resolve_registered_actor
                entities = [resolver(self.graph_manager, target_spec)]
            else:
                node = self.graph_manager.get_node(target_spec)
                if node:
                    entities = [node]
        
        return entities
    
    def _modify_entity_attribute(
        self,
        entity: Any,
        attribute: str,
        change_value: Any,
        operator: OperatorType,
        *,
        node_type: str = "character",
    ) -> bool:
        """
        Modify an attribute on an entity using the specified operator.
        
        Uses AttributeMapper to handle attribute name mapping and bounds checking
        for character attributes.
        
        Args:
            entity: The entity to modify
            attribute: The attribute name (may be a template/alias name)
            change_value: The value to apply
            operator: The operator to use (add, subtract, set, etc.)
            
        Returns:
            bool: True if modification was successful
        """
        try:
            # Get current value using mapper
            current_value = AttributeMapper.get_attribute_value(entity, attribute)
            if current_value is None:
                current_value = 0
                
            # Get the actual attribute name and bounds info
            actual_attr, min_val, max_val, default = AttributeMapper.map_attribute(attribute)
            
            # Log before value
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug(
                    f"Modifying {entity} attribute '{attribute}' (mapped to '{actual_attr}'): "
                    f"current={current_value}, change={change_value}, operator={operator.value}"
                )

            # Native needs (#740): route bounded numeric fields through the
            # synchronized updater shared with action execution — graph-first read,
            # synchronized object+graph write, per-attribute rollback, and the
            # shared 0-100 clamp. Mapper bounds stay the safety net for other fields.
            # Only native Characters have this ownership contract. Legacy
            # entities retain AttributeMapper's declared-field compatibility path;
            # a supplied adapter is not evidence of Character registration.
            native_character = getattr(type(entity), '_mutate_scalar', None) is not None
            manager = self.graph_manager
            if manager is None and native_character:
                manager = entity.graph_manager
            registered_location = (
                node_type == "location" and manager is not None
                and callable(getattr(type(manager), "resolve_node", None))
            )
            if registered_location:
                entity = resolve_event_venue(manager, entity)
            if manager is not None and (native_character or registered_location):
                def calculate(current):
                    if operator == OperatorType.ADD:
                        result = current + change_value
                    elif operator == OperatorType.SUBTRACT:
                        result = current - change_value
                    elif operator == OperatorType.MULTIPLY:
                        result = current * change_value
                    elif operator == OperatorType.SET:
                        result = change_value
                    elif operator == OperatorType.MIN:
                        result = min(current, change_value)
                    elif operator == OperatorType.MAX:
                        result = max(current, change_value)
                    else:
                        logging.warning(f"Unknown operator {operator}, using ADD")
                        result = current + change_value
                    # #818 review: validate before the synchronized write — a
                    # non-finite or non-numeric result raises here, so the
                    # synchronized updater rolls back both stores and the
                    # dispatcher reports not-applied (base-path behavior).
                    validation_current = 0 if min_val is not None or max_val is not None else None
                    result = _validate_numeric_change(actual_attr, validation_current, result)
                    if result is None:
                        return None
                    if min_val is not None:
                        result = max(min_val, result)
                    if max_val is not None:
                        result = min(max_val, result)
                    return clamp_need_value(actual_attr, result)

                success = apply_attribute_change(entity, manager, actual_attr, calculate, node_type=node_type)
                if success is None:
                    # calculate returned None (e.g., write returned None); treat as not applied
                    return False
                if success is not None:
                    logging.info(
                        f"Modified {entity} {actual_attr} via synchronized updater "
                        f"(operator: {operator.value}, graph-first)"
                    )
                return True
            # Apply operator
            if operator == OperatorType.ADD:
                new_value = current_value + change_value
            elif operator == OperatorType.SUBTRACT:
                new_value = current_value - change_value
            elif operator == OperatorType.MULTIPLY:
                new_value = current_value * change_value
            elif operator == OperatorType.SET:
                new_value = change_value
            elif operator == OperatorType.MIN:
                new_value = min(current_value, change_value)
            elif operator == OperatorType.MAX:
                new_value = max(current_value, change_value)
            else:
                logging.warning(f"Unknown operator {operator}, using ADD")
                new_value = current_value + change_value
            
            # Set new value using mapper (which applies bounds)
            success = AttributeMapper.set_attribute_value(
                entity,
                attribute,
                new_value,
                apply_bounds=True
            )
            
            if success:
                # Get the final value (after bounds applied) for logging
                final_value = AttributeMapper.get_attribute_value(entity, attribute)
                logging.info(
                    f"Modified {entity} {actual_attr}: {current_value} -> {final_value} "
                    f"(operator: {operator.value}, bounds: [{min_val}, {max_val}])"
                )
            
            return success
            
        except WorldIntegrityError:
            raise
        except Exception as e:
            note_attempt_failure(e)
            logging.error("Error modifying attribute %s: %s", attribute, e)
            return False
    
    def _log_effect_application(
        self,
        effect: EffectV2,
        event: Any,
        count: int
    ):
        """Log an applied effect for debugging and auditing."""
        log_entry = {
            "effect_type": effect.type.value,
            "attribute": effect.attribute,
            "change_value": effect.change_value,
            "operator": effect.operator.value,
            "event": event.name if hasattr(event, 'name') else str(event),
            "entities_affected": count
        }
        self.applied_effects_log.append(log_entry)
        
        logging.info(
            f"Applied {effect.type.value} effect '{effect.attribute}' "
            f"to {count} entities from event '{log_entry['event']}'"
        )
    
    def get_applied_effects_summary(self) -> Dict[str, Any]:
        """
        Get a summary of all applied effects.
        
        Returns:
            Dictionary with effect statistics
        """
        summary = {
            "total_effects": len(self.applied_effects_log),
            "by_type": {},
            "by_attribute": {},
        }
        
        for log_entry in self.applied_effects_log:
            effect_type = log_entry["effect_type"]
            attribute = log_entry["attribute"]
            
            summary["by_type"][effect_type] = summary["by_type"].get(effect_type, 0) + 1
            summary["by_attribute"][attribute] = summary["by_attribute"].get(attribute, 0) + 1
        
        return summary
    
    def clear_log(self):
        """Clear the applied effects log."""
        self.applied_effects_log = []


# Convenience function for standalone usage
def apply_effect(
    effect: EffectV2,
    event: Any,
    graph_manager=None,
    context: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Convenience function to apply an effect without managing a dispatcher instance.
    
    Args:
        effect: The effect to apply
        event: The event triggering this effect
        graph_manager: Optional GraphManager instance
        context: Optional context dictionary
        
    Returns:
        bool: True if effect was applied successfully
    """
    dispatcher = EffectDispatcher(graph_manager)
    return dispatcher.apply_effect(effect, event, context)
