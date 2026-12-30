from __future__ import annotations

import math
from decimal import Decimal
import datetime  # Added for time-based achievement
from copy import deepcopy
import logging
import json
import os
import random
import threading
import time
import tempfile
import traceback
from collections import deque
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from uuid import uuid4
from weakref import WeakSet

from action_outcomes import (
    ActionAttemptContext, ActionOutcome, EventOrigin, VerificationMismatch,
    action_label, actor_identity, observation_status, observe_actor_fields, optional_label, pair_observations,
)
from actions import (Action, EatAction, TalkAction, WorkAction, apply_attribute_change, food_stock_key, invoke_action,
                     owned_food_balances, resolve_registered_actor, _ATTRIBUTE_ALIASES)
from runtime_recovery import (
    RecoveryJournal, WorldIntegrityError, capture_attempt_failure, observation_conflict,
)
from tiny_achievements import (BADGES, award_settled_badges, saved_badge_ids,
                               validate_badge_ids, validate_shift_count)

from tiny_snapshot import (SnapshotFormatError, decode_save_document, has_snapshot_marker,
                           validate_snapshot, write_json_atomically)

DEFAULT_QUEST_REWARD = {"credits": 20, "satisfaction": 15}


# Rendering providers are bound only by an explicit visual initialization.
pygame = None
MapController = None


def _ticks_ms():
    """A renderer-independent monotonic clock, shared by runtime bookkeeping."""
    return int(time.monotonic() * 1000)


def _personal_badge_rows(character):
    earned = getattr(character, 'achievements', ())
    labels = [label for identifier, label in BADGES if identifier in earned]
    return [('Achievements: ' if index == 0 else '  ') + ', '.join(labels[index:index + 2])
            for index in range(0, len(labels), 2)]


# Constants for speed control
MAX_SPEED = 5.0
MIN_SPEED = 0.1
SPEED_STEP = 0.1

# Constants for UI elements
# MINIMAP_SIZE = 150  # Size of the minimap window

# UI Layout Constants
ACHIEVEMENT_SPACING = 25
ACHIEVEMENT_LINE_SPACING = 18
PANEL_SPACING = 8
INSTRUCTIONS_BOTTOM_MARGIN = 150
MINIMAP_SIZE = 120
DEFAULT_COLOR = (100, 150, 200)

# Notification priorities for the event system
NOTIFICATION_PRIORITIES = {
    'CRITICAL': 'high',
    'WARNING': 'medium', 
    'INFO': 'normal',
    'DEBUG': 'low'
}

WEATHER_ENERGY_EFFECTS = {
    'rainy': 0.5,
    # 'snowy': 1.0, # easy to add more
    # Add other weather types here
}
WEATHER_UI_MESSAGES = {
    'rainy': ("Rainfall is tiring the villagers.", (180, 180, 220)),
    # 'snowy': ("Snow is exhausting the villagers.", (220, 220, 255)),
}

EVENT_CONSEQUENCE_DISPATCH = {
    # Maps event_type -> (game_state_key, default_state_value, use_abs_impact)
    "economic": ("economy_stability", 50, False),
    "social": ("social_cohesion", 50, False),
    "weather": ("environment_pressure", 0, True),
    "environmental": ("environment_pressure", 0, True),
    "work": ("job_market_activity", 50, False),
    "career": ("job_market_activity", 50, False),
}

from typing import Dict, List, Any, Union, Optional
from tiny_strategy_manager import StrategyManager, PlanRequest, PlanProposal
from tiny_event_handler import DEFAULT_EVENT_TYPE, EventHandler, Event, event_priority_key, normalize_event
from tiny_economic_simulation import EconomicSimulation, VILLAGE_START
from tiny_types import GraphManager

class UIPanel:
    """Base class for UI panels in the modular UI system."""
    
    def __init__(self, name: str, position: tuple = (0, 0), size: tuple = None, visible: bool = True):
        self.name = name
        self.position = position  # (x, y)
        self.size = size  # (width, height) - None means auto-size
        self.visible = visible
        self.background_color = None
        self.border_color = None
        self.padding = 5
        
    def render(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        """
        Render the panel to the screen.
        
        Args:
            screen: The pygame surface to render to
            controller: The GameplayController instance for accessing game data
            fonts: Dictionary of font objects by size/type
            
        Returns:
            int: The height of the rendered panel
        """
        if not self.visible:
            return 0
            
        return self._render_content(screen, controller, fonts)
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        """Override this method in subclasses to implement specific panel rendering."""
        return 0
    
    def toggle_visibility(self):
        """Toggle panel visibility."""
        self.visible = not self.visible


class CharacterInfoPanel(UIPanel):
    """Panel for displaying character count and basic info."""
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        font = fonts.get('normal', pygame.font.Font(None, 24))
        x, y = self.position
        
        # Character count
        char_count_text = font.render(f"Characters: {len(controller.characters)}", True, (255, 255, 255))
        screen.blit(char_count_text, (x, y))
        
        return char_count_text.get_height() + self.padding


class GameStatusPanel(UIPanel):
    """Panel for displaying game status (pause, time, speed)."""
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        font = fonts.get('normal', pygame.font.Font(None, 24))
        small_font = fonts.get('small', pygame.font.Font(None, 18))
        x, y = self.position
        current_y = y
        
        # Pause status
        if getattr(controller, "paused", False):
            pause_text = font.render("PAUSED", True, (255, 255, 0))
            screen.blit(pause_text, (screen.get_width() - 100, 10))
        
        # Game time
        if hasattr(controller, "gametime_manager") and controller.gametime_manager:
            try:
                game_time = controller.gametime_manager.get_calendar().get_game_time_string()
                time_text = small_font.render(f"Time: {game_time}", True, (255, 255, 255))
                screen.blit(time_text, (x, current_y))
                current_y += time_text.get_height() + 2

            except (AttributeError, TypeError, ValueError) as e:
                logging.error(f"Error rendering game time: {e}")
                pass
        
        # Speed indicator with caching
        try:
            if controller._last_time_scale_factor != controller.time_scale_factor or controller._cached_speed_text is None:
                controller._cached_speed_text = small_font.render(
                    f"Speed: {controller.time_scale_factor:.1f}x", True, (255, 255, 255)
                )
                controller._last_time_scale_factor = controller.time_scale_factor
            
            if controller._cached_speed_text:
                screen.blit(controller._cached_speed_text, (x, current_y))
                current_y += controller._cached_speed_text.get_height() + 2
        except (AttributeError, TypeError, ValueError) as e:
            pass  # Skip if speed rendering fails
        
        return current_y - y


class WeatherPanel(UIPanel):
    """Panel for displaying weather information."""
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        small_font = fonts.get('small', pygame.font.Font(None, 18))
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        x, y = self.position
        current_y = y
        
        if hasattr(controller, "weather_system"):
            weather_text = small_font.render(
                f"Weather: {controller.weather_system['current_weather']} {controller.weather_system['temperature']}°C",
                True, (200, 220, 255)
            )
            screen.blit(weather_text, (x, current_y))
            current_y += weather_text.get_height() + 2
            
            # Weather effects message
            current_weather = None
            if isinstance(controller.weather_system, dict):
                current_weather = controller.weather_system.get('current_weather')
            village = getattr(getattr(controller, '_runtime_economy', None), 'village_terms', None) is not None
            if not village and current_weather in WEATHER_UI_MESSAGES:
                message, color = WEATHER_UI_MESSAGES[current_weather]
                weather_effect_text = tiny_font.render(message, True, color)
                screen.blit(weather_effect_text, (x, current_y))
                current_y += weather_effect_text.get_height() + 2
        
        return current_y - y


class StatsPanel(UIPanel):
    """Panel for displaying game statistics and analytics."""
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        x, y = self.position
        current_y = y
        
        # Game statistics
        stats = controller.game_statistics
        stats_text = tiny_font.render(
            f"Actions: {stats['actions_executed']} | Failed: {stats['actions_failed']} | Recovered: {stats['errors_recovered']}",
            True, (180, 180, 180)
        )
        screen.blit(stats_text, (x, current_y))
        current_y += stats_text.get_height() + 2
        
        # Action analytics
        if hasattr(controller, "action_resolver"):
            try:
                analytics = controller.action_resolver.get_action_analytics()
                cache_size = analytics.get('cache_size', 0)
                analytics_text = tiny_font.render(
                    f"Success Rate: {analytics.get('success_rate', 0):.1%} | Cache: {cache_size}",
                    True, (150, 150, 150)
                )
                screen.blit(analytics_text, (x, current_y))
                current_y += analytics_text.get_height() + 2

            except Exception as e:
                logging.error(f"Error in action analytics rendering: {e}")
                logging.error(traceback.format_exc())

        try:
            performance_summary = controller.get_performance_summary()
            if performance_summary.get("frames_observed", 0) > 0:
                performance_text = tiny_font.render(
                    f"FPS: {performance_summary.get('effective_fps', 0.0):.1f} | "
                    f"Frame: {performance_summary.get('average_frame_ms', 0.0):.1f}ms | "
                    f"Peak: {performance_summary.get('peak_frame_ms', 0.0):.1f}ms",
                    True, (150, 190, 150)
                )
                screen.blit(performance_text, (x, current_y))
                current_y += performance_text.get_height() + 2
        except Exception as e:
            logging.error(f"Error rendering performance analytics: {e}")
        
        # System health
        if hasattr(controller, "recovery_manager"):
            try:
                system_status = controller.recovery_manager.get_system_status()
                healthy_systems = sum(1 for status in system_status.values() if status == "healthy")
                total_systems = len(system_status)
                
                health_color = (
                    (0, 255, 0) if healthy_systems == total_systems
                    else (255, 255, 0) if healthy_systems > total_systems // 2
                    else (255, 0, 0)
                )
                health_text = tiny_font.render(
                    f"Systems: {healthy_systems}/{total_systems} healthy",
                    True, health_color
                )
                screen.blit(health_text, (x, current_y))
                current_y += health_text.get_height() + 2

            except Exception as e:
                logging.error(f"Error while rendering system health: {e}")
        
        return current_y - y


class AchievementPanel(UIPanel):
    """Panel for displaying achievements."""
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        x, y = self.position
        current_y = y
        
        # First week survived achievement
        try:
            survived_week = controller.global_achievements.get("village_milestones", {}).get("first_week_survived", False)
            status_text = "Yes" if survived_week else "No"
            achievement_render = tiny_font.render(
                f"First Week Survived: {status_text}", True, (220, 220, 180)
            )
            screen.blit(achievement_render, (x, current_y))
            current_y += achievement_render.get_height() + 2

        except Exception as e:
            logging.error(f"Error while loading achievement panel: {e}")
            pass
        
        # All achievements
        milestones = controller.global_achievements.get("village_milestones", {})
        if milestones:
            header = tiny_font.render("Achievements:", True, (240, 240, 200))
            screen.blit(header, (x, current_y))
            current_y += header.get_height() + 5
            
            for key, achieved in milestones.items():
                title = key.replace("_", " ").title()
                status = "✓" if achieved else "✗"
                color = (180, 220, 180) if achieved else (200, 180, 180)
                text = tiny_font.render(f"{status} {title}", True, color)
                screen.blit(text, (x, current_y))
                current_y += text.get_height() + 2
        
        return current_y - y


class SelectedCharacterPanel(UIPanel):
    """Panel for displaying selected character information with enhanced needs tracking."""
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        small_font = fonts.get('small', pygame.font.Font(None, 18))
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        x, y = self.position
        current_y = y
        
        if (hasattr(controller.map_controller, "selected_character") 
            and controller.map_controller.selected_character):
            
            char = controller.map_controller.selected_character
            from tiny_utility_functions import native_character_state
            needs = native_character_state(char, controller.graph_manager)
            
            # Character basic info
            name_text = small_font.render(f"Selected: {char.name}", True, (255, 255, 0))
            screen.blit(name_text, (x, current_y))
            current_y += name_text.get_height() + 2

            # Keep earned labels near the selected name, in a stable order.
            for row in _personal_badge_rows(char):
                badge_text = tiny_font.render(row, True, (200, 200, 150))
                screen.blit(badge_text, (x, current_y))
                current_y += badge_text.get_height() + 1
            
            job_text = small_font.render(f"Job: {getattr(char, 'job', 'Unknown')}", True, (255, 255, 255))
            screen.blit(job_text, (x, current_y))
            current_y += job_text.get_height() + 2
            
            # Enhanced Needs Display
            current_y += 5  # Add spacing
            needs_header = small_font.render("Crucial Needs:", True, (200, 255, 200))
            screen.blit(needs_header, (x, current_y))
            current_y += needs_header.get_height() + 2
            
            # Energy with color coding
            energy = needs.get('energy', 0)
            energy_color = (0, 255, 0) if energy > 60 else (255, 255, 0) if energy > 30 else (255, 100, 100)
            energy_text = tiny_font.render(f"  Energy: {energy}/100", True, energy_color)
            screen.blit(energy_text, (x, current_y))
            current_y += energy_text.get_height() + 1
            
            # Display the same native state used by planning and execution.
            hunger = needs.get('hunger_level', 0)
            hunger_color = (0, 255, 0) if hunger < 30 else (255, 255, 0) if hunger < 60 else (255, 100, 100)
            hunger_text = tiny_font.render(f"  Hunger: {hunger}/100", True, hunger_color)
            screen.blit(hunger_text, (x, current_y))
            current_y += hunger_text.get_height() + 1
            
            # Health with color coding
            health = needs.get('health_status', 0)
            health_color = (0, 255, 0) if health > 70 else (255, 255, 0) if health > 40 else (255, 100, 100)
            health_text = tiny_font.render(f"  Health: {health}/100", True, health_color)
            screen.blit(health_text, (x, current_y))
            current_y += health_text.get_height() + 3
            
            # Current Goal and Action
            goal_header = small_font.render("Current Status:", True, (200, 200, 255))
            screen.blit(goal_header, (x, current_y))
            current_y += goal_header.get_height() + 2
            
            # Try to get current goal from various sources
            current_goal = self._get_character_goal(char, controller)
            goal_text = tiny_font.render(f"  Goal: {current_goal}", True, (220, 220, 220))
            screen.blit(goal_text, (x, current_y))
            current_y += goal_text.get_height() + 1
            
            # Try to get current action
            current_action = self._get_character_action(char, controller)
            action_text = tiny_font.render(f"  Action: {current_action}", True, (220, 220, 220))
            screen.blit(action_text, (x, current_y))
            current_y += action_text.get_height() + 3
            
            # Social and quest info (condensed)
            if (hasattr(char, "uuid") and hasattr(controller, "graph_manager") and 
                controller.graph_manager):
                try:
                    relationships = controller.graph_manager.get_character_relationships(char)
                    if relationships:
                        avg_relationship = sum(
                            rel_data.get('strength', 50) for rel_data in relationships.values()
                        ) / len(relationships)
                        social_text = tiny_font.render(f"Social: {avg_relationship:.0f}/100", True, (180, 180, 180))
                        screen.blit(social_text, (x, current_y))
                        current_y += social_text.get_height() + 1
                except Exception as e:
                    logging.error(f"Error accessing GraphManager while rendering selected character panel: {e}")
            
            if hasattr(char, "uuid") and hasattr(controller, "quest_system"):
                try:
                    active_quests = len(controller.quest_system["active_quests"].get(char.uuid, []))
                    completed_quests = len(controller.quest_system["completed_quests"].get(char.uuid, []))
                    quest_text = tiny_font.render(f"Quests: {active_quests} active, {completed_quests} done", True, (180, 180, 180))
                    screen.blit(quest_text, (x, current_y))
                    current_y += quest_text.get_height() + 1

                except Exception as e:
                    logging.error(f"Error loading quest system while rendering selected character panel: {e}")
            
        return current_y - y
    
    def _get_character_goal(self, char, controller: "GameplayController"):
        """Get character's current primary goal."""
        try:
            status = controller.get_plan_execution_state(char)
            if status['goal'] is not None:
                return status['goal'].name
            # Try to get goal from various sources
            if hasattr(char, 'current_goal'):
                return str(char.current_goal)
            elif hasattr(char, 'long_term_goal'):
                return str(char.long_term_goal)
            elif hasattr(controller, 'quest_system') and hasattr(char, 'uuid'):
                active_quests = controller.quest_system.get("active_quests", {}).get(char.uuid, [])
                if active_quests:
                    return active_quests[0].get('name', 'Complete Quest')
            
            # Fallback based on needs
            energy = getattr(char, 'energy', 50)
            if energy < 30:
                return "Rest and recover energy"
            elif energy < 50:
                return "Find food and rest"
            else:
                return "Work and socialize"
                
        except Exception as e:
            return "Living peacefully"
    
    def _get_character_action(self, char, controller: "GameplayController"):
        """Get character's current action."""
        try:
            status = controller.get_plan_execution_state(char)
            if status['phase'] != 'IDLE':
                action = status['next_action']
                label = action_label(action) if action is not None else status['reason'] or 'goal satisfied'
                return f"{status['phase']}: {label}"
            # Try to get current action from various sources
            if hasattr(char, 'current_action'):
                return str(char.current_action)
            elif hasattr(char, 'last_action'):
                return f"Last: {char.last_action}"
            elif hasattr(controller, 'action_resolver'):
                # Try to infer from recent action history
                history = getattr(controller.action_resolver, 'execution_history', [])
                char_actions = [h for h in history if h.get('character_id') == getattr(char, 'uuid', '')]
                if char_actions:
                    return char_actions[-1].get('action_name', 'Unknown action')
            
            # Fallback based on character state
            energy = getattr(char, 'energy', 50)
            if energy < 20:
                return "Resting"
            elif energy < 40:
                return "Looking for food"
            else:
                return "Working"
                
        except Exception as e:
            return "Idle"


class VillageOverviewPanel(UIPanel):
    """Panel for displaying village-wide information."""
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        small_font = fonts.get('small', pygame.font.Font(None, 18))
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        x, y = self.position
        current_y = y
        
        # Header
        header_text = small_font.render("Village Overview", True, (255, 200, 100))
        screen.blit(header_text, (x, current_y))
        current_y += header_text.get_height() + 3
        
        # Population info
        total_chars = len(controller.characters)
        pop_text = tiny_font.render(f"Population: {total_chars}", True, (200, 200, 200))
        screen.blit(pop_text, (x, current_y))
        current_y += pop_text.get_height() + 1
        
        # Homeless count (simulated for now)
        homeless_count = self._calculate_homeless(controller)
        homeless_color = (0, 255, 0) if homeless_count == 0 else (255, 255, 0) if homeless_count < 3 else (255, 100, 100)
        homeless_text = tiny_font.render(f"Homeless: {homeless_count}", True, homeless_color)
        screen.blit(homeless_text, (x, current_y))
        current_y += homeless_text.get_height() + 1
        
        # General mood
        village_mood = self._calculate_village_mood(controller)
        mood_color = (0, 255, 0) if village_mood > 70 else (255, 255, 0) if village_mood > 40 else (255, 100, 100)
        mood_text = tiny_font.render(f"General Mood: {village_mood}/100", True, mood_color)
        screen.blit(mood_text, (x, current_y))
        current_y += mood_text.get_height() + 1
        
        # Active major events
        current_y += 3
        events_header = tiny_font.render("Active Events:", True, (200, 255, 200))
        screen.blit(events_header, (x, current_y))
        current_y += events_header.get_height() + 1
        
        active_events = self._get_active_events(controller)
        if active_events:
            for event_name in active_events[:3]:  # Show max 3 events
                event_text = tiny_font.render(f"• {event_name}", True, (220, 220, 180))
                screen.blit(event_text, (x + 5, current_y))
                current_y += event_text.get_height() + 1
        else:
            no_events_text = tiny_font.render("  No major events", True, (150, 150, 150))
            screen.blit(no_events_text, (x, current_y))
            current_y += no_events_text.get_height() + 1
        
        return current_y - y
    
    def _calculate_homeless(self, controller: "GameplayController"):
        """Calculate number of homeless villagers."""
        try:
            # For now, simulate based on building capacity vs population
            if hasattr(controller, 'map_controller') and controller.map_controller:
                buildings = getattr(controller.map_controller, 'buildings', [])
                houses = [b for b in buildings if 'house' in str(b.get('name', '')).lower() or b.get('type') == 'residential']
                house_capacity = len(houses) * 2  # Assume 2 people per house
                return max(0, len(controller.characters) - house_capacity)
            return 0
        except:
            return 0
    
    def _calculate_village_mood(self, controller: "GameplayController"):
        """Calculate overall village mood."""
        try:
            if not controller.characters:
                return 50
            
            total_mood = 0
            count = 0
            
            for char in controller.characters.values():
                # Base mood on energy and health
                energy = getattr(char, 'energy', 50)
                health = getattr(char, 'health_status', 50)
                char_mood = (energy + health) / 2
                
                # Factor in social relationships if available through GraphManager
                if (hasattr(controller, 'graph_manager') and controller.graph_manager and 
                    hasattr(char, 'uuid')):
                    try:
                        relationships = controller.graph_manager.get_character_relationships(char)
                        if relationships:
                            avg_relationship = sum(
                                rel_data.get('strength', 50) for rel_data in relationships.values()
                            ) / len(relationships)
                            char_mood = (char_mood + avg_relationship) / 2
                    except:
                        pass
                
                total_mood += char_mood
                count += 1
            
            return int(total_mood / count) if count > 0 else 50
        except:
            return 50
    
    def _get_active_events(self, controller: "GameplayController"):
        """Get list of active major events."""
        try:
            events = []
            
            # Check weather events
            if hasattr(controller, 'weather_system'):
                weather = controller.weather_system.get('current_weather', 'clear')
                if weather != 'clear':
                    events.append(f"{weather.title()} weather")
            
            # Check storytelling events
            if hasattr(controller, 'storytelling_system') and controller.storytelling_system:
                try:
                    current_stories = controller.storytelling_system.get_current_stories()
                    if current_stories and 'active_stories' in current_stories:
                        for story in current_stories['active_stories'][:2]:  # Max 2 stories
                            events.append(story.get('title', 'Story Event'))
                except:
                    pass
            
            # Check for system events
            if hasattr(controller, 'events') and controller.events:
                recent_events = controller.events[-3:]  # Last 3 events
                for event in recent_events:
                    if hasattr(event, 'name'):
                        events.append(event.name)
                    elif isinstance(event, dict):
                        events.append(event.get('name', 'Unknown Event'))
            
            return events
        except:
            return []


class EventNotificationPanel(UIPanel):
    """Panel for displaying important event notifications."""
    
    def __init__(self, name: str, position: tuple = (0, 0), size: tuple = None, visible: bool = True):
        super().__init__(name, position, size, visible)
        self.notification_queue = []
        self.max_notifications = 3
        self.notification_timeout = self.DEFAULT_NOTIFICATION_TIMEOUT
    
    # Class-level constant for default notification timeout
    DEFAULT_NOTIFICATION_TIMEOUT = 5000  # 5 seconds in milliseconds
    def add_notification(self, message: str, priority: str = "normal"):
        """Add a notification to the queue."""
        notification = {
            'message': message,
            'priority': priority,
            'timestamp': _ticks_ms(),
            'color': self._get_priority_color(priority)
        }
        
        self.notification_queue.append(notification)
        
        # Keep only the most recent notifications
        if len(self.notification_queue) > self.max_notifications:
            self.notification_queue.pop(0)
    
    def _get_priority_color(self, priority: str):
        """Get color based on notification priority."""
        colors = {
            'high': (255, 100, 100),    # Red
            'medium': (255, 255, 100),  # Yellow  
            'normal': (200, 200, 255),  # Light blue
            'low': (150, 150, 150)      # Gray
        }
        return colors.get(priority, colors['normal'])

    @staticmethod
    def _fitting_prefix(font, text, max_width):
        """Find a fitting prefix in font pixels, even for a single long word."""
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if font.size(text[:mid])[0] <= max_width:
                low = mid
            else:
                high = mid - 1
        return low

    def _message_lines(self, font, message, width):
        text = '• ' + ' '.join(str(message).split())
        if font.size(text)[0] <= width:
            return (text,)
        cut = self._fitting_prefix(font, text, width)
        space = text.rfind(' ', 0, cut + 1)
        if space > 2:
            cut = space
        first, rest = text[:cut].rstrip(), text[cut:].lstrip()
        if font.size(rest)[0] <= width:
            return first, rest

        marker = '…'
        cut = self._fitting_prefix(font, rest, width - font.size(marker)[0])
        tail = rest[:cut].rstrip()
        while tail and font.size(tail + marker)[0] > width:
            tail = tail[:-1].rstrip()
        return first, tail + marker
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        import pygame
        font = fonts.get('small') or pygame.font.Font(None, 18)
        x, y = self.position
        
        # Remove expired notifications
        current_time = _ticks_ms()
        self.notification_queue = [
            notif for notif in self.notification_queue
            if current_time - notif['timestamp'] < self.notification_timeout
        ]
        
        if not self.notification_queue:
            return 0

        # Keep a two-line budget per notice inside its assigned lane.
        x = max(0, x)
        content_width = screen.get_width() - x - 16
        if content_width < font.size("Events")[0]:
            return 0
        lines = [font.render("Events", True, (255, 205, 127))]
        for row in self.notification_queue:
            lines.extend(font.render(text, True, row['color'])
                         for text in self._message_lines(font, row['message'], content_width))
        width = max(line.get_width() for line in lines) + 16
        height = 12 + sum(line.get_height() + 2 for line in lines)
        panel = pygame.Rect(x, y, width, height)
        pygame.draw.rect(screen, '#1b2b25', panel)
        pygame.draw.rect(screen, '#7b967a', panel, 1)
        current_y = y + 6
        for line in lines:
            screen.blit(line, (x + 8, current_y))
            current_y += line.get_height() + 2
        return height


class TimeControlPanel(UIPanel):
    """Panel for time control UI buttons."""
    
    def __init__(self, name: str, position: tuple = (0, 0), size: tuple = None, visible: bool = True):
        super().__init__(name, position, size, visible)
        self.button_width = 60
        self.button_height = 20
        self.button_spacing = 5
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        x, y = self.position
        current_y = y
        
        # Header
        header_text = tiny_font.render("Time Controls", True, (200, 255, 200))
        screen.blit(header_text, (x, current_y))
        current_y += header_text.get_height() + 3
        
        # Time control buttons
        buttons = [
            ('Pause', 0.0, (255, 100, 100)),
            ('Normal', 1.0, (100, 255, 100)),
            ('Fast', 2.0, (100, 200, 255)),
            ('Faster', 3.0, (255, 200, 100))
        ]
        
        current_speed = getattr(controller, 'time_scale_factor', 1.0)
        
        for i, (label, speed, color) in enumerate(buttons):
            button_x = x + i * (self.button_width + self.button_spacing)
            button_rect = pygame.Rect(button_x, current_y, self.button_width, self.button_height)
            
            # Highlight current speed
            if abs(current_speed - speed) < 0.1:
                pygame.draw.rect(screen, (100, 100, 100), button_rect)
                pygame.draw.rect(screen, color, button_rect, 2)
            else:
                pygame.draw.rect(screen, (50, 50, 50), button_rect)
                pygame.draw.rect(screen, color, button_rect, 1)
            
            # Button text
            text_surface = tiny_font.render(label, True, color)
            text_rect = text_surface.get_rect(center=button_rect.center)
            screen.blit(text_surface, text_rect)
        
        current_y += self.button_height + 5
        
        # Current speed display
        speed_text = tiny_font.render(f"Current: {current_speed:.1f}x", True, (200, 200, 200))
        screen.blit(speed_text, (x, current_y))
        current_y += speed_text.get_height()
        
        return current_y - y
    
    def handle_click(self, position, controller: "GameplayController"):
        """Handle clicks on time control buttons."""
        x, y = self.position
        button_y = y + 18  # Adjust for header
        
        if button_y <= position[1] <= button_y + self.button_height:
            buttons = [0.0, 1.0, 2.0, 3.0]  # Speed values
            
            for i, speed in enumerate(buttons):
                button_x = x + i * (self.button_width + self.button_spacing)
                if button_x <= position[0] <= button_x + self.button_width:
                    controller.time_scale_factor = speed
                    if speed == 0.0:
                        controller.paused = True
                    else:
                        controller.paused = False
                    return True
        return False


class InstructionsPanel(UIPanel):
    """Panel for displaying enhanced game instructions and help."""
    
    def __init__(self, name: str, position: tuple = (0, 0), size: tuple = None, visible: bool = True):
        super().__init__(name, position, size, visible)
        self.help_mode = 'basic'  # 'basic', 'advanced', 'tutorial'
        self.tutorial_step = 0
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        x, y = self.position
        current_y = y
        
        if self.help_mode == 'tutorial':
            return self._render_tutorial(screen, controller, fonts, x, current_y)
        elif self.help_mode == 'advanced':
            return self._render_advanced_help(screen, controller, fonts, x, current_y)
        else:
            return self._render_basic_help(screen, controller, fonts, x, current_y)
    
    def _render_basic_help(self, screen, controller: "GameplayController", fonts, x, y):
        """Render basic help instructions."""
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        current_y = y
        
        # Header
        header_text = tiny_font.render("Controls & Help", True, (255, 255, 100))
        screen.blit(header_text, (x, current_y))
        current_y += header_text.get_height() + 2
        
        instructions = [
            "MOUSE:",
            "• Click characters to select",
            "• Click buildings to interact",
            "• Right-click for context menu",
            "",
            "KEYBOARD:",
            "• SPACE - pause/unpause",
            "• R - reset characters",
            "• S - save game",
            "• L - load game", 
            "• F - feature status",
            "• M - toggle mini-map",
            "• O - overview mode",
            "• H - cycle help modes",
            "• ESC - quit",
            "",
            "Press H for advanced help"
        ]
        
        for instruction in instructions:
            if instruction == "":
                current_y += 3  # Spacing for empty lines
                continue
            
            color = (200, 255, 200) if instruction.endswith(":") else (200, 200, 200)
            inst_text = tiny_font.render(instruction, True, color)
            screen.blit(inst_text, (x, current_y))
            current_y += inst_text.get_height() + 1
        
        return current_y - y
    
    def _render_advanced_help(self, screen, controller: "GameplayController", fonts, x, y):
        """Render advanced help information."""
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        current_y = y
        
        # Header
        header_text = tiny_font.render("Advanced Help", True, (255, 255, 100))
        screen.blit(header_text, (x, current_y))
        current_y += header_text.get_height() + 2
        
        advanced_info = [
            "CHARACTER NEEDS:",
            "• Energy: Rest when low",
            "• Hunger: Find food regularly", 
            "• Health: Seek healing if needed",
            "• Social: Interact with others",
            "",
            "VILLAGE MANAGEMENT:",
            "• Monitor homeless count",
            "• Watch village mood",
            "• Respond to events",
            "",
            "BUILDINGS:",
            "• Houses: Provide shelter",
            "• Market: Trade resources", 
            "• Tavern: Social gathering",
            "• Farm: Food production",
            "",
            "Press H for tutorial mode"
        ]
        
        for info in advanced_info:
            if info == "":
                current_y += 3
                continue
            
            color = (200, 255, 200) if info.endswith(":") else (200, 200, 200)
            info_text = tiny_font.render(info, True, color)
            screen.blit(info_text, (x, current_y))
            current_y += info_text.get_height() + 1
        
        return current_y - y
    
    def _render_tutorial(self, screen, controller: "GameplayController", fonts, x, y):
        """Render interactive tutorial."""
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        current_y = y
        
        # Header
        header_text = tiny_font.render(f"Tutorial Step {self.tutorial_step + 1}", True, (255, 255, 100))
        screen.blit(header_text, (x, current_y))
        current_y += header_text.get_height() + 2
        
        tutorial_steps = [
            [
                "Welcome to Tiny Village!",
                "",
                "This is your village with",
                "characters living their lives.",
                "",
                "Click a character to select",
                "them and see their info.",
                "",
                "Press H to continue..."
            ],
            [
                "Character Information",
                "",
                "Selected characters show:",
                "• Energy and hunger levels",
                "• Current goals and actions", 
                "• Social relationships",
                "",
                "Keep characters happy by",
                "meeting their needs!",
                "",
                "Press H to continue..."
            ],
            [
                "Village Overview",
                "",
                "The village panel shows:",
                "• Total population",
                "• Homeless count",
                "• General mood",
                "• Active events",
                "",
                "A happy village is a",
                "thriving village!",
                "",
                "Press H for basic help"
            ]
        ]
        
        if self.tutorial_step < len(tutorial_steps):
            for line in tutorial_steps[self.tutorial_step]:
                if line == "":
                    current_y += 3
                    continue
                
                color = (255, 255, 100) if line.endswith("!") else (200, 200, 200)
                line_text = tiny_font.render(line, True, color)
                screen.blit(line_text, (x, current_y))
                current_y += line_text.get_height() + 1
        
        return current_y - y
    
    def cycle_help_mode(self):
        """Cycle through help modes."""
        if self.help_mode == 'basic':
            self.help_mode = 'advanced'
        elif self.help_mode == 'advanced':
            self.help_mode = 'tutorial'
            self.tutorial_step = 0
        else:
            if self.tutorial_step < 2:
                self.tutorial_step += 1
            else:
                self.help_mode = 'basic'


class BuildingInteractionPanel(UIPanel):
    """Panel for displaying building interaction prompts."""
    
    def __init__(self, name: str, position: tuple = (0, 0), size: tuple = None, visible: bool = False):
        super().__init__(name, position, size, visible)
        self.selected_building = None
        self.interaction_timeout = 0
    
    def show_building_interaction(self, building, mouse_pos):
        """Show interaction options for a building."""
        import pygame
        self.selected_building = building
        self.position = (mouse_pos[0] + 10, mouse_pos[1] - 50)  # Position near cursor
        self.visible = True
        self.interaction_timeout = _ticks_ms() + 5000  # 5 second timeout
    
    def _render_content(self, screen: pygame.Surface, controller: "GameplayController", fonts: Dict[str, pygame.font.Font]) -> int:
        import pygame
        if not self.selected_building or _ticks_ms() > self.interaction_timeout:
            self.visible = False
            return 0
        
        tiny_font = fonts.get('tiny', pygame.font.Font(None, 16))
        small_font = fonts.get('small', pygame.font.Font(None, 18))
        x, y = self.position
        current_y = y
        
        # Background
        panel_width = 150
        panel_height = 80
        panel_rect = pygame.Rect(x, y, panel_width, panel_height)
        pygame.draw.rect(screen, (20, 20, 20), panel_rect)
        pygame.draw.rect(screen, (100, 100, 100), panel_rect, 2)
        
        # Building name
        building_name = self.selected_building.get('name', 'Unknown Building')
        name_text = small_font.render(building_name, True, (255, 255, 100))
        screen.blit(name_text, (x + 5, current_y + 5))
        current_y += name_text.get_height() + 8
        
        # Available actions
        actions = self._get_building_actions(self.selected_building)
        for action in actions:
            action_text = tiny_font.render(f"• {action}", True, (200, 200, 200))
            screen.blit(action_text, (x + 8, current_y))
            current_y += action_text.get_height() + 2
        
        return panel_height
    
    def _get_building_actions(self, building):
        """Get available actions for a building."""
        BUILDING_ACTIONS = {
            'residential': ['Enter home', 'Rest inside', 'Visit resident'],
            'commercial': ['Browse goods', 'Trade items', 'Meet merchants'],
            'social': ['Get a drink', 'Socialize', 'Listen to stories'],
            'agricultural': ['Help with crops', 'Gather food', 'Learn farming'],
            'crafting': ['Commission item', 'Learn crafting', 'Repair tools'],
            'educational': ['Attend class', 'Study books', 'Teach others'],
        }
        DEFAULT_ACTIONS = ['Examine', 'Enter building', 'Look around']
        
        building_type = building.get('type', 'generic')
        building_name = building.get('name', '').lower()
        
        # Match building type or keywords in name
        for key, actions in BUILDING_ACTIONS.items():
            if key in building_type or key in building_name:
                return actions[:3]  # Limit to 3 actions
        
        return DEFAULT_ACTIONS[:3]  # Fallback to default actions

""" 
This script integrates with the game loop, applying decisions from the strategy manager to the game state.
5. Gameplay Execution
Where it happens: gameplay_controller.py
What happens: The gameplay controller applies the decided plan to the game state, triggering animations, interactions, and state changes in the game. 

"""

# Set up logging for better error tracking
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ActionResolver:
    """
    Handles conversion between different action formats and execution.
    Provides robust action resolution with validation and fallback mechanisms.
    """

    def __init__(self, action_system=None, graph_manager=None):
        self.action_system = action_system
        self.graph_manager = graph_manager
        self.action_cache = {}  # Cache for performance optimization
        self.execution_history = []  # Track action execution for analytics
        self.fallback_actions = {
            "default_rest": {"name": "Rest", "energy_cost": -10, "satisfaction": 5},
            "default_idle": {"name": "Idle", "energy_cost": 0, "satisfaction": 1},
            "emergency_recover": {
                "name": "Emergency Recovery",
                "energy_cost": -20,
                "satisfaction": 10,
            },
        }

    def validate_action_preconditions(self, action, character) -> bool:
        """Validate that action preconditions are met."""
        try:
            if hasattr(action, "preconditions") and action.preconditions:
                for condition, value in action.preconditions.items():
                    if hasattr(character, condition):
                        if getattr(character, condition) < value:
                            return False
            return True
        except Exception as e:
            logger.warning(f"Error validating preconditions: {e}")
            return False

    def predict_action_effects(self, action, character) -> Dict[str, Any]:
        """Predict the effects of an action before execution."""
        predicted_effects = {
            "energy_change": 0,
            "satisfaction_change": 0,
            "health_change": 0,
            "success_probability": 0.8,  # Default success rate
        }

        try:
            if hasattr(action, "effects"):
                for effect in action.effects:
                    if "attribute" in effect and "change_value" in effect:
                        attr = effect["attribute"]
                        change = effect["change_value"]
                        if attr == "energy":
                            predicted_effects["energy_change"] = change
                        elif attr == "current_satisfaction":
                            predicted_effects["satisfaction_change"] = change
                        elif attr == "health_status":
                            predicted_effects["health_change"] = change

            # Adjust success probability based on character state
            if hasattr(character, "energy") and character.energy < 20:
                predicted_effects[
                    "success_probability"
                ] *= 0.7  # Lower success when tired

        except Exception as e:
            logger.warning(f"Error predicting action effects: {e}")

        return predicted_effects

    def resolve_action(
        self, action_data: Union[Dict, Any], character=None
    ) -> Optional[Any]:
        """Convert action data to executable action object with validation and caching."""
        try:
            # Action owns live validation. Preserve the supplied instance, even
            # when another action has the same name.
            if isinstance(action_data, Action):
                return action_data

            name = action_data.get("name") if isinstance(action_data, dict) else action_data
            if self.graph_manager is not None and isinstance(name, str) and name.strip().casefold() == "talk":
                target = action_data.get("target") if isinstance(action_data, dict) else None
                return self._resolve_talk(character, target)

            cache_key = self._generate_cache_key(action_data, character)
            if cache_key in self.action_cache:
                logger.debug(f"Using cached action for {cache_key}")
                return self.action_cache[cache_key]

            # If it's already an Action object with execute method
            if hasattr(action_data, "execute"):
                if self.validate_action_preconditions(action_data, character):
                    self.action_cache[cache_key] = action_data
                    return action_data
                else:
                    logger.warning(f"Action preconditions not met: {action_data}")
                    return self.get_fallback_action(character)

            # If it's a dictionary, try to convert to Action
            if isinstance(action_data, dict):
                resolved_action = self._dict_to_action(action_data, character)
                if resolved_action:
                    self.action_cache[cache_key] = resolved_action
                return resolved_action

            # If it's a string (action name), try to resolve
            if isinstance(action_data, str):
                resolved_action = self._resolve_by_name(action_data, character)
                if resolved_action:
                    self.action_cache[cache_key] = resolved_action
                return resolved_action

            logger.warning(f"Unknown action format: {type(action_data)}")
            return self.get_fallback_action(character)

        except Exception as e:
            logger.error(f"Error resolving action {action_data}: {e}")
            return self.get_fallback_action(character)

    def _resolve_talk(self, character, target):
        """Bind a normal Talk choice to a distinct live villager on each request."""
        try:
            actor = resolve_registered_actor(self.graph_manager, character)
            if target is not None:
                neighbor = resolve_registered_actor(self.graph_manager, target)
                if neighbor is actor:
                    return None
                return TalkAction(actor, neighbor, graph_manager=self.graph_manager)
            offers = self.graph_manager.get_possible_actions(actor)
            talks = (offer["action"] for offer in offers if isinstance(offer["action"], TalkAction))
            # Graph adjacency order can change when a saved world is rebuilt.
            return min(talks, key=lambda action: action.target.uuid, default=None)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            logger.warning("Could not bind Talk: %s", error)
            return None

    def _generate_cache_key(self, action_data, character):
        """Generate a cache key for action data."""
        try:
            char_id = getattr(character, "uuid", "unknown") if character else "none"
            if isinstance(action_data, dict):
                return f"dict_{action_data.get('name', 'unknown')}_{char_id}"
            elif isinstance(action_data, str):
                return f"str_{action_data}_{char_id}"
            elif hasattr(action_data, "name"):
                return f"obj_{action_data.name}_{char_id}"
            else:
                return f"unknown_{type(action_data).__name__}_{char_id}"
        except:
            return f"fallback_{id(action_data)}_{id(character)}"

    def track_action_execution(self, action, character, success: bool, *,
                               outcome: ActionOutcome | None = None):
        """Track action execution for analytics and improvement."""
        try:
            execution_record = dict(outcome) if outcome is not None else {
                "timestamp": _ticks_ms(),
                "action_name": action_label(action),
                "character_id": (
                    getattr(character, "uuid", "unknown") if character else None
                ),
                "character_name": (
                    getattr(character, "name", "unknown") if character else None
                ),
                "success": success,
                "character_energy_before": None,
            }

            self.execution_history.append(execution_record)

            # Keep history limited to last 1000 actions
            if len(self.execution_history) > 1000:
                del self.execution_history[:-1000]

        except Exception as e:
            logger.warning(f"Error tracking action execution: {e}")
            return False

    def get_action_analytics(self) -> Dict[str, Any]:
        """Get analytics about action execution performance."""
        try:
            if not self.execution_history:
                return {"total_actions": 0, "success_rate": 0.0}

            total_actions = len(self.execution_history)
            successful_actions = sum(
                1 for record in self.execution_history if record["success"]
            )
            success_rate = (
                successful_actions / total_actions if total_actions > 0 else 0.0
            )

            # Action type analysis
            action_stats = {}
            for record in self.execution_history:
                action_name = record["action_name"]
                if action_name not in action_stats:
                    action_stats[action_name] = {"count": 0, "successes": 0}
                action_stats[action_name]["count"] += 1
                if record["success"]:
                    action_stats[action_name]["successes"] += 1

            return {
                "total_actions": total_actions,
                "success_rate": success_rate,
                "action_breakdown": action_stats,
                "cache_size": len(self.action_cache),
            }

        except Exception as e:
            logger.error(f"Error generating action analytics: {e}")
            return {"error": str(e)}


    def _dict_to_action(self, action_dict: Dict, character=None):
        """Convert dictionary action to Action object."""
        try:
            # Extract action information
            name = action_dict.get("name", "Unknown Action")
            energy_cost = action_dict.get("energy_cost", 0)
            satisfaction = action_dict.get("satisfaction", 0)

            # Create basic effects based on dictionary
            effects = []
            if energy_cost != 0:
                effects.append(
                    {
                        "targets": ["initiator"],
                        "attribute": "energy",
                        "change_value": -abs(
                            energy_cost
                        ),  # Energy cost is always negative
                    }
                )
            if satisfaction != 0:
                effects.append(
                    {
                        "targets": ["initiator"],
                        "attribute": "current_satisfaction",
                        "change_value": satisfaction,
                    }
                )

            # Create simple Action object
            action = Action(
                name=name,
                preconditions={},  # No preconditions for dict actions
                effects=effects,
                cost=max(1, abs(energy_cost)),
                initiator=character,
                default_target_is_initiator=True,
                graph_manager=self.graph_manager,
            )

            return action

        except Exception as e:
            logger.error(f"Error converting dict to action: {e}")
            return None

    def _resolve_by_name(self, action_name: str, character=None):
        """Resolve action by name using action system."""
        try:
            if self.action_system:
                # Try to generate action using action system
                actions = self.action_system.generate_actions(character)
                for action in actions:
                    if (
                        hasattr(action, "name")
                        and action.name.lower() == action_name.lower()
                    ):
                        return action

            # Fallback: create simple action
            return self._dict_to_action(
                {"name": action_name, "energy_cost": 5, "satisfaction": 2}, character
            )

        except Exception as e:
            logger.error(f"Error resolving action by name {action_name}: {e}")
            return None

    def get_fallback_action(self, character=None):
        """Get a safe fallback action when others fail."""
        return self._dict_to_action(self.fallback_actions["default_rest"], character)


class CheckpointManager:
    """Manages automatic game state checkpointing and restoration."""
    
    def __init__(self, gameplay_controller: "GameplayController", checkpoint_dir: str = "saves/checkpoints"):
        self.gameplay_controller = gameplay_controller
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_interval = 300000  # 5 minutes in milliseconds by default
        self.last_checkpoint_time = _ticks_ms()
        self.max_checkpoints = 10  # Keep last 10 checkpoints
        self.checkpoint_history = []
        self.auto_checkpoint_enabled = True
        self.consecutive_failures = 0  # Track consecutive checkpoint failures
        self.max_failure_warning_threshold = 3  # Show warning after 3 failures
        self._checkpoint_lock = threading.Lock()  # Thread-safe lock to prevent concurrent operations
        
        # Create checkpoint directory if it doesn't exist
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
            logger.info(f"Checkpoint directory ready: {checkpoint_dir}")
        except Exception as e:
            logger.error(f"Failed to create checkpoint directory: {e}")
    
    def should_checkpoint(self, current_time: int) -> bool:
        """Check if it's time for an automatic checkpoint."""
        if not self.auto_checkpoint_enabled:
            return False
        
        time_since_last = current_time - self.last_checkpoint_time
        return time_since_last >= self.checkpoint_interval and self._world_allows_checkpoint()
    
    def create_checkpoint(self, checkpoint_name: str = None) -> bool:
        """
        Create a checkpoint of the current game state.
        
        Args:
            checkpoint_name: Optional name for the checkpoint. If None, uses timestamp.
            
        Returns:
            bool: True if checkpoint was created successfully
        """
        if not self._world_allows_checkpoint():
            return False
        # Prevent concurrent checkpoint operations using thread-safe lock
        if not self._checkpoint_lock.acquire(blocking=False):
            logger.debug("Checkpoint operation already in progress, skipping")
            return False
        
        try:
            current_time = _ticks_ms()
            
            # Generate checkpoint filename with timestamp to ensure uniqueness
            if checkpoint_name is None:
                checkpoint_name = f"checkpoint_{current_time}.json"
            elif not checkpoint_name.endswith('.json'):
                # Add timestamp suffix to manual checkpoints to prevent overwriting
                checkpoint_name = f"{checkpoint_name}_{current_time}.json"
            
            checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_name)
            
            # Check if checkpoint already exists in history and warn
            existing = [cp for cp in self.checkpoint_history if cp["path"] == checkpoint_path]
            if existing:
                logger.warning(f"Checkpoint {checkpoint_name} already exists, attempting replacement")
            
            # Create the checkpoint using the gameplay controller's save method
            if self.gameplay_controller.save_game_state(checkpoint_path):
                # Keep the previous entry and retention set until the disk commit succeeds.
                if existing:
                    self.checkpoint_history = [cp for cp in self.checkpoint_history if cp["path"] != checkpoint_path]
                # Add to checkpoint history
                checkpoint_info = {
                    "filename": checkpoint_name,
                    "path": checkpoint_path,
                    "timestamp": current_time,
                    "game_ticks": current_time,
                    "character_count": len(self.gameplay_controller.characters)
                }
                self.checkpoint_history.append(checkpoint_info)
                
                # Update last checkpoint time
                self.last_checkpoint_time = current_time
                
                # Reset failure counter on success
                self.consecutive_failures = 0
                
                # Cleanup old checkpoints and validate history
                self._cleanup_old_checkpoints()
                self._validate_checkpoint_history()
                
                logger.info(f"Checkpoint created: {checkpoint_name}")
                return True
            else:
                logger.error(f"Failed to create checkpoint: {checkpoint_name}")
                self.consecutive_failures += 1
                self._check_failure_threshold()
                return False
                
        except Exception as e:
            logger.error(f"Error creating checkpoint: {e}")
            self.consecutive_failures += 1
            self._check_failure_threshold()
            return False
        finally:
            self._checkpoint_lock.release()
    
    def _check_failure_threshold(self):
        """Check if consecutive failures exceed threshold and notify user."""
        if self.consecutive_failures >= self.max_failure_warning_threshold:
            logger.error(f"Checkpoint system has failed {self.consecutive_failures} times consecutively")
            # Notify user with high priority
            if hasattr(self.gameplay_controller, 'add_event_notification'):
                self.gameplay_controller.add_event_notification(
                    f"Auto-save failing: {self.consecutive_failures} consecutive errors",
                    "high"
                )
    
    def _validate_checkpoint_history(self):
        """Validate checkpoint history against filesystem and remove invalid entries."""
        try:
            valid_checkpoints = []
            for cp in self.checkpoint_history:
                if os.path.exists(cp["path"]):
                    valid_checkpoints.append(cp)
                else:
                    logger.debug(f"Removing invalid checkpoint from history: {cp['filename']}")
            
            # Update history with only valid checkpoints
            if len(valid_checkpoints) != len(self.checkpoint_history):
                logger.info(f"Cleaned {len(self.checkpoint_history) - len(valid_checkpoints)} invalid entries from checkpoint history")
                self.checkpoint_history = valid_checkpoints
        except Exception as e:
            logger.error(f"Error validating checkpoint history: {e}")
    
    def restore_checkpoint(self, checkpoint_index: int = -1) -> bool:
        """
        Restore game state from a checkpoint.
        
        Args:
            checkpoint_index: Index in checkpoint history (-1 for most recent)
            
        Returns:
            bool: True if restoration was successful
        """
        if not self._world_allows_checkpoint():
            return False
        # Prevent concurrent checkpoint operations using thread-safe lock
        if not self._checkpoint_lock.acquire(blocking=False):
            logger.debug("Checkpoint operation already in progress, skipping restore")
            return False
        
        try:
            if not self.checkpoint_history:
                logger.warning("No checkpoints available to restore")
                return False
            
            # Get checkpoint info
            if checkpoint_index < 0:
                checkpoint_index = len(self.checkpoint_history) + checkpoint_index
            
            if checkpoint_index < 0 or checkpoint_index >= len(self.checkpoint_history):
                logger.error(f"Invalid checkpoint index: {checkpoint_index}")
                return False
            
            checkpoint_info = self.checkpoint_history[checkpoint_index]
            checkpoint_path = checkpoint_info["path"]
            
            # Verify checkpoint file exists
            if not os.path.exists(checkpoint_path):
                logger.error(f"Checkpoint file not found: {checkpoint_path}")
                return False
            
            # Restore the checkpoint
            if self.gameplay_controller.load_game_state(checkpoint_path):
                logger.info(f"Restored checkpoint: {checkpoint_info['filename']}")
                return True
            else:
                logger.error(f"Failed to restore checkpoint: {checkpoint_info['filename']}")
                return False
                
        except Exception as e:
            logger.error(f"Error restoring checkpoint: {e}")
            return False
        finally:
            self._checkpoint_lock.release()
    
    def _world_allows_checkpoint(self):
        controller = self.gameplay_controller
        validate = getattr(type(controller), '_validate_live_world', None)
        return validate is None or validate(controller, actors=True)

    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints beyond the maximum limit."""
        try:
            while len(self.checkpoint_history) > self.max_checkpoints:
                # Remove oldest checkpoint
                old_checkpoint = self.checkpoint_history.pop(0)
                
                # Delete the file if it exists
                if os.path.exists(old_checkpoint["path"]):
                    try:
                        os.remove(old_checkpoint["path"])
                        logger.debug(f"Removed old checkpoint: {old_checkpoint['filename']}")
                    except Exception as e:
                        logger.warning(f"Failed to delete old checkpoint file: {e}")
                        
        except Exception as e:
            logger.error(f"Error cleaning up old checkpoints: {e}")
    
    def get_checkpoint_list(self) -> list:
        """Get list of available checkpoints."""
        return [
            {
                "index": i,
                "filename": cp["filename"],
                "timestamp": cp["timestamp"],
                "character_count": cp["character_count"]
            }
            for i, cp in enumerate(self.checkpoint_history)
        ]
    
    def set_checkpoint_interval(self, interval_ms: int):
        """Set the automatic checkpoint interval in milliseconds."""
        if interval_ms < 10000:  # Minimum 10 seconds
            logger.warning("Checkpoint interval too short, setting to 10 seconds")
            interval_ms = 10000
        self.checkpoint_interval = interval_ms
        logger.info(f"Checkpoint interval set to {interval_ms}ms ({interval_ms/1000:.1f}s)")
    
    def enable_auto_checkpoint(self, enabled: bool):
        """Enable or disable automatic checkpointing."""
        self.auto_checkpoint_enabled = enabled
        logger.info(f"Automatic checkpointing {'enabled' if enabled else 'disabled'}")
    
    def recover_from_corruption(self) -> bool:
        """
        Attempt to recover from corrupted save by restoring the most recent valid checkpoint.
        
        Returns:
            bool: True if recovery was successful
        """
        try:
            logger.info("Attempting to recover from corruption...")
            
            # Try checkpoints from most recent to oldest
            for i in range(len(self.checkpoint_history) - 1, -1, -1):
                checkpoint_info = self.checkpoint_history[i]
                
                # Verify checkpoint file is readable
                try:
                    with open(checkpoint_info["path"], 'r') as f:
                        json.load(f)
                    
                    # If we can read it, try to restore it
                    if self.restore_checkpoint(i):
                        logger.info(f"Successfully recovered from checkpoint: {checkpoint_info['filename']}")
                        return True
                        
                except Exception as e:
                    logger.warning(f"Checkpoint {checkpoint_info['filename']} is corrupted: {e}")
                    continue
            
            logger.error("No valid checkpoints found for recovery")
            return False
            
        except Exception as e:
            logger.error(f"Error during corruption recovery: {e}")
            return False


class SystemRecoveryManager:
    """Separate clean bootstrap from explicitly safe runtime retry."""

    max_recovery_attempts = 3

    def __init__(self, gameplay_controller: "GameplayController"):
        self.gameplay_controller = gameplay_controller
        self.recovery_attempts = {}

    def retry_bootstrap(self, system_name):
        controller = self.gameplay_controller
        if getattr(controller, '_runtime_graph', None) is not None:
            return False
        try:
            if system_name == 'graph_manager':
                from tiny_globals import get_global_graph_manager
                controller.graph_manager = get_global_graph_manager()
            elif system_name == 'strategy_manager' and controller.graph_manager is not None:
                controller.strategy_manager = StrategyManager(
                    graph_manager=controller.graph_manager,
                    use_llm=controller.config.get('characters', {}).get('use_llm', False),
                )
            elif system_name == 'event_handler' and controller.graph_manager is not None:
                from tiny_storytelling_engine import StorytellingEventHandler
                controller.event_handler = StorytellingEventHandler(controller.graph_manager)
            else:
                return False
            return getattr(controller, system_name, None) is not None
        except Exception as error:
            logger.error("Bootstrap retry for %s failed: %s", system_name, error)
            return False

    def attempt_recovery(self, system_name: str) -> bool:
        """Retry a known-safe draw. Healthy or unavailable systems are not recoveries."""
        if system_name != 'map_controller':
            return False
        return self.gameplay_controller._retry_recovery_draw()

    def get_system_status(self) -> Dict[str, str]:
        controller = self.gameplay_controller
        result = {name: 'healthy' if getattr(controller, name, None) is not None else 'failed'
                  for name in ('strategy_manager', 'graph_manager', 'event_handler', 'action_system',
                               'map_controller', 'storytelling_system')}
        result['characters'] = 'healthy' if getattr(controller, 'characters', None) is not None else 'failed'
        journal = getattr(controller, '_recovery', None)
        if controller.headless:
            result['map_controller'] = 'disabled'
        elif journal is not None and journal.render_incident is not None:
            result['map_controller'] = 'degraded'
        return result


class GameplayController:
    _visual_sessions = WeakSet()

    @classmethod
    def from_actor_snapshot(cls, document, *, time_manager, config=None, memory_mode='basic'):
        """Build a paused controller for the actor/world stage of portable restoration."""
        from tiny_actor_restore import restore_actors

        restored = restore_actors(document, time_manager=time_manager, memory_mode=memory_mode)
        candidate = cls.__new__(cls)
        try:
            candidate.__init__(graph_manager=restored.world.graph, config=config, _restored=restored)
        except BaseException as error:
            if hasattr(candidate, '_temporary_checkpoint_directory'):
                try:
                    candidate.close()
                except BaseException as cleanup_error:
                    error.add_note(f'Could not close the staged controller: {cleanup_error}')
            raise
        return candidate

    def capture_actor_snapshot(self, document):
        """Fill the live actor, relationship and plan sections of a detached v1 document."""
        from tiny_actor_restore import capture_actors

        return capture_actors(document, self)

    def __init__(
        self, graph_manager: GraphManager = None, config: Dict[str, Any] = None, *, _restored=None
    ):
        """Initialize the gameplay controller with improved error handling and configuration."""
        self.config = deepcopy(config or {})
        planning = self.config.get('planning', {})
        for key, default in (('action_interval_seconds', 1.), ('retry_cooldown_seconds', 5.)):
            value = planning.get(key, default)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'planning.{key} must be positive and finite')
        self._action_interval = planning.get('action_interval_seconds', 1.)
        self._retry_cooldown = planning.get('retry_cooldown_seconds', 5.)
        for key in ('max_recovery_attempts', 'max_pending_requests'):
            if type(planning.get(key, 3 if key == 'max_recovery_attempts' else 16)) is not int or planning.get(key, 3 if key == 'max_recovery_attempts' else 16) <= 0:
                raise ValueError(f'planning.{key} must be a positive integer')
        self._max_recovery_attempts = planning.get('max_recovery_attempts', 3)
        self._max_pending_requests = planning.get('max_pending_requests', 16)
        if _restored is not None and any(
                len(record['pending']) > self._max_pending_requests for record in _restored.plans.values()):
            raise SnapshotFormatError('plans: saved queue exceeds controller capacity')
        self._plan_records = {}
        self._execution_bindings = None
        self._planning_time = 0. if _restored is None else _restored.elapsed_seconds
        self._recovery = RecoveryJournal()
        self._runtime_graph = None
        self._legacy_handlerless_events = False
        self._recovery_export_notice = ''
        self._request_counter = 0
        self.plan_request_receipts = deque(maxlen=100)
        self.headless = bool(self.config.get("headless", False))
        self._owns_display = self._owns_font = False
        self._owns_display_surface = False
        self._temporary_checkpoint_directory = None
        self.screen = self.clock = self.map_controller = None
        self.ui_panels = {}
        self.ui_fonts = {}
        self.initialization_errors = []
        self.running = True
        self.paused = _restored is not None
        self.time_scale_factor = 1.0 # Added for time scaling
        self._cached_speed_text = None
        self._last_time_scale_factor = None
        self._minimap_scaled_surface = None
        self._minimap_cache_key = None
        self._overview_scaled_surface = None
        self._overview_cache_key = None
        performance_config = self.config.get("performance_monitoring", {})
        history_size = max(10, int(performance_config.get("history_size", 120)))
        self._frame_time_history = deque(maxlen=history_size)
        self._stage_timing_history = deque(maxlen=history_size)
        self._frames_since_performance_log = 0
        self.performance_metrics = {
            "enabled": performance_config.get("enabled", True),
            "history_size": history_size,
            "log_interval_frames": max(
                1, int(performance_config.get("log_interval_frames", 120))
            ),
            "frames_observed": 0,
            "last_frame_ms": 0.0,
            "average_frame_ms": 0.0,
            "peak_frame_ms": 0.0,
            "effective_fps": 0.0,
            "target_frame_time_ms": 0.0,
            "stage_timings_ms": {},
            "optimization_suggestions": [],
        }


        # Initialize recovery manager
        self.recovery_manager = SystemRecoveryManager(self)
        
        # Initialize checkpoint manager for game state persistence
        checkpoint_config = self.config.get("checkpoint", {})
        if (self.headless or _restored is not None) and "directory" not in checkpoint_config:
            self._temporary_checkpoint_directory = tempfile.TemporaryDirectory(prefix="tiny-village-")
            checkpoint_dir = self._temporary_checkpoint_directory.name
        else:
            checkpoint_dir = checkpoint_config.get("directory", "saves/checkpoints")
        self.checkpoint_manager = CheckpointManager(self, checkpoint_dir)
        
        # Configure checkpointing
        checkpoint_interval = checkpoint_config.get("interval_ms", 300000)  # 5 minutes default
        self.checkpoint_manager.set_checkpoint_interval(checkpoint_interval)
        
        auto_checkpoint = checkpoint_config.get("auto_enabled", True)
        self.checkpoint_manager.enable_auto_checkpoint(auto_checkpoint)
        
        logger.info(f"Checkpoint manager initialized (interval: {checkpoint_interval}ms, auto: {auto_checkpoint})")

        # Initialize core systems with error handling and recovery

        # Initialize graph manager if not provided
        if graph_manager is None:
            try:
                from tiny_globals import get_global_graph_manager
                self.graph_manager = get_global_graph_manager()
            except Exception as e:
                logger.error(f"Failed to initialize GraphManager: {e}")
                self.graph_manager = None
                self.initialization_errors.append("GraphManager initialization failed")
                self.recovery_manager.retry_bootstrap("graph_manager")

        else:
            self.graph_manager = graph_manager

        try:
            self.strategy_manager = (_restored.strategy_manager if _restored is not None else StrategyManager(
                graph_manager=self.graph_manager,
                use_llm=self.config.get("characters", {}).get("use_llm", False),
            ))
        except Exception as e:
            logger.error(f"Failed to initialize StrategyManager: {e}")
            self.strategy_manager = None
            self.initialization_errors.append("StrategyManager initialization failed")
            # Attempt immediate recovery
            self.recovery_manager.retry_bootstrap("strategy_manager")


        # Initialize event handler (using narrative-aware handler)
        try:
            from tiny_storytelling_engine import StorytellingEventHandler
            self.event_handler = (
                StorytellingEventHandler(self.graph_manager) if self.graph_manager else None
            )
        except Exception as e:
            logger.error(f"Failed to initialize StorytellingEventHandler: {e}")
            self.event_handler = None
            self.initialization_errors.append("StorytellingEventHandler initialization failed")
            self.recovery_manager.retry_bootstrap("event_handler")

        # Initialize storytelling system and wire to event handler
        try:
            from tiny_storytelling_system import StorytellingSystem
            self.storytelling_system = StorytellingSystem(self.event_handler)
            
            # Wire the event handler to forward events to the storytelling system
            if hasattr(self.event_handler, 'storytelling_system'):
                self.event_handler.storytelling_system = self.storytelling_system
            
            logger.info("Storytelling system initialized and wired to event handler")
        except Exception as e:
            logger.error(f"Failed to initialize StorytellingSystem: {e}")
            self.storytelling_system = None
            self.initialization_errors.append("StorytellingSystem initialization failed")

        if not self.headless:
            self._initialize_rendering(None if _restored is None else _restored.world)
            self._visual_sessions.add(self)

        # Initialize ActionResolver
        self.action_resolver = None

        # Initialize other game systems
        self.characters = {}
        self.events = []
        self.game_statistics = {
            "actions_executed": 0,
            "actions_failed": 0,
            "characters_created": 0,
            "errors_recovered": 0,
        }
        # Instance-level dictionary to track achievements for this game session.
        # Initialized here during the instantiation of GameplayController.
        self.global_achievements = {
            "village_milestones": {
                "first_character_created": False,
                "five_characters_active": False,
                "successful_harvest": False,
                "trade_established": False,
                "first_week_survived": False,
            },
            "social_achievements": {
                "first_friendship": False,
                "community_event": False,
                "conflict_resolved": False,
            },
            "economic_achievements": {
                "first_transaction": False,
                "wealthy_villager": False,
                "market_established": False,
            },
        }

        # Required simulation failures propagate; no substitute Characters.
        try:
            if _restored is None:
                self.initialize_game_systems()
            else:
                self._bind_restored_actor_systems(_restored)
            required = (self.graph_manager, self.strategy_manager, self.event_handler,
                        self.action_system, self.gametime_manager)
            if any(service is None for service in required):
                raise RuntimeError("Required simulation service initialization failed")
        except Exception:
            self.close()
            raise

        # A bounded headless check must not generate config files or read implicit
        # user preferences that could re-enable rendering or model services.
        if not self.headless and _restored is None:
            self.setup_user_driven_configuration()

        # Initialize feature systems (delegate social networks to GraphManager)
        self.implement_achievement_system()
        self.implement_weather_system()
        # Social network system is now handled by GraphManager - removed separate implementation
        self.implement_quest_system()

        # Initialize world events for emergent storytelling
        self.initialize_world_events()
        # Initialize modular UI system
        self._init_ui_system()
        self._runtime_graph = self.graph_manager
        self._runtime_world_graph = self.graph_manager.G
        self._runtime_strategy = self.strategy_manager
        self._runtime_handler = self.event_handler
        self._runtime_resolver = self.action_resolver
        self._runtime_actors = {character.uuid: character for character in self.characters.values()}
        self._runtime_map = self.map_controller
        self._runtime_time_manager = self.gametime_manager
        if _restored is None:
            self.graph_manager.economic_simulation = EconomicSimulation(self.graph_manager)
        self.economic_simulation = self.graph_manager.economic_simulation
        self._runtime_economy = self.economic_simulation
        if _restored is not None:
            self._install_restored_plans(_restored.plans, _restored.request_counter)

        # Log initialization status
        if self.initialization_errors:
            logger.warning(
                f"Initialization completed with {len(self.initialization_errors)} errors: {self.initialization_errors}"
            )
        else:
            logger.info("GameplayController initialized successfully")

    def _bind_restored_actor_systems(self, restored):
        from tiny_animation_system import AnimationSystem

        self.action_system = restored.action_system
        self.action_resolver = ActionResolver(action_system=self.action_system, graph_manager=self.graph_manager)
        self.gametime_manager = restored.time_manager
        self.animation_system = AnimationSystem()
        self.building_manager = restored.world.building_manager
        self.characters = {actor.uuid: actor for actor in restored.active_actors}
        self._restored_world = restored.world
        # Supported relationships are already installed on the candidate graph.
        self._restored_relationships = restored.relationships
        self._restored_economy = restored.economy
        if self.map_controller is not None:
            for actor in restored.active_actors:
                actor.position = pygame.Vector2(actor.position)
            self.map_controller.characters.update(self.characters)

    def _install_restored_plans(self, records, request_counter):
        for identity, saved in records.items():
            self._plan_records[identity] = {
                'actor': saved['actor'], 'accumulator': saved['interval_fraction'] * self._action_interval,
                'active': saved['active'], 'pending': saved['pending'],
            }
        self._request_counter = request_counter
        self._execution_bindings = (self.graph_manager, self.strategy_manager)

    def _initialize_rendering(self, restored_world=None):
        """Initialize actual Pygame resources only for visual use."""
        global pygame, MapController
        import pygame
        from tiny_map_controller import MapController
        try:
            # Initialize only the subsystems this renderer needs. Top-level
            # get_init() does not identify independently initialized resources.
            self._owns_display = not pygame.display.get_init()
            if self._owns_display:
                pygame.display.init()
            self._owns_font = not pygame.font.get_init()
            if self._owns_font:
                pygame.font.init()
            self.screen = pygame.display.get_surface()
            if self.screen is None:
                self.screen = pygame.display.set_mode((
                    self.config.get("screen_width", 800), self.config.get("screen_height", 600)
                ))
                self._owns_display_surface = True
                pygame.display.set_caption("Tiny Village")
            self.clock = pygame.time.Clock()
            if restored_world is not None:
                self.map_controller = MapController.from_restored_world(restored_world)
                return
            map_config = self.config.get("map", {})
            self.map_controller = MapController(
                map_config.get("image_path"),
                map_data={"width": map_config.get("width", 100),
                          "height": map_config.get("height", 100),
                          "buildings": self._get_default_buildings(map_config)},
                canvas_size=self.screen.get_size(),
            )
        except Exception:
            self.close()
            raise

    def close(self):
        """Release owned resources; safe for headless, failed and repeated cleanup."""
        self.running = False
        self._clear_plan_execution()
        self._visual_sessions.discard(self)
        if pygame is not None:
            successor = next((session for session in self._visual_sessions
                              if self.screen is not None and session.screen is self.screen), None)
            if successor is not None:
                # The candidate and source hold the same process-wide display and fonts.
                successor._owns_display |= self._owns_display
                successor._owns_display_surface |= self._owns_display_surface
                successor._owns_font |= self._owns_font
            else:
                if self._owns_display:
                    pygame.display.quit()
                elif self._owns_display_surface and pygame.display.get_surface() is self.screen:
                    # Restore a host display subsystem that began without a window.
                    pygame.display.quit()
                    pygame.display.init()
                if self._owns_font:
                    pygame.font.quit()
        self._owns_display = self._owns_font = False
        self._owns_display_surface = False
        self.screen = self.clock = self.map_controller = None
        self.ui_panels = {}
        self.ui_fonts = {}
        if self._temporary_checkpoint_directory is not None:
            self._temporary_checkpoint_directory.cleanup()
            self._temporary_checkpoint_directory = None

    def _init_ui_system(self):
        """Initialize UI only for an enabled real renderer."""
        if self.headless:
            return
        try:
            # Create UI panels with positions
            self.ui_panels = {
                'character_info': CharacterInfoPanel('character_info', position=(10, 10)),
                'game_status': GameStatusPanel('game_status', position=(10, 35)),
                'time_controls': TimeControlPanel('time_controls', position=(10, 120)),
                'weather': WeatherPanel('weather', position=(10, 170)),
                'village_overview': VillageOverviewPanel('village_overview', position=(10, 220)),
                'stats': StatsPanel('stats', position=(10, 320)),
                'achievements': AchievementPanel('achievements', position=(10, 380)),
                'selected_character': SelectedCharacterPanel('selected_character', position=(10, 480)),
                'event_notifications': EventNotificationPanel('event_notifications', position=(400, 10)),
                'building_interaction': BuildingInteractionPanel('building_interaction', position=(0, 0), visible=False),
                'instructions': InstructionsPanel('instructions', position=(10, None))  # Position set dynamically
            }
            
            # Create font dictionary for consistent font usage
            self.ui_fonts = {
                'normal': pygame.font.Font(None, 24),
                'small': pygame.font.Font(None, 18),
                'tiny': pygame.font.Font(None, 16)
            }
            
            logger.info("Enhanced modular UI system initialized")
            
        except Exception as e:
            logger.error(f"Error initializing UI system: {e}")
            # Fallback to empty panels dict
            self.ui_panels = {}
            self.ui_fonts = {
                'normal': pygame.font.Font(None, 24),
                'small': pygame.font.Font(None, 18),
                'tiny': pygame.font.Font(None, 16)
            }

    def _get_default_buildings(self, map_config: Dict) -> List[Dict]:
        """Get buildings configuration with dynamic loading support."""

        # Try to load buildings from external file first
        buildings_file = map_config.get("buildings_file")
        if buildings_file:
            try:
                buildings = self._load_buildings_from_file(buildings_file)
                if buildings:
                    logger.info(
                        f"Loaded {len(buildings)} buildings from {buildings_file}"
                    )
                    return buildings
            except Exception as e:
                logger.warning(f"Failed to load buildings from {buildings_file}: {e}")

        # Fallback to default buildings
        default_buildings = [
            {
                "name": "Town Hall",
                "rect": pygame.Rect(100, 150, 50, 50),
                "type": "civic",
            },
            {
                "name": "Market",
                "rect": pygame.Rect(200, 100, 40, 40),
                "type": "commercial",
            },
            {"name": "Tavern", "rect": pygame.Rect(300, 200, 45, 45), "type": "social"},
            {
                "name": "Blacksmith",
                "rect": pygame.Rect(150, 300, 35, 35),
                "type": "crafting",
            },
            {
                "name": "Farm",
                "rect": pygame.Rect(400, 350, 60, 40),
                "type": "agricultural",
            },
            {
                "name": "School",
                "rect": pygame.Rect(500, 120, 45, 35),
                "type": "educational",
            },
        ]

        # Allow custom buildings from config
        custom_buildings = map_config.get("buildings", [])
        if custom_buildings:
            # Convert custom building data to pygame.Rect if needed
            for building in custom_buildings:
                if "rect" not in building and "x" in building:
                    building["rect"] = pygame.Rect(
                        building["x"],
                        building["y"],
                        building.get("width", 40),
                        building.get("height", 40),
                    )
                # Add default type if missing
                if "type" not in building:
                    building["type"] = "generic"
            return custom_buildings

        return default_buildings

    def _load_buildings_from_file(self, filepath: str) -> List[Dict]:
        """
        Load building configuration from external file with comprehensive validation.
        
        Supports all building properties including:
        - Required: name, x, y
        - Optional: width (default 40), height (default 40), type, length, stories, num_rooms, address, owner, description, door
        - Additional custom properties are preserved
        
        Args:
            filepath: Path to JSON file containing building definitions
            
        Returns:
            List of building dictionaries ready for instantiation
        """
        try:
            import json
            import os

            if not os.path.exists(filepath):
                logger.warning(f"Buildings file not found: {filepath}")
                return []

            with open(filepath, "r") as f:
                data = json.load(f)

            # Validate JSON structure
            if not isinstance(data, dict):
                logger.error(f"Invalid JSON structure in {filepath}: expected object with 'buildings' array")
                return []
                
            if "buildings" not in data:
                logger.error(f"No 'buildings' array found in {filepath}")
                return []

            buildings = []
            for idx, building_data in enumerate(data.get("buildings", [])):
                try:
                    # Validate required fields
                    required_fields = ["name", "x", "y"]
                    missing_fields = [f for f in required_fields if f not in building_data]
                    if missing_fields:
                        logger.warning(
                            f"Building at index {idx} missing required fields: {missing_fields}. Skipping."
                        )
                        continue
                    
                    # Extract and validate coordinates
                    x = building_data.get("x", 0)
                    y = building_data.get("y", 0)
                    width = building_data.get("width", 40)
                    height = building_data.get("height", 40)
                    
                    # Validate numeric values individually so valid fields are preserved
                    def safe_int(value, default, field_name):
                        try:
                            return int(value)
                        except (ValueError, TypeError) as e:
                            logger.warning(
                                f"Invalid value for '{field_name}' in building '{building_data.get('name')}': {e}. "
                                f"Using default {default}."
                            )
                            return default

                    x = safe_int(x, 0, "x")
                    y = safe_int(y, 0, "y")
                    width = safe_int(width, 40, "width")
                    height = safe_int(height, 40, "height")
                    
                    # Validate building type
                    building_type = building_data.get("type", "building")
                    valid_types = [
                        "residential", "house", "commercial", "shop", "social", "tavern",
                        "crafting", "workshop", "agricultural", "farm", "educational",
                        "school", "library", "civic", "office", "building"
                    ]
                    if building_type not in valid_types:
                        logger.info(
                            f"Building '{building_data.get('name')}' has unrecognized type '{building_type}'. "
                            f"It will use default 'building' interactions."
                        )
                    
                    # Build the building dict
                    building = {
                        "name": building_data.get("name", "Unknown Building"),
                        "type": building_type,
                        "rect": pygame.Rect(x, y, width, height),
                    }

                    # Add optional properties with validation
                    optional_properties = {
                        "length": (int, height),  # Default length to height if not provided
                        "stories": (int, 1),
                        "num_rooms": (int, 1),
                        "address": (str, ""),
                        "owner": (str, None),
                        "description": (str, ""),
                        "door": (dict, None),
                    }
                    
                    for prop, (prop_type, default) in optional_properties.items():
                        if prop in building_data:
                            try:
                                if prop_type == int:
                                    building[prop] = int(building_data[prop])
                                elif prop_type == str:
                                    building[prop] = str(building_data[prop])
                                else:
                                    building[prop] = building_data[prop]
                            except (ValueError, TypeError) as e:
                                logger.warning(
                                    f"Invalid value for property '{prop}' in building '{building['name']}': {e}. Using default."
                                )
                                building[prop] = default
                        elif default is not None:
                            building[prop] = default
                    
                    # Preserve any additional custom properties not explicitly handled
                    excluded_keys = set(
                        ["x", "y", "width", "height", "name", "type"]
                        + list(optional_properties.keys())
                    )
                    for key, value in building_data.items():
                        if key not in excluded_keys and key not in building:
                            building[key] = value

                    buildings.append(building)
                    logger.debug(f"Successfully loaded building: {building['name']}")
                    
                except Exception as e:
                    logger.warning(
                        f"Error processing building at index {idx}: {e}. Skipping this building."
                    )
                    continue

            logger.info(f"Successfully loaded {len(buildings)} buildings from {filepath}")
            return buildings

        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in file {filepath}: {e}")
            return []
        except Exception as e:
            logger.error(f"Error loading buildings from file {filepath}: {e}")
            logger.debug(traceback.format_exc())
            return []

    def initialize_game_systems(self):
        """Initialize all game systems and create characters with improved error handling."""
        system_init_errors = []

        try:
            # Import required systems with error handling
            required_modules = {
                "Character": "tiny_characters",
                "Location": "tiny_locations",
                "ActionSystem": "actions",
                "GameTimeManager": "tiny_time_manager",
                "GameCalendar": "tiny_time_manager",
                "ItemInventory": "tiny_items",
                "ItemObject": "tiny_items",
                "FoodItem": "tiny_items",
            }

            imported_modules = {}
            for class_name, module_name in required_modules.items():
                try:
                    module = __import__(module_name, fromlist=[class_name])
                    imported_modules[class_name] = getattr(module, class_name)
                except Exception as e:
                    logger.error(
                        f"Failed to import {class_name} from {module_name}: {e}"
                    )
                    system_init_errors.append(f"Import {class_name} failed")

            # Initialize core systems with fallbacks
            if "ActionSystem" in imported_modules:
                try:
                    self.action_system = imported_modules["ActionSystem"](graph_manager=self.graph_manager)
                    self.action_system.setup_actions()
                    self.action_resolver = ActionResolver(action_system=self.action_system, graph_manager=self.graph_manager)
                    logger.info("Action system initialized successfully")
                except Exception as e:
                    logger.error(f"ActionSystem initialization failed: {e}")
                    self.action_system = None
                    self.action_resolver = (
                        ActionResolver(graph_manager=self.graph_manager)
                    )  # Fallback without action system but with graph_manager
                    system_init_errors.append("ActionSystem setup failed")
            else:
                self.action_system = None
                self.action_resolver = ActionResolver(graph_manager=self.graph_manager)

            # Initialize time management with fallback
            if (
                "GameCalendar" in imported_modules
                and "GameTimeManager" in imported_modules
            ):
                try:
                    calendar = imported_modules["GameCalendar"]()
                    self.gametime_manager = imported_modules["GameTimeManager"](
                        calendar
                    )
                    logger.info("Time management system initialized")
                except Exception as e:
                    logger.error(f"Time management initialization failed: {e}")
                    self.gametime_manager = None
                    system_init_errors.append("Time management failed")
            else:
                self.gametime_manager = None

            # Initialize animation system with fallback
            try:
                from tiny_animation_system import get_animation_system

                self.animation_system = get_animation_system()
                logger.info("Animation system initialized")
            except Exception as e:
                logger.warning(f"Animation system initialization failed: {e}")
                self.animation_system = None
                # Not adding to errors as animation is optional
            
            # Initialize building management system
            try:
                from tiny_building_manager import BuildingManager
                
                self.building_manager = BuildingManager(live_economy=True)
                logger.info("Building management system initialized")
                
                # Register existing buildings with the manager
                if self.map_controller and hasattr(self.map_controller, 'buildings'):
                    for building in self.map_controller.buildings:
                        try:
                            # Support both dict-based and instance-based buildings
                            if isinstance(building, dict):
                                building_type = building.get("type") or "building"
                            else:
                                building_type = getattr(building, "type", None) or "building"

                            self.building_manager.register_building(
                                self._production_building_id(building), building_type
                            )
                        except Exception as e:
                            logger.warning(
                                f"Failed to register building {building!r}: {e}"
                            )
                    logger.info(f"Registered {len(self.map_controller.buildings)} buildings with manager")
            except Exception as e:
                logger.warning(f"Building management system initialization failed: {e}")
                self.building_manager = None
                # Not adding to errors as building system enhancements are optional

            # Create characters with improved error handling
            character_creation_config = self.config.get("characters", {})
            self.characters = {}

            if self._can_create_characters(imported_modules):
                try:
                    sample_characters = self._create_sample_characters(
                        imported_modules, character_creation_config
                    )
                    self._register_characters(sample_characters)
                    self.game_statistics["characters_created"] = len(self.characters)
                    logger.info(
                        f"Successfully created {len(self.characters)} characters"
                    )
                except Exception as e:
                    logger.error(f"Character creation failed: {e}")
                    system_init_errors.append("Character creation failed")
                    # Create minimal fallback characters
                    self._create_fallback_characters()
            else:
                logger.warning("Cannot create characters due to missing dependencies")
                self._create_fallback_characters()

            # Initialize events system
            self.events = []

            # Log system initialization results
            if system_init_errors:
                raise RuntimeError("Required system initialization failed: " + "; ".join(system_init_errors))
            else:
                logger.info("All game systems initialized successfully")

        except Exception as e:
            logger.error(f"Critical error initializing game systems: {e}")
            logger.error(traceback.format_exc())
            # Ensure minimal fallback state
            self.characters = {}
            self.events = []
            if not hasattr(self, "action_resolver"):
                self.action_resolver = ActionResolver()
            raise RuntimeError("Required character/system initialization failed") from e

    def _can_create_characters(self, imported_modules: Dict) -> bool:
        """Check if we have the minimum required modules to create characters."""
        required_for_characters = ["Character", "Location", "ItemInventory", "FoodItem"]
        return all(module in imported_modules for module in required_for_characters)

    def _create_fallback_characters(self):
        raise RuntimeError("Required real character initialization failed; no substitute is installed")

    def _create_sample_characters(self, imported_modules: Dict, config: Dict):
        """Create sample characters with dynamic configuration and external file support."""
        Character = imported_modules["Character"]
        Location = imported_modules["Location"]
        ItemInventory = imported_modules["ItemInventory"]
        FoodItem = imported_modules["FoodItem"]

        characters = []

        # Get character configuration
        character_count = config.get("count", 4)
        if not isinstance(character_count, int) or character_count < 0:
            raise ValueError("Character count must be a nonnegative integer")
        default_templates = False
        use_custom_data = config.get("use_custom", False)
        characters_file = config.get("characters_file")

        # Try to load characters from external file first
        character_data_list = None
        if characters_file:
            try:
                character_data_list = self._load_characters_from_file(characters_file)
                if character_data_list:
                    logger.info(
                        f"Loaded {len(character_data_list)} characters from {characters_file}"
                    )
            except Exception as e:
                logger.warning(f"Failed to load characters from {characters_file}: {e}")

        # Fallback to config or default data
        if not character_data_list:
            if use_custom_data and "character_data" in config:
                character_data_list = config["character_data"]
            else:
                # Enhanced default character data with more variety
                default_templates = True
                character_data_list = [
                    {
                        "name": "Alice Cooper",
                        "age": 28,
                        "pronouns": "she/her",
                        "job": "Baker",
                        "recent_event": "Opened new bakery",
                        "long_term_goal": "Expand business to neighboring towns",
                        "personality": {"extraversion": 75, "conscientiousness": 85},
                        "specialties": ["baking", "customer_service"],
                    },
                    {
                        "name": "Bob Wilson",
                        "age": 35,
                        "pronouns": "he/him",
                        "job": "Craftsman",
                        "recent_event": "Crafted special sword for mayor",
                        "long_term_goal": "Master legendary crafting techniques",
                        "personality": {"conscientiousness": 90, "openness": 60},
                        "specialties": ["metalworking", "tool_making"],
                    },
                    {
                        "name": "Charlie Green",
                        "age": 42,
                        "pronouns": "they/them",
                        "job": "Farmer",
                        "recent_event": "Harvested record crop",
                        "long_term_goal": "Develop sustainable farming practices",
                        "personality": {"conscientiousness": 80, "agreeableness": 85},
                        "specialties": ["agriculture", "animal_care"],
                    },
                    {
                        "name": "Diana Stone",
                        "age": 31,
                        "pronouns": "she/her",
                        "job": "Teacher",
                        "recent_event": "Student won regional competition",
                        "long_term_goal": "Build the village's first library",
                        "personality": {"openness": 90, "agreeableness": 80},
                        "specialties": ["education", "research"],
                    },
                    {
                        "name": "Erik Thornfield",
                        "age": 27,
                        "pronouns": "he/him",
                        "job": "Security Guard",
                        "recent_event": "Prevented bandit attack",
                        "long_term_goal": "Establish village militia",
                        "personality": {"conscientiousness": 85, "neuroticism": 30},
                        "specialties": ["combat", "security"],
                    },
                    {
                        "name": "Fiona Rivers",
                        "age": 39,
                        "pronouns": "she/her",
                        "job": "Doctor",
                        "recent_event": "Cured mysterious illness",
                        "long_term_goal": "Open medical school",
                        "personality": {"agreeableness": 90, "conscientiousness": 80},
                        "specialties": ["medicine", "herbalism"],
                    },
                ]

        if default_templates:
            templates = character_data_list[:]
            while len(character_data_list) < character_count:
                i = len(character_data_list)
                template = dict(templates[i % len(templates)])
                template["name"] += f" {i + 1}"
                character_data_list.append(template)
        if len(character_data_list) < character_count:
            raise ValueError("Character data contains fewer entries than the requested count")
        character_data_list = character_data_list[:character_count]

        for char_data in character_data_list:
            try:
                character = self._create_single_character(char_data, imported_modules)
                if character:
                    characters.append(character)
                    logger.debug(f"Created character: {char_data['name']}")
            except Exception as e:
                logger.error(
                    f"Error creating character {char_data.get('name', 'Unknown')}: {e}"
                )
                continue

        if len(characters) != character_count:
            raise RuntimeError(f"Required character creation incomplete: {len(characters)}/{character_count}")
        return characters

    def _load_characters_from_file(self, filepath: str) -> List[Dict]:
        """Load character configuration from external file."""
        try:
            import json
            import os

            if not os.path.exists(filepath):
                logger.warning(f"Characters file not found: {filepath}")
                return []

            with open(filepath, "r") as f:
                data = json.load(f)

            characters_data = data.get("characters", [])

            # Validate and sanitize character data
            validated_characters = []
            for char_data in characters_data:
                if "name" in char_data:  # Minimum requirement
                    # Set defaults for missing fields
                    char_data.setdefault("age", random.randint(18, 65))
                    char_data.setdefault("pronouns", "they/them")
                    char_data.setdefault("job", "Villager")
                    char_data.setdefault("recent_event", "Recently joined the village")
                    char_data.setdefault("long_term_goal", "Live a fulfilling life")
                    char_data.setdefault("personality", {})
                    char_data.setdefault("specialties", [])

                    validated_characters.append(char_data)
                else:
                    logger.warning(f"Skipping invalid character data: {char_data}")

            return validated_characters

        except Exception as e:
            logger.error(f"Error loading characters from file {filepath}: {e}")
            return []

    def setup_user_driven_configuration(self):
        """Setup user-driven configuration options for dynamic gameplay setup."""
        try:
            # Create default configuration files if they don't exist
            self._create_default_config_files()

            # Check for user preference file
            user_prefs_file = self.config.get(
                "user_preferences_file", "user_preferences.json"
            )
            if os.path.exists(user_prefs_file):
                try:
                    with open(user_prefs_file, "r") as f:
                        user_prefs = json.load(f)

                    # Apply user preferences to configuration
                    self.config.update(user_prefs)
                    logger.info(f"Applied user preferences from {user_prefs_file}")

                except Exception as e:
                    logger.warning(f"Error loading user preferences: {e}")

        except Exception as e:
            logger.error(f"Error setting up user-driven configuration: {e}")

    def _create_default_config_files(self):
        """Create default configuration files for user customization."""
        try:
            import json
            import os

            # Create characters template file
            characters_template = {
                "characters": [
                    {
                        "name": "Custom Character 1",
                        "age": 25,
                        "pronouns": "they/them",
                        "job": "Artisan",
                        "recent_event": "Moved to the village",
                        "long_term_goal": "Master their craft",
                        "personality": {
                            "extraversion": 60,
                            "openness": 80,
                            "conscientiousness": 70,
                            "agreeableness": 75,
                            "neuroticism": 40,
                        },
                        "specialties": ["crafting", "creativity"],
                        "inventory_items": [
                            {"name": "Tools", "type": "equipment", "quantity": 1},
                            {"name": "Bread", "type": "food", "quantity": 2},
                        ],
                    }
                ]
            }

            characters_file = "custom_characters.json"
            if not os.path.exists(characters_file):
                with open(characters_file, "w") as f:
                    json.dump(characters_template, f, indent=2)
                logger.info(f"Created character template file: {characters_file}")

            # Create buildings template file
            buildings_template = {
                "buildings": [
                    {
                        "name": "Custom Building",
                        "type": "special",
                        "x": 250,
                        "y": 250,
                        "width": 50,
                        "height": 50,
                        "description": "A custom building for special purposes",
                    }
                ]
            }

            buildings_file = "custom_buildings.json"
            if not os.path.exists(buildings_file):
                with open(buildings_file, "w") as f:
                    json.dump(buildings_template, f, indent=2)
                logger.info(f"Created buildings template file: {buildings_file}")

            # Create user preferences template
            user_prefs_template = {
                "screen_width": 1024,
                "screen_height": 768,
                "target_fps": 60,
                "characters": {
                    "count": 6,
                    "use_custom": True,
                    "characters_file": "custom_characters.json",
                },
                "map": {"buildings_file": "custom_buildings.json"},
                "render": {"background_color": [20, 50, 80], "vsync": True},
            }

            prefs_file = "user_preferences.json"
            if not os.path.exists(prefs_file):
                with open(prefs_file, "w") as f:
                    json.dump(user_prefs_template, f, indent=2)
                logger.info(f"Created user preferences template: {prefs_file}")

        except Exception as e:
            logger.error(f"Error creating default config files: {e}")

    def _create_single_character(self, char_data: Dict, imported_modules: Dict):
        """Create a single character with error handling."""
        Character = imported_modules["Character"]
        Location = imported_modules["Location"]
        ItemInventory = imported_modules["ItemInventory"]
        FoodItem = imported_modules["FoodItem"]

        try:
            # Create basic inventory with error handling
            inventory_items = char_data.get(
                "inventory_items",
                [
                    {
                        "name": "Bread",
                        "type": "food",
                        "quantity": 2,
                        "weight": 1,
                        "value": 1,
                        "description": "Fresh bread",
                        "calories": 200,
                    },
                    {
                        "name": "Apple",
                        "type": "food",
                        "quantity": 1,
                        "weight": 0.5,
                        "value": 2,
                        "description": "Red apple",
                        "calories": 80,
                    },
                ],
            )

            food_items = []
            for item_data in inventory_items:
                try:
                    food_item = FoodItem(
                        name=item_data["name"],
                        description=item_data.get("description", "A food item"),
                        value=item_data.get("value", 1),
                        perishable=item_data.get("perishable", False),
                        weight=item_data.get("weight", 1),
                        quantity=item_data.get("quantity", 1),
                        action_system=(
                            self.action_system
                            if self.action_system
                            else imported_modules.get("ActionSystem", lambda: None)()
                        ),
                        calories=item_data.get("calories", 100),
                    )
                    food_items.append(food_item)
                except Exception as e:
                    logger.warning(
                        f"Failed to create food item {item_data.get('name', 'Unknown')}: {e}"
                    )

            inventory = ItemInventory(food_items=food_items)

            # Create location for character with error handling
            location_name = f"{char_data['name']}'s Home"
            try:
                location = Location(
                    location_name,
                    random.randint(0, 100),
                    random.randint(0, 100),
                    1,
                    1,
                    self.action_system,
                )
            except Exception as e:
                logger.warning(
                    f"Failed to create location for {char_data['name']}: {e}"
                )
                location = None

            # Generate personality traits with defaults
            personality_config = char_data.get("personality", {})
            personality_traits = {
                "extraversion": personality_config.get(
                    "extraversion", random.randint(30, 80)
                ),
                "openness": personality_config.get("openness", random.randint(40, 90)),
                "conscientiousness": personality_config.get(
                    "conscientiousness", random.randint(50, 90)
                ),
                "agreeableness": personality_config.get(
                    "agreeableness", random.randint(40, 85)
                ),
                "neuroticism": personality_config.get(
                    "neuroticism", random.randint(10, 50)
                ),
            }

            # Create character with comprehensive error handling
            character_kwargs = {
                "name": char_data["name"],
                "age": char_data.get("age", random.randint(18, 65)),
                "pronouns": char_data.get("pronouns", "they/them"),
                "physical_appearance": char_data.get("physical_appearance", ""),
                "physical_beauty": char_data.get("physical_beauty"),
                "job": char_data.get("job", "Unemployed"),
                "education_credentials": char_data.get("education_credentials", ()),
                "job_experience_hours": char_data.get("job_experience_hours"),
                "health_status": char_data.get(
                    "health_status", random.randint(80, 100)
                ),
                "hunger_level": char_data.get("hunger_level", random.randint(20, 50)),
                "wealth_money": char_data.get("wealth_money", random.randint(50, 200)),
                "mental_health": char_data.get("mental_health", random.randint(70, 90)),
                "social_wellbeing": char_data.get(
                    "social_wellbeing", random.randint(60, 90)
                ),
                "job_performance": char_data.get(
                    "job_performance", random.randint(70, 95)
                ),
                "community": char_data.get("community", random.randint(50, 80)),
                "recent_event": char_data.get(
                    "recent_event", "Recently joined the village"
                ),
                "long_term_goal": char_data.get(
                    "long_term_goal", "Live a fulfilling life"
                ),
                "inventory": inventory,  # Pass the ItemInventory object we created
                "personality_traits": personality_traits,
                "action_system": self.action_system,
                "gametime_manager": self.gametime_manager,
                "location": location,
                "graph_manager": self.graph_manager,
                "memory_mode": self.config.get("memory", {}).get("mode", "full"),
                "energy": char_data.get("energy", random.randint(60, 100)),
            }

            character = Character(**character_kwargs)
            character.use_llm_decisions = self.config.get("characters", {}).get("use_llm", False)
            return character

        except Exception as e:
            logger.error(
                f"Failed to create character {char_data.get('name', 'Unknown')}: {e}"
            )
            raise RuntimeError(f"Required character {char_data.get('name', 'Unknown')} construction failed") from e

    def _register_characters(self, characters: List):
        """Register characters with game systems."""
        for character in characters:
            try:
                # Add character as a node in the graph
                # Add character to map controller with random starting position
                screen_width = self.config.get("screen_width", 800)
                screen_height = self.config.get("screen_height", 600)

                start_x = random.randint(50, screen_width - 50)
                start_y = random.randint(50, screen_height - 50)
                character.position = (
                    character.location.get_coordinates() if self.headless
                    else pygame.math.Vector2(start_x, start_y)
                )
                if self.graph_manager:
                    # The private spawn region is registered once, at the same point the renderer starts from.
                    if not self.headless:
                        character.location.set_coordinates(*character.position)
                    self.graph_manager.add_location_node(character.location)
                    self.graph_manager.add_character_node(character)
                    self.graph_manager.update_location(character, character.position)
                character.color = (
                    random.randint(100, 255),
                    random.randint(100, 255),
                    random.randint(100, 255),
                )
                character.path = []

                # Register with map controller and local registry
                if self.map_controller:
                    self.map_controller.characters[character.uuid] = character
                self.characters[character.uuid] = character

            except Exception as e:
                raise RuntimeError(f"Required character {character.name} registration failed") from e
        
        # Initialize relationships through GraphManager (single source of truth)
        if self.graph_manager and len(self.characters) > 1:
            self.graph_manager.initialize_character_relationships(self.characters)
            logger.info(f"Initialized social relationships for {len(self.characters)} characters through GraphManager")

    def game_loop(self):
        """Main game loop with configurable frame rate and performance monitoring."""
        if self.headless:
            raise RuntimeError("Headless startup checks use the minimal runner, not the visual game loop")
        # TODO: Add frame rate adjustment based on performance
        # TODO: Add network synchronization for multiplayer
        # TODO: Add mod system integration
        # TODO: Add automated testing hooks
        # TODO: Add real-time configuration updates

        target_fps = max(1, int(self.config.get("target_fps", 60)))

        while self.running:
            frame_cycle_start = time.perf_counter()
            dt = self.clock.tick(target_fps) / 1000.0 * self.time_scale_factor  # Frame time in seconds with time scale factor
            after_tick_time = time.perf_counter()

            self.handle_events()
            after_events_time = time.perf_counter()
            self.update_game_state(dt)
            after_update_time = time.perf_counter()
            self.render()
            after_render_time = time.perf_counter()
            
            # Automatic checkpointing
            try:
                current_time = _ticks_ms()
                if self.checkpoint_manager.should_checkpoint(current_time):
                    if self.checkpoint_manager.create_checkpoint():
                        # Only notify on success with low priority
                        if hasattr(self, 'add_event_notification'):
                            self.add_event_notification("Game auto-saved", "low")
                    # Failure notification is handled by CheckpointManager._check_failure_threshold
            except Exception as e:
                logger.warning(f"Error during automatic checkpointing: {e}")
            after_checkpoint_time = time.perf_counter()

            stage_timings_ms = {
                "tick": (after_tick_time - frame_cycle_start) * 1000.0,
                "events": (after_events_time - after_tick_time) * 1000.0,
                "update": (after_update_time - after_events_time) * 1000.0,
                "render": (after_render_time - after_update_time) * 1000.0,
                "checkpoint": (after_checkpoint_time - after_render_time) * 1000.0,
            }
            self._record_performance_sample(
                (after_checkpoint_time - frame_cycle_start) * 1000.0,
                stage_timings_ms,
                target_fps,
            )

    def _record_performance_sample(
        self, frame_duration_ms: float, stage_timings_ms: Dict[str, float], target_fps: int
    ) -> None:
        """Track rolling frame timings and surface suggestions when performance dips."""
        if not self.performance_metrics.get("enabled", True):
            return

        self._frame_time_history.append(frame_duration_ms)
        self._stage_timing_history.append(stage_timings_ms.copy())

        average_frame_ms = sum(self._frame_time_history) / len(self._frame_time_history)
        peak_frame_ms = max(self._frame_time_history)
        averaged_stage_timings = {}
        if self._stage_timing_history:
            for stage_name in stage_timings_ms:
                averaged_stage_timings[stage_name] = sum(
                    sample.get(stage_name, 0.0) for sample in self._stage_timing_history
                ) / len(self._stage_timing_history)

        target_frame_time_ms = 1000.0 / max(1, target_fps)
        self.performance_metrics.update(
            {
                "frames_observed": len(self._frame_time_history),
                "last_frame_ms": frame_duration_ms,
                "average_frame_ms": average_frame_ms,
                "peak_frame_ms": peak_frame_ms,
                "effective_fps": 1000.0 / frame_duration_ms if frame_duration_ms > 0 else 0.0,
                "target_frame_time_ms": target_frame_time_ms,
                "stage_timings_ms": averaged_stage_timings,
                "optimization_suggestions": self._analyze_frame_performance(
                    average_frame_ms, averaged_stage_timings, target_frame_time_ms
                ),
            }
        )
        self._frames_since_performance_log += 1

        should_log = (
            frame_duration_ms > target_frame_time_ms * 1.15
            and self._frames_since_performance_log
            >= self.performance_metrics["log_interval_frames"]
        )
        if should_log:
            suggestions = self.performance_metrics["optimization_suggestions"]
            suggestion_suffix = (
                f" Suggestions: {'; '.join(suggestions)}" if suggestions else ""
            )
            logger.info(
                "Performance sample: frame %.2fms (avg %.2fms, target %.2fms, fps %.1f).%s",
                frame_duration_ms,
                average_frame_ms,
                target_frame_time_ms,
                self.performance_metrics["effective_fps"],
                suggestion_suffix,
            )
            self._frames_since_performance_log = 0

    def _analyze_frame_performance(
        self,
        average_frame_ms: float,
        stage_timings_ms: Dict[str, float],
        target_frame_time_ms: float,
    ) -> List[str]:
        suggestions: List[str] = []
        if average_frame_ms <= 0:
            return suggestions

        if average_frame_ms > target_frame_time_ms * 1.05:
            suggestions.append(
                "Average frame time is above the target budget; profile the dominant stage first."
            )

        tracked_stage_total = sum(
            duration for stage, duration in stage_timings_ms.items() if stage != "tick"
        )
        if tracked_stage_total <= 0:
            return suggestions

        dominant_stage = max(
            (stage for stage in stage_timings_ms if stage != "tick"),
            key=lambda stage_name: stage_timings_ms.get(stage_name, 0.0),
            default=None,
        )
        if not dominant_stage:
            return suggestions

        dominant_ratio = stage_timings_ms.get(dominant_stage, 0.0) / tracked_stage_total
        if dominant_stage == "render" and dominant_ratio >= 0.45:
            suggestions.append(
                "Rendering dominates frame time; reduce expensive draw work or visual effects."
            )
        elif dominant_stage == "update" and dominant_ratio >= 0.4:
            suggestions.append(
                "Game-state updates dominate frame time; profile AI, events, or world updates."
            )
        elif dominant_stage == "events" and dominant_ratio >= 0.3:
            suggestions.append(
                "Event/input handling is unusually expensive; inspect per-frame event processing."
            )
        elif dominant_stage == "checkpoint" and dominant_ratio >= 0.25:
            suggestions.append(
                "Checkpoint work is spiking frame cost; consider less frequent or deferred saves."
            )

        return suggestions

    def get_performance_summary(self) -> Dict[str, Any]:
        """Expose the latest rolling frame metrics for UI and analytics output."""
        return {
            "frames_observed": self.performance_metrics.get("frames_observed", 0),
            "last_frame_ms": self.performance_metrics.get("last_frame_ms", 0.0),
            "average_frame_ms": self.performance_metrics.get("average_frame_ms", 0.0),
            "peak_frame_ms": self.performance_metrics.get("peak_frame_ms", 0.0),
            "effective_fps": self.performance_metrics.get("effective_fps", 0.0),
            "target_frame_time_ms": self.performance_metrics.get(
                "target_frame_time_ms", 0.0
            ),
            "stage_timings_ms": dict(
                self.performance_metrics.get("stage_timings_ms", {})
            ),
            "optimization_suggestions": list(
                self.performance_metrics.get("optimization_suggestions", [])
            ),
        }

    def handle_events(self):
        """Handle pygame events and user input with improved interaction support."""
        if self.headless:
            return
        # TODO: Implement more sophisticated input handling
        # TODO: Add keyboard shortcuts configuration
        # TODO: Add mouse gesture recognition
        # TODO: Add multi-touch support for mobile
        # TODO: Add gamepad/controller support
        # TODO: Add accessibility features (screen reader, high contrast mode)
        # TODO: Add customizable key bindings
        # TODO: Add input recording and playback for testing

        events = pygame.event.get()
        if events:
            self._validate_live_world(actors=True)
        for event in events:
            if event.type == pygame.QUIT:
                self.running = False
            elif self._runtime_halted():
                if event.type == pygame.KEYDOWN:
                    self._handle_recovery_key(event)
            elif event.type == pygame.KEYDOWN:
                self._handle_keydown(event)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse_click(event)
            elif event.type == pygame.MOUSEWHEEL:
                self._handle_mouse_wheel(event)
            else:
                # Pass events to the Map Controller for handling
                if self.map_controller:
                    try:
                        self.map_controller.handle_event(event)
                    except Exception as e:
                        logger.warning(f"Error handling event in map controller: {e}")
    
    def _handle_mouse_click(self, event):
        """Enhanced mouse click handling for UI and game interactions."""
        if self._runtime_halted():
            return
        try:
            mouse_pos = event.pos
            
            # Check UI panel clicks first
            if self.handle_ui_click(mouse_pos):
                return
            
            # Handle building interactions on right-click
            if event.button == 3:  # Right click
                if self.map_controller:
                    building = self._find_building_at_position(mouse_pos)
                    if building:
                        self.show_building_interaction(building, mouse_pos)
                        return
            
            # Handle character/building selection on left-click
            if event.button == 1:  # Left click
                # Hide building interaction panel
                if hasattr(self, 'ui_panels') and 'building_interaction' in self.ui_panels:
                    self.ui_panels['building_interaction'].visible = False
                
                # Pass to map controller for character/building selection
                if self.map_controller:
                    self.map_controller.handle_event(event)
                    
        except Exception as e:
            logger.error(f"Error handling mouse click: {e}")
    
    def _handle_mouse_wheel(self, event):
        """Handle mouse wheel for zoom and navigation."""
        try:
            # TODO: Implement zoom functionality
            # For now, use wheel for time scale adjustment
            if event.y > 0:  # Scroll up
                self.time_scale_factor = min(5.0, self.time_scale_factor + 0.2)
            elif event.y < 0:  # Scroll down
                self.time_scale_factor = max(0.1, self.time_scale_factor - 0.2)
            
            # Provide feedback
            self.add_event_notification(f"Speed: {self.time_scale_factor:.1f}x", "normal")
            
        except Exception as e:
            logger.error(f"Error handling mouse wheel: {e}")
    
    def _find_building_at_position(self, position):
        """Find building at the given screen position."""
        try:
            if not self.map_controller or not hasattr(self.map_controller, 'map_data'):
                return None
            
            buildings = self.map_controller.map_data.get('buildings', [])
            for building in buildings:
                if 'rect' in building and building['rect'].collidepoint(position):
                    return building
            return None
        except Exception as e:
            logger.error(f"Error finding building at position: {e}")
            return None

    def _handle_keydown(self, event):
        """Handle keyboard input with configurable key bindings and new features."""
        if not self._validate_live_world():
            return self._handle_recovery_key(event)
        # Load key bindings from configuration
        key_bindings = self.config.get(
            "key_bindings",
            {
                "quit": [pygame.K_ESCAPE],
                "pause": [pygame.K_SPACE],
                "reset": [pygame.K_r],
                "save": [pygame.K_s],
                "load": [pygame.K_l],
                "checkpoint": [pygame.K_c],  # Manual checkpoint
                "restore_checkpoint": [pygame.K_v],  # Restore last checkpoint
                "help": [pygame.K_h, pygame.K_F1],
                "debug": [pygame.K_F3],
                "fullscreen": [pygame.K_F11],
                "feature_status": [pygame.K_f],
                "system_recovery": [pygame.K_F5],
                "analytics": [pygame.K_a],
                "increase_speed": [pygame.K_PAGEUP], # Added for time scaling
                "decrease_speed": [pygame.K_PAGEDOWN], # Added for time scaling
                "minimap": [pygame.K_m], # Added for mini-map toggle
                "overview": [pygame.K_o], # Added for overview mode toggle
            },
        )

        if event.key in key_bindings.get("quit", [pygame.K_ESCAPE]):
            self.running = False
        elif event.key in key_bindings.get("pause", [pygame.K_SPACE]):
            # Pause/unpause simulation
            self.paused = not getattr(self, "paused", False)
            logger.info(f"Game {'paused' if self.paused else 'unpaused'}")
        elif event.key in key_bindings.get("reset", [pygame.K_r]):
            # Reset/regenerate characters
            self._reset_characters()
        elif event.key in key_bindings.get("save", [pygame.K_s]):
            # Save game functionality
            save_path = "saves/quicksave.json"
            if self.save_game_state(save_path):
                logger.info(f"Game saved to {save_path}")
                self.add_event_notification("Partial checkpoint saved", "normal")
            else:
                logger.error("Failed to save game")
                self.add_event_notification("Save failed", "high")
        elif event.key in key_bindings.get("load", [pygame.K_l]):
            # Load game functionality
            save_path = "saves/quicksave.json"
            if self.load_game_state(save_path):
                logger.info(f"Game loaded from {save_path}")
                self.add_event_notification("Partial checkpoint restored", "normal")
            else:
                logger.error("Failed to load game")
                self.add_event_notification("Load failed", "high")
        elif event.key in key_bindings.get("checkpoint", [pygame.K_c]):
            # Manual checkpoint
            if self.checkpoint_manager.create_checkpoint("manual_checkpoint"):
                logger.info("Manual checkpoint created")
                self.add_event_notification("Partial checkpoint created", "normal")
            else:
                logger.error("Failed to create checkpoint")
                self.add_event_notification("Checkpoint failed", "high")
        elif event.key in key_bindings.get("restore_checkpoint", [pygame.K_v]):
            # Restore last checkpoint
            if self.checkpoint_manager.restore_checkpoint(-1):
                logger.info("Checkpoint restored")
                self.add_event_notification("Partial checkpoint restored", "normal")
            else:
                logger.error("Failed to restore checkpoint")
                self.add_event_notification("Restore failed", "high")
        elif event.key in key_bindings.get("help", [pygame.K_h, pygame.K_F1]):
            # Cycle help modes
            self.cycle_help_mode()
        elif event.key in key_bindings.get("debug", []):
            # Toggle debug information display
            self._toggle_debug_mode()
        elif event.key in key_bindings.get("fullscreen", []):
            # Toggle fullscreen mode
            self._toggle_fullscreen()
        elif event.key in key_bindings.get("feature_status", [pygame.K_f]):
            # Toggle feature status overlay
            self._show_feature_status = not getattr(self, "_show_feature_status", False)
            logger.info(
                f"Feature status overlay {'shown' if self._show_feature_status else 'hidden'}"
            )
        elif event.key in key_bindings.get("system_recovery", [pygame.K_F5]):
            # Force system recovery attempt
            self._force_system_recovery()
        elif event.key in key_bindings.get("analytics", [pygame.K_a]):
            # Show analytics information
            self._show_analytics_info()
        elif event.key in key_bindings.get("increase_speed", []):
            self.time_scale_factor = min(MAX_SPEED, self.time_scale_factor + SPEED_STEP)
            logger.info(f"Time scale set to: {self.time_scale_factor:.1f}x")
            self._cached_speed_text = None # Invalidate cache on change

        # For decreasing speed
        elif event.key in key_bindings.get("decrease_speed", []): # Ensure this key binding exists or add it
            self.time_scale_factor = max(MIN_SPEED, self.time_scale_factor - SPEED_STEP)
            logger.info(f"Time scale set to: {self.time_scale_factor:.1f}x")
            self._cached_speed_text = None # Invalidate cache on change
        elif event.key in key_bindings.get("minimap", [pygame.K_m]):
            # Toggle mini-map mode
            self._minimap_mode = not getattr(self, "_minimap_mode", False)
            logger.info(f"Mini-map mode {'enabled' if self._minimap_mode else 'disabled'}")
        elif event.key in key_bindings.get("overview", [pygame.K_o]):
            # Toggle overview mode
            self._overview_mode = not getattr(self, "_overview_mode", False)
            logger.info(f"Overview mode {'enabled' if self._overview_mode else 'disabled'}")

    def _show_help_info(self):
        """Display help information."""
        try:
            logger.info("=== TINY VILLAGE HELP ===")
            logger.info("Controls:")
            logger.info("  SPACE - Pause/Unpause")
            logger.info("  R - Reset characters")
            logger.info("  S - Save game")
            logger.info("  L - Load game")
            logger.info("  C - Create checkpoint")
            logger.info("  V - Restore last checkpoint")
            logger.info("  F - Show feature status")
            logger.info("  F5 - Retry a failed map draw when available")
            logger.info("  A - Show analytics")
            logger.info("  M - Toggle mini-map")
            logger.info("  O - Toggle overview mode")
            logger.info("  ESC - Quit")
            logger.info("Features:")
            logger.info("  - Character AI with goals and actions")
            logger.info("  - Automatic checkpointing every 5 minutes")
            logger.info("  - Manual save/load system")
            logger.info("  - Basic quest system")
            logger.info("  - Weather simulation")
            logger.info("  - Social relationship tracking")
            logger.info("  - Achievement system")
            logger.info("  - Automatic error recovery")
        except Exception as e:
            logger.error(f"Error showing help: {e}")

    def _toggle_debug_mode(self):
        """Toggle debug information display."""
        try:
            self._debug_mode = not getattr(self, "_debug_mode", False)
            if self._debug_mode:
                logger.setLevel(logging.DEBUG)
                logger.info("Debug mode enabled")
            else:
                logger.setLevel(logging.INFO)
                logger.info("Debug mode disabled")
        except Exception as e:
            logger.error(f"Error toggling debug mode: {e}")

    def _toggle_fullscreen(self):
        """Toggle fullscreen mode."""
        try:
            # This is a basic implementation - can be enhanced
            flags = pygame.display.get_surface().get_flags()
            if flags & pygame.FULLSCREEN:
                # Switch to windowed
                screen_width = self.config.get("screen_width", 800)
                screen_height = self.config.get("screen_height", 600)
                self.screen = pygame.display.set_mode((screen_width, screen_height))
                logger.info("Switched to windowed mode")
            else:
                # Switch to fullscreen
                self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                logger.info("Switched to fullscreen mode")
        except Exception as e:
            logger.error(f"Error toggling fullscreen: {e}")

    def _handle_recovery_key(self, event):
        if event.key == pygame.K_ESCAPE:
            self.running = False
        elif event.key == pygame.K_d:
            self.export_recovery_diagnostics()

    def _force_system_recovery(self):
        """F5 is never a world reset and cannot clear a fatal latch."""
        return self.recovery_manager.attempt_recovery('map_controller')

    def _retry_recovery_draw(self):
        journal = self._recovery
        incident = journal.render_incident
        if (incident is None or self.headless or not self._validate_live_world()
                or self.screen is None or self.map_controller is None):
            return False
        attempts = self.recovery_manager.recovery_attempts
        count = attempts.get('map_controller', 0)
        limit = self.recovery_manager.max_recovery_attempts
        if count >= limit:
            return False
        count += 1
        attempts['map_controller'] = count
        try:
            self.map_controller.render(self.screen)
            pygame.display.flip()
        except WorldIntegrityError as error:
            self._halt_runtime('presentation', str(error), cause=error)
            return False
        except Exception as error:
            journal.render_incident = self._record_runtime_fault(
                'presentation', 'optional', 'Map redraw failed', cause=error,
                incident_id=incident['incident_id'], retry=count,
                disposition='exhausted' if count >= limit else 'retry_failed',
            )
            return False
        self._record_runtime_fault(
            'presentation', 'optional', 'Map redraw verified',
            incident_id=incident['incident_id'], retry=count, disposition='recovered',
        )
        journal.render_incident = None
        attempts.pop('map_controller')
        self.game_statistics['errors_recovered'] += 1
        return True

    def _show_analytics_info(self):
        """Display analytics information."""
        try:
            logger.info("=== ANALYTICS REPORT ===")

            # Game statistics
            stats = self.game_statistics
            logger.info(f"Game Statistics:")
            logger.info(f"  Actions executed: {stats['actions_executed']}")
            logger.info(f"  Actions failed: {stats['actions_failed']}")
            logger.info(f"  Characters created: {stats['characters_created']}")
            logger.info(f"  Errors recovered: {stats['errors_recovered']}")

            # Action analytics
            if hasattr(self, "action_resolver"):
                analytics = self.action_resolver.get_action_analytics()
                logger.info(f"Action System:")
                logger.info(f"  Success rate: {analytics['success_rate']:.1%}")
                logger.info(f"  Cache size: {analytics['cache_size']}")

                if "action_breakdown" in analytics:
                    logger.info("  Action breakdown:")
                    for action_name, action_stats in analytics[
                        "action_breakdown"
                    ].items():
                        success_rate = (
                            action_stats["successes"] / action_stats["count"]
                            if action_stats["count"] > 0
                            else 0
                        )
                        logger.info(
                            f"    {action_name}: {action_stats['successes']}/{action_stats['count']} ({success_rate:.1%})"
                        )

            # System health
            if hasattr(self, "recovery_manager"):
                system_status = self.recovery_manager.get_system_status()
                healthy_count = sum(
                    1 for status in system_status.values() if status == "healthy"
                )
                logger.info(
                    f"System Health: {healthy_count}/{len(system_status)} systems healthy"
                )

                for system_name, status in system_status.items():
                    logger.info(f"  {system_name}: {status}")

            # Feature status
            feature_status = self.get_feature_implementation_status()
            implemented_features = sum(
                1
                for status in feature_status.values()
                if status in ["BASIC_IMPLEMENTED", "FULLY_IMPLEMENTED"]
            )
            logger.info(
                f"Features: {implemented_features}/{len(feature_status)} implemented"
            )

            performance_summary = self.get_performance_summary()
            if performance_summary["frames_observed"] > 0:
                logger.info("Performance:")
                logger.info(
                    "  Frame time: %.2fms avg / %.2fms last / %.2fms peak",
                    performance_summary["average_frame_ms"],
                    performance_summary["last_frame_ms"],
                    performance_summary["peak_frame_ms"],
                )
                logger.info(
                    "  Effective FPS: %.1f (target frame budget %.2fms)",
                    performance_summary["effective_fps"],
                    performance_summary["target_frame_time_ms"],
                )
                if performance_summary["stage_timings_ms"]:
                    logger.info("  Average stage timings:")
                    for stage_name, duration_ms in performance_summary[
                        "stage_timings_ms"
                    ].items():
                        logger.info(f"    {stage_name}: {duration_ms:.2f}ms")
                for suggestion in performance_summary["optimization_suggestions"]:
                    logger.info(f"  Suggestion: {suggestion}")

        except Exception as e:
            logger.error(f"Error showing analytics: {e}")

    def _reset_characters(self):
        """Explicit legacy reset, never used for automatic recovery."""
        if not self._validate_live_world(actors=True):
            return
        try:
            logger.info("Starting character reset...")

            self._clear_plan_execution()

            # Clear existing characters safely
            if self.map_controller and hasattr(self.map_controller, "characters"):
                self.map_controller.characters.clear()
            self.characters.clear()

            # Get required modules for character creation
            try:
                required_modules = {
                    "Character": __import__(
                        "tiny_characters", fromlist=["Character"]
                    ).Character,
                    "Location": __import__(
                        "tiny_locations", fromlist=["Location"]
                    ).Location,
                    "ItemInventory": __import__(
                        "tiny_items", fromlist=["ItemInventory"]
                    ).ItemInventory,
                    "FoodItem": __import__(
                        "tiny_items", fromlist=["FoodItem"]
                    ).FoodItem,
                }
            except Exception as error:
                self._halt_runtime('reset', 'Character reset could not import its dependencies', cause=error)
                return

            # Create new characters
            character_config = self.config.get("characters", {})
            if self._can_create_characters(required_modules):
                try:
                    sample_characters = self._create_sample_characters(
                        required_modules, character_config
                    )
                    self._register_characters(sample_characters)
                    self._runtime_actors = {actor.uuid: actor for actor in self.characters.values()}

                    logger.info(
                        f"Reset complete - {len(self.characters)} new characters created"
                    )
                    self.game_statistics["characters_created"] += len(self.characters)

                except Exception as error:
                    self._halt_runtime('reset', 'Character reset did not complete', cause=error)
            else:
                self._halt_runtime('reset', 'Character reset cannot construct real Characters')

        except Exception as error:
            self._halt_runtime('reset', 'Character reset did not complete', cause=error)
            if self.map_controller and hasattr(self.map_controller, "characters"):
                self.map_controller.characters = {}

    def _runtime_halted(self):
        journal = getattr(self, '_recovery', None)
        return journal is not None and journal.fatal is not None

    def _record_runtime_fault(self, phase, scope, reason, **context):
        journal = getattr(self, '_recovery', None)
        if journal is None or journal.fatal is not None:
            return None
        if scope == 'world':
            context.setdefault('disposition', 'halted')
        incident = journal.record(phase, scope, reason, self._planning_time, **context)
        logger.log(logging.ERROR if scope == 'world' else logging.WARNING,
                   'Recovery %s (%s): %s', incident['incident_id'], phase, reason)
        return incident

    def _halt_runtime(self, phase, reason, *, cause=None, **context):
        if isinstance(cause, WorldIntegrityError):
            context.setdefault('event_id', cause.event_id)
            context.setdefault('event_name', cause.event_name)
            context.setdefault('settled_events', cause.settled_events)
        return self._record_runtime_fault(phase, 'world', reason, cause=cause, **context)

    def get_recovery_status(self):
        """Return detached diagnostic history and the currently safe recovery actions."""
        journal = self._recovery
        state = 'trusted'
        safe_actions = ()
        if journal.fatal is not None:
            state, safe_actions = 'halted', ('export_diagnostics', 'quit')
        elif journal.render_incident is not None:
            state = 'degraded'
            if self.recovery_manager.recovery_attempts.get('map_controller', 0) < self.recovery_manager.max_recovery_attempts:
                safe_actions = ('retry_draw',)
        return deepcopy({'state': state, 'safe_actions': safe_actions, 'fatal': journal.fatal,
                         'presentation': journal.render_incident, 'actor': journal.actor_incident,
                         'history': tuple(journal.history)})

    def get_system_health_report(self) -> Dict[str, Any]:
        """Return a shareable snapshot of initialization and recovery status.

        A healthy subsystem here means it is initialized, not that its behavior
        or performance has been independently qualified.
        """
        systems = self.recovery_manager.get_system_status()
        for name in ('gametime_manager', 'animation_system'):
            systems[name] = 'healthy' if getattr(self, name, None) is not None else 'failed'
        recovery = self.get_recovery_status()
        required = ('graph_manager', 'strategy_manager', 'event_handler', 'action_system',
                    'gametime_manager', 'characters')
        actor_incident = recovery['actor']
        actor_unresolved = (actor_incident is not None
                            and actor_incident['disposition'] not in ('recovered', 'complete'))
        if recovery['state'] == 'halted' or any(systems[name] == 'failed' for name in required):
            overall = 'critical'
        elif (actor_unresolved
              or any(status in ('failed', 'degraded') for status in systems.values())):
            overall = 'degraded'
        else:
            overall = 'healthy'

        counters = ('actions_executed', 'actions_failed', 'characters_created', 'errors_recovered')
        statistics = {}
        for name in counters:
            value = self.game_statistics.get(name)
            statistics[name] = value if type(value) is int and value >= 0 else None
        return {
            'systems': systems,
            'overall_health': overall,
            'character_count': len(self.characters) if self.characters is not None else None,
            'game_statistics': statistics,
            'initialization_error_count': len(self.initialization_errors),
            'recovery': {
                'state': recovery['state'],
                'safe_actions': list(recovery['safe_actions']),
                'actor_incident': actor_incident is not None,
                'presentation_incident': recovery['presentation'] is not None,
                'history_count': len(recovery['history']),
            },
        }

    @staticmethod
    def _shareable_configuration_values(config, *, legacy=False):
        """Validate and copy only values supported by the settings exchange."""
        if type(config) is not dict or any(type(key) is not str for key in config):
            raise ValueError('config must be a JSON object')
        if not legacy:
            if set(config) - {'target_fps', 'render'}:
                raise ValueError('config contains unsupported fields')
            if set(config) != {'target_fps', 'render'}:
                raise ValueError('config must contain target_fps and render')

        values = {}
        if 'target_fps' in config:
            fps = config['target_fps']
            if type(fps) is not int or fps <= 0:
                raise ValueError('config.target_fps must be a positive integer')
            try:
                float(fps)  # pygame's clock converts this value to a C double.
            except OverflowError:
                raise ValueError('config.target_fps is too large for frame timing') from None
            values['target_fps'] = fps

        if 'render' in config:
            render = config['render']
            if type(render) is not dict or any(type(key) is not str for key in render):
                raise ValueError('config.render must be a JSON object')
            if not legacy:
                if set(render) - {'background_color'}:
                    raise ValueError('config.render contains unsupported fields')
                if 'background_color' not in render:
                    raise ValueError('config.render must contain background_color')
            if 'background_color' in render:
                color = render['background_color']
                if (type(color) is not list or len(color) != 3
                        or any(type(channel) is not int or not 0 <= channel <= 255
                               for channel in color)):
                    raise ValueError('config.render.background_color must be an array of three integers from 0 to 255')
                values['background_color'] = color.copy()

        if not values:
            raise ValueError('config must contain a supported setting')
        return values

    def export_configuration(self) -> Dict[str, Any]:
        """Export detached, validated settings without runtime or environment data."""
        render = self.config.get('render', {})
        if type(render) is not dict:
            raise ValueError('config.render must be a JSON object')
        color = render.get('background_color', [20, 50, 80])
        # Python callers may have configured pygame with a tuple; JSON uses arrays.
        if type(color) is tuple:
            color = list(color)
        values = self._shareable_configuration_values({
            'target_fps': self.config.get('target_fps', 60),
            'render': {'background_color': color},
        })
        return {'version': 1, 'config': {
            'target_fps': values['target_fps'],
            'render': {'background_color': values['background_color']},
        }}

    def import_configuration(self, document: Dict[str, Any]) -> bool:
        """Apply validated shareable settings, or leave the controller unchanged.

        Version 1 is a strict envelope. Archived version '1.0' may contain
        other historical fields; only supported fields present there are used.
        Rejections are logged without including supplied keys or values.
        """
        try:
            if type(document) is not dict or any(type(key) is not str for key in document):
                raise ValueError('document must be a JSON object')
            version = document.get('version')
            if type(version) is int and version == 1:
                legacy = False
                if set(document) - {'version', 'config'}:
                    raise ValueError('document contains unsupported fields')
            elif type(version) is str and version == '1.0':
                legacy = True
            else:
                raise ValueError('version must be 1 or the archived version 1.0')
            if 'config' not in document:
                raise ValueError('document must contain config')
            values = self._shareable_configuration_values(document['config'], legacy=legacy)
            if type(self.config) is not dict:
                raise ValueError('current config must be an object')
            if ('background_color' in values and 'render' in self.config
                    and type(self.config['render']) is not dict):
                raise ValueError('current config.render must be an object')
        except ValueError as error:
            logger.warning('Configuration import rejected: %s', error)
            return False

        if 'target_fps' in values:
            self.config['target_fps'] = values['target_fps']
        if 'background_color' in values:
            self.config.setdefault('render', {})['background_color'] = values['background_color']
        return True

    def export_recovery_diagnostics(self, filepath=None):
        """Export failure metadata, never a save or raw prompt/exception contents."""
        temporary_path = None
        try:
            if filepath is None:
                directory = Path('diagnostics')
                directory.mkdir(exist_ok=True)
                filepath = directory / f'recovery-{uuid4()}.json'
            filepath = Path(filepath)
            status = self.get_recovery_status()
            records = [*status['history'], status['fatal'], status['presentation'], status['actor']]
            for record in {id(record): record for record in records}.values():
                if record is not None:
                    record['cause'] = [cause['type'] for cause in record['cause']
                                       if isinstance(cause, dict)]
                    if record['scope'] == 'actor':
                        record['reason'] = 'See affected phase and attempt identifiers'
            with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=filepath.parent, prefix='.recovery-',
                delete=False,
            ) as handle:
                temporary_path = handle.name
                json.dump(status, handle, indent=2)
                handle.write('\n')
            os.link(temporary_path, filepath)  # Publish the complete file without overwriting.
            self._recovery_export_notice = f'Diagnostics exported to {filepath}'
            logger.info('%s', self._recovery_export_notice)
            return True
        except (OSError, ValueError, TypeError) as error:
            self._recovery_export_notice = f'Diagnostics export failed ({type(error).__name__})'
            logger.warning('%s', self._recovery_export_notice)
            return False
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError:
                    logger.warning('Could not remove temporary recovery report')

    def _assert_live_world(self, *, actors=False):
        """Check ownership without clearing queues or choosing a replacement."""
        if self._runtime_halted():
            raise WorldIntegrityError('The simulation is halted')
        graph = getattr(self, '_runtime_graph', None)
        if graph is None:  # Legacy standalone adapters are not initialized sessions.
            return
        if (self.graph_manager is not graph or graph.G is not self._runtime_world_graph
                or graph.world_state.graph is not graph.G):
            raise WorldIntegrityError('Authoritative graph binding changed')
        if (self.strategy_manager is not self._runtime_strategy
                or self.strategy_manager.graph_manager is not graph
                or self.strategy_manager.goap_planner.graph_manager is not graph):
            raise WorldIntegrityError('Strategy or GOAP planner binding changed')
        generator = getattr(self.action_system, 'action_generator', None)
        if (getattr(generator, 'graph_manager', None) is not graph
                or self.action_resolver is not self._runtime_resolver
                or self.action_resolver.graph_manager is not graph
                or self.action_resolver.action_system is not self.action_system):
            raise WorldIntegrityError('Action system or resolver binding changed')
        if self.event_handler is not None:
            if (self.event_handler is not self._runtime_handler
                    or self.event_handler.graph_manager is not graph
                    or self.event_handler.effect_dispatcher.graph_manager is not graph):
                raise WorldIntegrityError('Event handler binding changed')
        elif not self._legacy_handlerless_events:
            raise WorldIntegrityError('Live event handler is unavailable')
        if (self.gametime_manager is not self._runtime_time_manager
                or (not self.headless and self.map_controller is not self._runtime_map)):
            raise WorldIntegrityError('A required live simulation service binding changed')
        if (self.economic_simulation is not self._runtime_economy
                or graph.economic_simulation is not self._runtime_economy):
            raise WorldIntegrityError('Live economy binding changed')
        if self.characters is None:
            raise WorldIntegrityError('Live Character registry is unavailable')
        if actors:
            present = {}
            for character in self.characters.values():
                identity = character.uuid
                if present.setdefault(identity, character) is not character:
                    raise WorldIntegrityError('Conflicting registered Character identities')
                try:
                    registered = resolve_registered_actor(graph, identity)
                except (KeyError, ValueError, TypeError, AttributeError) as error:
                    raise WorldIntegrityError('Registered Character no longer resolves') from error
                if (self._runtime_actors.get(identity, character) is not character
                        or character.graph_manager is not graph or registered is not character):
                    raise WorldIntegrityError('Registered Character binding changed')
            if (self._runtime_actors.keys() | self._plan_records.keys()) - present.keys():
                raise WorldIntegrityError('A registered Character was lost from the live registry')
            self._runtime_actors.update(present)

    def _validate_live_world(self, *, actors=False):
        if self._runtime_halted():
            return False
        try:
            self._assert_live_world(actors=actors)
        except Exception as error:
            reason = str(error) if isinstance(error, WorldIntegrityError) else 'Cannot verify the live world'
            self._halt_runtime('bindings', reason, cause=error)
            return False
        return True

    def _production_buildings(self):
        if self.map_controller is not None:
            return getattr(self.map_controller, 'buildings', ())
        world = getattr(self, '_restored_world', None)
        return world.buildings.values() if world is not None else ()

    @staticmethod
    def _production_building_id(building):
        if isinstance(building, dict):
            return str(building.get('uuid') or building.get('name') or 'unknown')
        return str(getattr(building, 'uuid', None) or getattr(building, 'name', None) or 'unknown')

    def update_game_state(self, dt):
        """
        Update all game systems with delta time, improved error handling, and automatic recovery.
        
        This method now includes the integrated event-driven strategy functionality that was
        previously separated in the legacy update method. This provides a unified update
        process that handles:
        
        1. Event-driven strategy updates (integrated from legacy method)
           - Event checking via event handler
           - Strategy updates via strategy manager
           - Decision application
        2. Core system updates
           - Map controller updates
           - Character AI and decision making
           - Time management
           - Animation system
        3. Event processing and feature system updates
        4. Automatic system recovery
        
        Args:
            dt (float): Delta time in seconds since last update
        """
        if self._runtime_halted():
            return
        # Check if game is paused
        if getattr(self, "paused", False):
            return  # Skip all updates when paused

        if type(dt) not in (int, float) or not math.isfinite(dt) or dt < 0:
            raise ValueError('Simulation dt must be finite and nonnegative')
        if not self._validate_live_world(actors=True):
            return
        self._sync_execution_bindings()
        self._planning_time += dt
        try:
            self.economic_simulation.advance(self.economic_simulation.elapsed + dt)
        except WorldIntegrityError as error:
            self._halt_runtime('economy', str(error), cause=error)
            return
        update_errors = []

        # Robust event-driven strategy update using EventHandler
        try:
            self._process_events_and_drive_strategy(update_errors)
        except WorldIntegrityError as error:
            self._halt_runtime('events', str(error), cause=error)
        if not self._validate_live_world(actors=True):
            return

        # Update the map controller (handles character movement and pathfinding)
        if self.map_controller:
            try:
                self.map_controller.update(dt)
            except Exception as e:
                self._halt_runtime('map_update', 'Map movement update failed', cause=e)
                return
            if not self._validate_live_world(actors=True):
                return

        # Update character AI and decision making
        for character_id, character in list(self.characters.items()):
            try:
                success = self._update_character(character, dt)
                if not success:
                    update_errors.append(
                        f"Character {character.name if hasattr(character, 'name') else character_id} update failed"
                    )
            except WorldIntegrityError as error:
                self._halt_runtime('actor_update', str(error), cause=error,
                                   actor_id=str(character.uuid))
            except Exception as error:
                self._record_runtime_fault('actor_update', 'actor', 'Character update failed',
                                           cause=error, actor_id=str(character.uuid))
                update_errors.append("Character update failed")
            if not self._validate_live_world(actors=True):
                return

        # Update time manager
        if hasattr(self, "gametime_manager") and self.gametime_manager:
            try:
                # Process any scheduled behaviors
                behaviors = self.gametime_manager.get_scheduled_behaviors()
                for behavior in behaviors:
                    behavior.check_calendar()
                    # A callback can latch a fatal fault without raising.
                    if not self._validate_live_world(actors=True):
                        return
            except Exception as error:
                self._halt_runtime('time', 'Scheduled updates did not reach a safe boundary', cause=error)
                return

        # Update animation system
        if hasattr(self, "animation_system") and self.animation_system:
            try:
                self.animation_system.update(dt)
            except WorldIntegrityError as error:
                self._halt_runtime('animation', 'Animation reported a world integrity fault', cause=error)
                return
            except Exception as error:
                self._record_runtime_fault('animation', 'optional', 'Animation update failed', cause=error)
            if not self._validate_live_world(actors=True):
                return
        
        # Update building production and resource management
        if hasattr(self, "building_manager") and self.building_manager:
            try:
                for building in self._production_buildings():
                    if isinstance(building, dict):
                        building_type = building.get('type', 'building')
                    else:
                        building_type = getattr(building, 'building_type', getattr(building, 'type', 'building'))
                    self.building_manager.process_production(
                        self._production_building_id(building), building_type, self._planning_time)
                    if not self._validate_live_world(actors=True):
                        return
            except Exception as error:
                self._halt_runtime('production', 'Production update did not reach a safe boundary', cause=error)
                return

        try:
            for character in self.characters.values():
                meal = self.economic_simulation.due_meal(character)
                if meal is not None:
                    self._run_selected_action(meal, character, context=ActionAttemptContext('economy:meal'))
                    if not self._validate_live_world(actors=True):
                        return
        except WorldIntegrityError as error:
            self._halt_runtime('economy', str(error), cause=error)
            return

        # Note: Event processing and strategy update is now handled above in _process_events_and_drive_strategy
        # No need for separate event processing calls

        # Update feature systems
        try:
            self._update_feature_systems(dt)
        except Exception as error:
            self._halt_runtime('features', 'A shared feature update failed', cause=error)
            return
        if not self._validate_live_world(actors=True):
            return

        # Log update errors if any occurred
        if update_errors:
            logger.warning(
                f"Game state update completed with {len(update_errors)} errors"
            )

    def _update_feature_systems(self, dt):
        """Update all implemented feature systems."""
        if getattr(getattr(self, '_runtime_economy', None), 'village_terms', None) is not None:
            return  # No ambient weather, social or quest mutations in the episode.
        if hasattr(self, "weather_system"):
            self.implement_weather_system()
            if not self._validate_live_world(actors=True):
                return
        if hasattr(self, "social_networks"):
            self._update_social_relationships(dt)
            if not self._validate_live_world(actors=True):
                return
        if hasattr(self, "quest_system"):
            self._update_quest_timers(dt)

    def _update_social_relationships(self, dt):
        """Update social relationships over time using GraphManager."""
        self.graph_manager.update_social_relationships(dt)

    def _update_quest_timers(self, dt):
        """Update quest-related timers and generate new quests."""
        try:
            if not hasattr(self, "quest_system"):
                return

            current_time = _ticks_ms()
            # Collection has no funded gather action in the live economy.
            playable_types = ("social", "skill") if len(self.characters) > 1 else ("skill",)
            templates = [template for template in self.quest_system.get("quest_templates", [])
                         if template.get("type") in playable_types]

            # Generate new quests for characters with no active quests
            for char_id in self.characters.keys():
                if char_id in self.quest_system["active_quests"]:
                    active_quests = self.quest_system["active_quests"][char_id]

                    # Remove expired quests (older than 5 minutes)
                    active_quests[:] = [
                        q
                        for q in active_quests
                        if current_time - q.get("assigned_time", 0) < 300000
                    ]

                    # Preserve unfinished collection data until expiry and keep the
                    # assignment slot open for a quest that can still be played.
                    has_playable_quest = any(quest.get("type") in playable_types for quest in active_quests)
                    if templates and not has_playable_quest and random.random() < 0.1:
                        template = random.choice(templates)
                        quest = {
                            "id": str(uuid4()),
                            "name": template["name"],
                            "description": template["description"],
                            "type": template["type"],
                            "progress": 0,
                            "target": 100,
                            "assigned_time": current_time,
                            "reward": dict(template.get("reward", DEFAULT_QUEST_REWARD)),
                        }
                        active_quests.append(quest)
                        logger.debug(
                            f"Assigned new quest to {self.characters[char_id].name}: {quest['name']}"
                        )

        except (KeyError, TypeError, ValueError) as error:
            self._record_runtime_fault('quests', 'optional', 'Quest timer rejected invalid quest data',
                                       cause=error)

    def _update_character(self, character, dt) -> bool:
        """Update a single character with comprehensive error handling."""
        try:
            # Check if character has required methods
            if not hasattr(character, "name"):
                logger.warning(f"Character missing name attribute")
                return False

            # Update character's memory and decision making
            memory_success = self._update_character_memory(character)
            goals_success = self._update_character_goals(character)

            # Apply weather effects
            weather = getattr(self, "weather_system", None)
            village = getattr(getattr(self, '_runtime_economy', None), 'village_terms', None) is not None
            if weather and not village:
                current_weather = weather.get('current_weather')
                energy_decrease = WEATHER_ENERGY_EFFECTS.get(current_weather, 0) * dt
                if energy_decrease and hasattr(character, 'energy'):
                    energy = apply_attribute_change(
                        character, self.graph_manager, "energy",
                        lambda current: max(0, current - energy_decrease),
                    )
                    logger.debug("%s weather left %s with %.2f energy",
                                 current_weather.title(), character.name, energy)

            actions_success = self._advance_character_plan(character, dt)

            # Character update is successful if at least one component works
            return memory_success or goals_success or actions_success

        except WorldIntegrityError:
            raise
        except Exception as error:
            self._record_runtime_fault('actor_update', 'actor', 'Character update failed',
                                       cause=error, actor_id=str(character.uuid))
            return False

    def _update_character_memory(self, character) -> bool:
        """Update character memory with error handling."""
        try:
            if hasattr(character, "recall_recent_memories"):
                character.recall_recent_memories()
                return True
        except WorldIntegrityError:
            raise
        except Exception as error:
            self._record_runtime_fault('memory_read', 'optional', 'Character memory read failed',
                                       cause=error, actor_id=str(character.uuid))
        return False

    def _update_character_goals(self, character) -> bool:
        """Update character goals with error handling."""
        try:
            if hasattr(character, "evaluate_goals"):
                goals = character.evaluate_goals()
                return goals is not None
        except WorldIntegrityError:
            raise
        except Exception as error:
            self._record_runtime_fault('goal_refresh', 'actor', 'Character goal refresh failed',
                                       cause=error, actor_id=str(character.uuid))
        return False

    def _clear_plan_execution(self):
        self._plan_records.clear()
        self._execution_bindings = None

    def _sync_execution_bindings(self):
        if getattr(self, '_runtime_graph', None) is not None or self._runtime_halted():
            return  # Live mismatches are evidence, not permission to prune records.
        bindings = (self.graph_manager, self.strategy_manager)
        if self._execution_bindings is not None and any(
                old is not new for old, new in zip(self._execution_bindings, bindings)):
            self._clear_plan_execution()
        self._execution_bindings = bindings
        current = {actor.uuid: actor for actor in self.characters.values()}
        for identity, record in list(self._plan_records.items()):
            try:
                registered = (self.strategy_manager.graph_manager is self.graph_manager and
                              self.strategy_manager.resolve_actor(identity) is record['actor'])
            except (AttributeError, KeyError, TypeError, ValueError):
                registered = False
            if current.get(identity) is not record['actor'] or not registered:
                del self._plan_records[identity]

    def _actor_execution_record(self, identifier):
        if not self._validate_live_world(actors=True):
            raise WorldIntegrityError('The scheduler is not accepting work')
        self._sync_execution_bindings()
        if self.strategy_manager.graph_manager is not self.graph_manager:
            raise ValueError('Strategy and controller refer to different worlds')
        actor = self.strategy_manager.resolve_actor(identifier)
        if getattr(actor, 'graph_manager', None) is not self.graph_manager:
            raise ValueError('Actor refers to an obsolete world')
        if not any(registered is actor for registered in self.characters.values()):
            raise ValueError('Execution actor is not registered with this controller')
        if actor.uuid not in self._plan_records:
            self._plan_records[actor.uuid] = {'actor': actor, 'accumulator': 0.,
                                             'active': None, 'pending': []}
        return self._plan_records[actor.uuid]

    def _new_execution(self, request=None, *, actions=(), source='sequence', event_origin=None):
        self._request_counter += 1
        return {'request': request, 'actions': tuple(actions), 'cursor': 0,
                'phase': 'READY', 'reason': '', 'arrival': self._request_counter,
                'event_origin': event_origin, 'revision': 0 if request else 1,
                'priority': request.priority if request else (1, 0),
                'source': request.source if request else source, 'excluded': set(),
                'recoveries': 0, 'failed_action': None, 'blocked_at': 0.,
                'fingerprint': None}

    def _admit_execution(self, record, execution):
        request = execution['request']
        if request is not None:
            key = self.strategy_manager.request_key(request)
            for old in [record['active'], *record['pending']]:
                if old is not None and old['request'] is not None and self.strategy_manager.request_key(old['request']) == key:
                    # Repeated notifications do not reset failures or grow queues.
                    old['priority'] = max(old['priority'], execution['priority'])
                    return False
        pending = record['pending']
        if len(pending) >= self._max_pending_requests:
            lowest = min(item['priority'] for item in pending)
            if execution['priority'] <= lowest:
                rejected = execution
            else:
                rejected = max((item for item in pending if item['priority'] == lowest),
                               key=lambda item: item['arrival'])
                pending.remove(rejected)
            self.plan_request_receipts.append({'request_id': getattr(rejected['request'], 'request_id', None),
                                              'phase': 'REJECTED_CAPACITY', 'source': rejected['source']})
            if rejected is execution:
                return False
        pending.append(execution)
        return True

    def queue_plan_request(self, request, *, event_origin: EventOrigin | None = None) -> bool:
        if not self._validate_live_world(actors=True):
            return False
        if not isinstance(request, PlanRequest):
            raise TypeError('Expected a goal-bearing PlanRequest')
        record = self._actor_execution_record(request.actor_uuid)
        accepted = self._admit_execution(record, self._new_execution(request, event_origin=event_origin))
        if accepted:
            record.pop('autonomous_failure', None)
        return accepted

    def _stage_action_sequence(self, character, actions, *, executable_only=False):
        if not self._validate_live_world(actors=True):
            return False
        record = self._actor_execution_record(character)
        resolved = []
        for action in actions:
            if executable_only:
                if not callable(getattr(action, 'execute', None)):
                    raise ValueError('Cannot stage a non-executable action')
            elif not isinstance(action, Action):
                action = self.action_resolver.resolve_action(action, record['actor'])
            if action is None:
                raise ValueError('Cannot stage an unresolved action')
            resolved.append(action)
        if not resolved:
            return False
        return self._admit_execution(record, self._new_execution(actions=resolved))

    def get_plan_execution_state(self, character):
        """Return inspection metadata; never expose mutable scheduler containers."""
        if not self._validate_live_world(actors=True):
            identity = str(getattr(character, 'uuid', character))
            record = next((record for key, record in self._plan_records.items()
                           if str(key) == identity), None)
            if record is None:
                raise ValueError('No retained scheduler state for this actor')
        else:
            record = self._actor_execution_record(character)
        active = record['active']
        return {'actor_uuid': record['actor'].uuid, 'accumulator': record['accumulator'],
                'phase': active['phase'] if active else 'IDLE',
                'goal': active['request'].goal if active and active['request'] else None,
                'source': active['source'] if active else None,
                'cursor': active['cursor'] if active else 0,
                'actions': active['actions'] if active else (),
                'next_action': (active['actions'][active['cursor']]
                                if active and active['cursor'] < len(active['actions']) else None),
                'reason': active['reason'] if active else '',
                'pending': tuple(item['source'] for item in record['pending'])}

    def _goal_is_satisfied(self, execution, actor):
        planner = self.strategy_manager.goap_planner
        return planner._goal_satisfied(execution['request'].goal,
            planner._planning_snapshot(self.strategy_manager._get_current_state_for_character(actor)))

    def _install_proposal(self, execution):
        proposal = self.strategy_manager.plan_request(execution['request'],
            excluded_action_keys=execution['excluded'], failed_action=execution['failed_action'])
        execution['failed_action'] = None
        execution['reason'] = proposal.reason
        if proposal.outcome == 'PLAN':
            execution.update(actions=proposal.actions, cursor=0, phase='RUNNING',
                             revision=execution['revision'] + 1)
        elif proposal.outcome == 'SATISFIED':
            execution.update(actions=(), cursor=0, phase='COMPLETE')
        elif proposal.outcome == 'NO_PLAN':
            self._block_execution(execution)
        else:
            execution['phase'] = 'ERROR'
            self._record_runtime_fault('planning', 'actor', proposal.reason or 'Planning failed',
                                       actor_id=str(execution['request'].actor_uuid))

    def _block_execution(self, execution):
        execution['phase'] = 'BLOCKED'
        execution['blocked_at'] = self._planning_time
        execution['fingerprint'] = self.strategy_manager.request_fingerprint(execution['request'])

    def _recover_execution(self, execution, *, failed_action=None, failed_key=None, can_search=True):
        execution['phase'] = 'RECOVERING'
        execution['recoveries'] += 1
        if failed_key is not None:
            execution['excluded'].add(failed_key)
        execution['failed_action'] = failed_action
        if execution['recoveries'] >= self._max_recovery_attempts:
            execution['reason'] = 'Recovery limit reached without verified progress'
            self._block_execution(execution)
        elif can_search:
            self._install_proposal(execution)

    def _social_quest_action(self, character):
        if getattr(getattr(self, '_runtime_economy', None), 'village_terms', None) is not None:
            return None
        quests = getattr(self, "quest_system", {}).get("active_quests", {}).get(character.uuid, [])
        if not any(isinstance(quest, dict) and quest.get("type") == "social" for quest in quests):
            return None
        offer = self.action_resolver.resolve_action("Talk", character)
        if offer is None:
            return None
        return TalkAction(character, offer.target, graph_manager=self.graph_manager)

    def _advance_character_plan(self, character, dt):
        record = self._actor_execution_record(character)
        record['accumulator'] += dt
        interval = self._action_interval
        if record['accumulator'] < interval and not math.isclose(
                record['accumulator'], interval, rel_tol=1e-9, abs_tol=0.):
            return True
        remainder = record['accumulator'] % interval
        record['accumulator'] = 0. if math.isclose(remainder, interval, rel_tol=1e-9, abs_tol=0.) else remainder
        active = record['active']
        pending = record['pending']
        if pending:
            candidate = min(pending, key=lambda item: (tuple(-v for v in item['priority']), item['arrival']))
            if active is None or active['phase'] in ('COMPLETE', 'ERROR') or candidate['priority'] > active['priority']:
                pending.remove(candidate)
                if active is not None and active['phase'] not in ('COMPLETE', 'ERROR'):
                    # Preserve the goal request and failure epoch, not its stale tail.
                    if active['request'] is not None:
                        active.update(actions=(), cursor=0)
                        if active['phase'] not in ('BLOCKED', 'RECOVERING'):
                            active['phase'] = 'READY'
                        pending.append(active)
                    else:
                        self.plan_request_receipts.append({
                            'phase': 'CANCELLED_PREEMPTED', 'source': active['source'],
                            'actor_uuid': str(character.uuid), 'cursor': active['cursor'],
                            'remaining_actions': tuple(action_label(action) for action in active['actions'][active['cursor']:])})
                active = record['active'] = candidate
        if (active is not None and active['phase'] == 'COMPLETE' and
                (active['source'] != 'daily' or getattr(character, 'use_llm_decisions', False))):
            active = record['active'] = None
        if active is None:
            if getattr(getattr(self, '_runtime_economy', None), 'village_terms', None) is not None:
                return True
            if getattr(character, 'use_llm_decisions', False):
                if record.get('autonomous_failure'):
                    return True
                choices = self.strategy_manager.decide_action_with_llm(character)
                if choices:
                    success = self._run_selected_action(
                        choices[0], character, context=ActionAttemptContext('llm'),
                    )
                    if not success and not self._runtime_halted():
                        record['autonomous_failure'] = True
                    return success
                return True
            active = record['active'] = self._new_execution(self.strategy_manager.create_daily_request(character))
        try:
            request = active['request']
            searched = False
            if request is not None:
                if self._goal_is_satisfied(active, character):
                    active['phase'] = 'COMPLETE'
                    if active['source'] == 'daily' and not pending:
                        # A conversation commits two actors and an edge through its
                        # own settlement after the actor-local daily goal is met.
                        talk = self._social_quest_action(character)
                        if talk is not None:
                            return self._run_selected_action(
                                talk, character, context=ActionAttemptContext('quest:social'),
                            )
                    return True
                if active['phase'] == 'ERROR':
                    return True
                if active['phase'] == 'BLOCKED':
                    if (self._planning_time - active['blocked_at'] < self._retry_cooldown or
                            self.strategy_manager.request_fingerprint(request) == active['fingerprint']):
                        return True
                    active.update(excluded=set(), recoveries=0, phase='RECOVERING', failed_action=None)
                if active['phase'] == 'COMPLETE':
                    active.update(actions=(), cursor=0, phase='READY', excluded=set(), recoveries=0)
                recovering = active['phase'] == 'RECOVERING'
                if active['phase'] in ('READY', 'RECOVERING'):
                    self._install_proposal(active)
                    searched = True
                    if recovering or active['phase'] != 'RUNNING':
                        return True
                keys = self.strategy_manager.candidate_keys(request)
                tail = active['actions'][active['cursor']:]
                if (any(self.strategy_manager.action_key(action, character) not in keys for action in tail) or
                        not self.strategy_manager.goap_planner.validate_plan(character, request.goal, tail)):
                    self._recover_execution(active, can_search=not searched)
                    return True
            if active['phase'] in ('COMPLETE', 'ERROR'):
                return True
            if active['cursor'] >= len(active['actions']):
                if request is None:
                    active['phase'] = 'COMPLETE'
                else:
                    self._recover_execution(active, can_search=not searched)
                return True
            action = active['actions'][active['cursor']]
            verify = None
            failed_key = None
            effects = ()
            if request is not None:
                strategy = self.strategy_manager
                planner = strategy.goap_planner
                failed_key = strategy.action_key(action, character)
                state = planner._planning_snapshot(strategy._get_current_state_for_character(character))
                expected = planner._apply_action_effects(action, state, character)
                _, effects = planner._model_action(action, character, character)
                attributes = {effect.attribute for effect in effects}
                food_stock = food_stock_key(action.food_id) if type(action) is EatAction else None
                def verify():
                    current_actor = strategy.resolve_actor(character)
                    actual = planner._planning_snapshot(strategy._get_current_state_for_character(current_actor))
                    values = self.graph_manager.G.nodes[current_actor]
                    def compare(value, key, source):
                        prediction = expected.get(key)
                        if key == 'coordinates_location' and type(value) is tuple and value == prediction:
                            return None
                        if type(value) in (int, float) and math.isclose(
                            value, prediction, rel_tol=1e-9, abs_tol=1e-9,
                        ):
                            return None
                        return VerificationMismatch(f'{source}: expected {prediction!r}, observed {value!r}')

                    for key in sorted(attributes):
                        if key == food_stock:
                            if values.get('inventory') is not current_actor.inventory:
                                return VerificationMismatch('Graph and Character inventory bindings differ')
                            mismatch = compare(owned_food_balances(current_actor.inventory).get(key, 0),
                                               key, 'owned food stock')
                            if mismatch is not None:
                                return mismatch
                            continue
                        mismatch = compare(actual.get(key), key, f'graph snapshot {key}')
                        if mismatch is None:
                            mismatch = compare(getattr(current_actor, key), key, f'object {key}')
                        if mismatch is not None:
                            return mismatch
                        for alias, canonical in _ATTRIBUTE_ALIASES.items():
                            if canonical == key and alias in values:
                                mismatch = compare(values[alias], key, f'graph alias {alias} ({key})')
                                if mismatch is not None:
                                    return mismatch
                    return True
            success = self._run_selected_action(
                action, character, verify_result=verify, modeled_effects=effects,
                feedback=request is not None and request.source.startswith('event:'),
                context=ActionAttemptContext(
                    source=active['source'], event_origin=active['event_origin'],
                    request_id=request.request_id if request is not None else None,
                    goal_name=optional_label(request.goal) if request is not None else None,
                    execution_id=f"{character.uuid}:{active['arrival']}",
                    revision=active['revision'], cursor=active['cursor'],
                    actions=tuple(action_label(step) for step in active['actions']),
                ),
            )
            if not success:
                if self._runtime_halted():
                    active.update(phase='ERROR', reason=self._recovery.fatal['reason'])
                elif request is None:
                    active.update(phase='ERROR', reason='Sequence action failed')
                elif self._last_action_result['verification_error']:
                    active.update(phase='ERROR', reason=self._last_action_result['verification_error'])
                else:
                    failure = getattr(self, '_last_runtime_action_fault', None)
                    if failure is not None:
                        active['recovery_incident'] = failure['incident_id']
                    self._recover_execution(active, failed_action=action, failed_key=failed_key,
                                            can_search=not searched)
                    if failure is not None:
                        self._record_runtime_fault(
                            'planning', 'actor', 'Recovery decision recorded',
                            actor_id=str(character.uuid), attempt_id=failure['attempt_id'],
                            incident_id=failure['incident_id'], retry=active['recoveries'],
                            disposition=active['phase'].lower(),
                        )
                return False
            active['cursor'] += 1
            incident_id = active.pop('recovery_incident', None)
            recovery_pending = active.pop('recovery_pending', False)
            if incident_id is not None:
                self._record_runtime_fault(
                    'planning', 'actor', 'Replacement action made verified progress',
                    actor_id=str(character.uuid), attempt_id=self._last_action_attempt_id,
                    incident_id=incident_id, retry=active['recoveries'], disposition='recovered',
                )
            if incident_id is not None or recovery_pending:
                self.game_statistics['errors_recovered'] += 1
            active['recoveries'] = 0
            if request is not None:
                if self._goal_is_satisfied(active, character):
                    active['phase'] = 'COMPLETE'
            else:
                active['phase'] = 'COMPLETE' if active['cursor'] == len(active['actions']) else 'RUNNING'
            return True
        except WorldIntegrityError:
            raise
        except Exception as error:
            active.update(phase='ERROR', reason=f'{type(error).__name__}: {error}')
            self._record_runtime_fault('planning', 'actor', 'Execution request failed',
                                       cause=error, actor_id=str(character.uuid))
            return False

    def _execute_character_actions(self, character) -> bool:
        """Compatibility staging hook; simulation time alone dispatches actions."""
        if self._runtime_halted() or self.strategy_manager is None:
            return False
        return self.queue_plan_request(self.strategy_manager.create_daily_request(character))

    def _execute_single_action(self, character, action_data) -> bool:
        """Resolve and execute one action through the controller pipeline."""
        if not self._validate_live_world(actors=True):
            return False
        try:
            action = (self.action_resolver.resolve_action(action_data, character)
                      if self.action_resolver else action_data)
        except Exception as error:
            logger.warning("Could not resolve action for %s: %s", character.name, error)
            return False
        return self._run_selected_action(action, character)

    def _invoke_action_execute(self, action, character):
        return invoke_action(action, character, self.graph_manager, legacy_target=character)

    def _run_selected_action(self, action, character=None, *, feedback=False, verify_result=None,
                             context: ActionAttemptContext | None = None, modeled_effects=()) -> bool:
        """Invoke exactly once, verify the result, and settle the selected attempt."""
        if not self._validate_live_world(actors=True):
            return False
        context = context if context is not None else ActionAttemptContext('immediate')
        if character is None:
            character = getattr(action, "initiator", None)
        action_name = action_label(action)
        attempt_id, timestamp = str(uuid4()), _ticks_ms()
        invoked = False
        success = False
        raw_success = None
        failure_kind = None
        diagnostic = None
        verification = 'not_requested' if verify_result is None else 'not_run'
        verification_error = ''
        cause = None
        native = isinstance(action, Action)
        manager = self.graph_manager
        if manager is None and native:
            manager = action.graph_manager
        if native and character is not None:
            try:
                character = resolve_registered_actor(manager, character)
            except Exception as error:
                cause = error
                failure_kind = 'execution_exception'
                diagnostic = f'{type(error).__name__}: {error}'
                character = None  # No authoritative actor for this identifier.

        character_id, character_name = actor_identity(character)
        shifts_before = None
        if isinstance(action, WorkAction) and character is not None:
            try:
                shifts_before = validate_shift_count(manager.get_character_state(character).get('work_shifts_completed', 0))
            except Exception:
                pass  # Optional award observation cannot change the action result.
        observed = {'energy', *(effect.attribute for effect in modeled_effects)}
        if native and getattr(self, '_runtime_graph', None) is not None:
            effects = vars(action).get('effects', ())
            if isinstance(effects, (list, tuple)):
                for effect in effects:
                    if not isinstance(effect, dict):
                        continue
                    name, targets = effect.get('attribute'), effect.get('targets')
                    if isinstance(name, str) and isinstance(targets, (list, tuple)) and 'initiator' in targets:
                        observed.add(_ATTRIBUTE_ALIASES.get(name, name))
        fields = tuple(sorted(observed))
        before = self._observe_action_fields(character, manager, fields)
        if failure_kind is None:
            try:
                if not callable(getattr(action, "execute", None)):
                    failure_kind = 'not_executable'
                    diagnostic = 'Action has no callable execute method'
                else:
                    invoked = True
                    with capture_attempt_failure() as captured:
                        raw_success = bool(self._invoke_action_execute(action, character))
                    success = raw_success
                    if not success:
                        failure_kind = 'returned_false'
                        diagnostic = 'Action returned false'
                        if captured:
                            cause = captured[0]
            except Exception as error:
                cause = error
                failure_kind = 'execution_exception'
                diagnostic = f'{type(error).__name__}: {error}'

        if success and verify_result is not None:
            try:
                verified = verify_result()
                success = bool(verified)
                verification = 'passed' if success else 'mismatch'
                if not success:
                    failure_kind = 'verification_mismatch'
                    diagnostic = (verified.diagnostic if isinstance(verified, VerificationMismatch)
                                  else 'Action returned True without its modeled effects')
            except Exception as error:
                cause = error
                success = False
                verification = 'exception'
                failure_kind = 'verification_exception'
                verification_error = diagnostic = f'{type(error).__name__}: {error}'
        if invoked and native and character is None:
            # An implicit action can bind its actor even when it fails after
            # writing. That permits after-state, not a fabricated pre-state.
            try:
                bound_actor = getattr(action, 'initiator', None)
                if bound_actor is not None:
                    character = resolve_registered_actor(manager, bound_actor)
                    character_id, character_name = actor_identity(character)
            except Exception as error:
                logger.warning('Could not attribute action attempt %s: %s', attempt_id, error)
        after = self._observe_action_fields(character, manager, fields)
        observations = pair_observations(fields, before, after)
        conflict = str(cause) if isinstance(cause, WorldIntegrityError) else None
        self._last_runtime_action_fault = None
        if invoked and getattr(self, '_runtime_graph', None) is not None:
            if getattr(type(character), '_mutate_scalar', None) is not None:
                # Optional telemetry cannot override an independently verified outcome.
                required = {effect.attribute for effect in modeled_effects} if verification != 'passed' else ()
                conflict = conflict or observation_conflict(observations, required=required)
            try:
                self._assert_live_world(actors=True)
            except Exception as error:
                conflict = conflict or 'Live bindings changed during action execution'
                cause = cause or error
        if conflict:
            if success:
                failure_kind, verification, diagnostic = 'verification_mismatch', 'mismatch', conflict
            success = False
            self._halt_runtime('action', conflict, cause=cause, actor_id=str(character_id) if character_id else None,
                               attempt_id=attempt_id,
                               **({'event_id': context.event_origin.occurrence_id,
                                   'event_name': context.event_origin.name} if context.event_origin else {}))
        elif failure_kind is not None:
            self._last_runtime_action_fault = self._record_runtime_fault(
                'action', 'actor', diagnostic, cause=cause,
                actor_id=str(character_id) if character_id else None, attempt_id=attempt_id,
                event_id=context.event_origin.occurrence_id if context.event_origin else None,
                event_name=context.event_origin.name if context.event_origin else None,
            )
        if diagnostic:
            logger.warning('Action %s failed: %s', action_name, diagnostic)
        outcome = ActionOutcome(
            timestamp=timestamp, action_name=action_name,
            character_id=character_id, character_name=character_name,
            success=success, returned_success=raw_success, attempt_id=attempt_id,
            source=context.source, event_origin=context.event_record(), plan=context.plan_record(),
            verification=verification, failure_kind=failure_kind, diagnostic=diagnostic,
            character_energy_before=observations['energy']['object']['before'].get('value'),
            character_energy_after=observations['energy']['object']['after'].get('value'),
            modeled_effects=tuple({'attribute': e.attribute, 'operation': e.operation, 'change': e.change}
                                  for e in modeled_effects),
            observed_fields=observations, observation_status=observation_status(observations, modeled_effects),
            sink_errors={},
        )
        settled_shift = False
        if success and shifts_before is not None:
            try:
                shifts_after = validate_shift_count(manager.get_character_state(character).get('work_shifts_completed', 0))
                settled_shift = shifts_after == shifts_before + 1
            except Exception:
                pass
        self._settle_action_outcome(outcome, character, action, feedback=feedback, settled_shift=settled_shift)
        observe_village = getattr(self, '_village_action_observer', None)
        if observe_village is not None:
            try:
                observe_village(outcome)
            except WorldIntegrityError as error:
                self._halt_runtime('economy', str(error), cause=error, attempt_id=attempt_id)
        self._last_action_attempt_id = attempt_id
        self._last_action_result = {'returned_success': bool(raw_success), 'verified_success': success,
                                    'verification_error': verification_error}
        return success

    def _observe_action_fields(self, character, manager, fields):
        try:
            return observe_actor_fields(character, manager, fields)
        except Exception as error:
            logger.warning('Could not observe action state: %s', error)
            return {}

    def _settle_action_outcome(self, outcome: ActionOutcome, character, action, *, feedback: bool,
                               settled_shift: bool = False) -> None:
        """Credit a settled attempt once. No sink can change its execution result."""
        success = outcome['success']
        self._record_action_result(outcome, 'counter', self._increment_action_counter,
                                   'actions_executed' if success else 'actions_failed')
        if success and character is not None:
            self._record_action_result(outcome, 'memory', self._update_character_state_after_action, character, action)
            error = self._record_action_result(
                outcome, 'quest', self._update_quest_progress, character, action,
            )
            if isinstance(error, WorldIntegrityError):
                self._halt_runtime('quest', str(error), cause=error,
                                   attempt_id=outcome['attempt_id'], actor_id=outcome['character_id'])
            if not self._runtime_halted():
                self._record_action_result(outcome, 'achievements', award_settled_badges,
                                           character, self.graph_manager, settled_shift=settled_shift)
        if feedback:
            self._record_action_result(outcome, 'feedback', self.provide_action_feedback,
                                       outcome['action_name'], success, outcome['character_name'])
        resolver = getattr(self, '_runtime_resolver', None) or self.action_resolver
        if resolver:
            self._record_action_result(outcome, 'history', resolver.track_action_execution,
                                       action, character, success, outcome=outcome)

    def _increment_action_counter(self, counter):
        self.game_statistics[counter] = self.game_statistics.get(counter, 0) + 1

    @staticmethod
    def _record_action_result(result, sink, record, *args, **kwargs):
        failure = None
        try:
            if record(*args, **kwargs) is not False:
                return
            reason = 'Sink reported failure'
        except Exception as error:
            failure = error
            reason = f'{type(error).__name__}: {error}'
        result['sink_errors'][sink] = reason[:512]
        logger.warning("Could not record %s for action attempt %s: %s",
                       sink, result['attempt_id'], result['sink_errors'][sink])
        return failure

    def _update_character_state_after_action(self, character, action):
        """Record one memory for a successfully executed action."""
        try:
            description = f"Performed action: {action_label(action)}"
            create_memory = getattr(character, "create_memory", None)
            if callable(create_memory):
                now = getattr(self.gametime_manager, 'logical_now', None)
                return create_memory(description, now() if callable(now) else None, 0) is not False
            elif hasattr(character, "add_memory"):
                return character.add_memory(description) is not False
        except Exception as error:
            logger.warning("Error adding action memory for %s: %s", character.name, error)
            return False
        return True

    @staticmethod
    def _quest_key(quest):
        if quest.get("id") is not None:
            return ("id", quest["id"])
        return ("legacy", quest.get("type"), quest.get("name"), quest.get("assigned_time"))

    @staticmethod
    def _quest_reward(quest):
        from tiny_economic_simulation import credit_cents

        reward = quest.get("reward", DEFAULT_QUEST_REWARD)
        if not isinstance(reward, dict):
            raise ValueError("Quest reward must be a mapping")
        amount = credit_cents(reward.get("credits", 0))
        satisfaction = reward.get("satisfaction", 0)
        if type(satisfaction) not in (int, float) or not 0 <= satisfaction < math.inf:
            raise ValueError("Invalid quest satisfaction reward")
        return amount, satisfaction

    def _update_quest_progress(self, character, action):
        """Advance qualifying quests from a settled action and pay them once."""
        if not hasattr(self, "quest_system"):
            return
        if getattr(getattr(self, '_runtime_economy', None), 'village_terms', None) is not None:
            return  # The conserved economy episode has no quest reward funding.

        actor = resolve_registered_actor(self.graph_manager, character)
        active = self.quest_system.get("active_quests", {}).get(actor.uuid, [])
        if not active:
            return
        increments = {}
        if isinstance(action, WorkAction):
            increments["skill"] = 5
        elif isinstance(action, TalkAction):
            increments["social"] = 15
        completed = self.quest_system.setdefault("completed_quests", {}).setdefault(actor.uuid, [])
        settled = True
        for quest in tuple(active):
            try:
                key = self._quest_key(quest)
                if any(self._quest_key(row) == key for row in completed):
                    active.remove(quest)
                elif quest.get("progress", 0) >= quest.get("target", 100):
                    # Old checkpoints can contain already-finished active quests.
                    active.remove(quest)
                    completed.append(quest)
                else:
                    increment = increments.get(quest.get("type"))
                    if increment is not None and not self._advance_quest(actor, quest, increment, active, completed):
                        settled = False
            except WorldIntegrityError:
                raise
            except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError) as error:
                logger.warning("Invalid active quest for %s: %s", actor.name, error)
                settled = False
        return settled

    def _advance_quest(self, actor, quest, increment, active, completed):
        amount, satisfaction = self._quest_reward(quest)
        target, progress = quest.get("target", 100), quest.get("progress", 0)
        advanced = min(target, progress + increment)
        if advanced < target:
            quest["progress"] = advanced
            return True

        effects = []
        if amount:
            balance = self.graph_manager.G.nodes[actor]["wealth_money"]
            if type(balance) not in (int, float) or not 0 <= balance < math.inf:
                raise ValueError("Invalid quest account balance")
            awarded = Decimal(str(balance)) + Decimal(amount).scaleb(-2)
            updated = float(awarded)
            # Allow sub-cent float residue while requiring the intended cent delta.
            if (not balance < updated < math.inf
                    or abs(Decimal(str(updated)) - awarded) >= Decimal("0.005")):
                raise ValueError("Quest balance change is not representable")
            effects.append({"targets": ["initiator"], "attribute": "wealth_money",
                            "change_value": f"set:{updated}"})
        if satisfaction:
            effects.append({"targets": ["initiator"], "attribute": "current_satisfaction",
                            "change_value": satisfaction})
        if effects:
            payout = Action("Quest reward", [], effects, graph_manager=self.graph_manager)
            if not payout.execute_atomic_for_actor(actor, self.graph_manager):
                return False
        quest["progress"] = advanced
        quest["reward_paid"] = True
        active.remove(quest)
        completed.append(quest)
        logger.info("Quest %r completed by %s", quest.get("name"), actor.name)
        return True

    def _retain_paid_quests(self, quests):
        """A partial checkpoint leaves live balances in place, including past awards."""
        for actor_id, live_rows in self.quest_system.get("completed_quests", {}).items():
            paid = {self._quest_key(row): row for row in live_rows if row.get("reward_paid") is True}
            if not paid:
                continue
            completed = quests["completed_quests"].setdefault(actor_id, [])
            completed[:] = [row for row in completed if self._quest_key(row) not in paid]
            completed.extend(paid.values())
            active = quests["active_quests"].get(actor_id, [])
            active[:] = [row for row in active if self._quest_key(row) not in paid]

    def process_character_turn(self, character) -> bool:
        """Compatibility entry point: observe/stage; never bypass simulation cadence."""
        if not self._validate_live_world(actors=True):
            return False
        self._actor_execution_record(character)
        return True

    def _update_social_networks_from_event(self, event_name):
        """Update social networks based on social events using GraphManager."""
        try:
            if self.graph_manager:
                # Strengthen relationships for participants in social events through GraphManager
                for char1 in self.characters.values():
                    for char2 in self.characters.values():
                        if (char1 != char2 and 
                            char1 in self.graph_manager.G.nodes and 
                            char2 in self.graph_manager.G.nodes and
                            self.graph_manager.G.has_edge(char1, char2)):
                            
                            # Small boost to relationship strength after community events
                            edge_data = self.graph_manager.G[char1][char2]
                            current_strength = edge_data.get('strength', 50)
                            edge_data['strength'] = min(100, current_strength + 2)
                            
                            # Also boost emotional impact slightly
                            current_emotional = edge_data.get('emotional', 0)
                            if current_emotional >= 0:
                                edge_data['emotional'] = min(1.0, current_emotional + 0.1)
            else:
                logger.warning("GraphManager not available for social network updates")
                        
        except Exception as e:
            logger.warning(f"Error updating social networks from event: {e}")

    def _update_economic_state_from_event(self, event_name):
        """Compatibility notification hook. Event names do not settle transactions."""

    def _apply_strategy_to_character(self, character, strategy):
        """Stage legacy sequences while preserving typed decision dispatch/order."""
        if isinstance(strategy, PlanRequest):
            return self.queue_plan_request(strategy)
        if isinstance(strategy, PlanProposal):
            return self.queue_plan_request(strategy.request)
        if isinstance(strategy, dict) and 'type' in strategy:
            decision = dict(strategy)
            decision.setdefault('character_id', character)
            return self.apply_decision(decision, None)
        actions = strategy if isinstance(strategy, (list, tuple)) else getattr(strategy, 'actions', (strategy,))
        chunk = []
        admitted = False
        for action in actions:
            if isinstance(action, (PlanRequest, PlanProposal)) or (isinstance(action, dict) and 'type' in action):
                if chunk:
                    admitted = self._stage_action_sequence(character, chunk) or admitted
                    chunk = []
                admitted = self._apply_strategy_to_character(character, action) or admitted
            else:
                chunk.append(action)
        if chunk:
            admitted = self._stage_action_sequence(character, chunk) or admitted
        return admitted

    def _render_ui(self):
        """Render user interface elements using the modular panel system."""
        try:
            # Use modular UI system if available
            if hasattr(self, 'ui_panels') and self.ui_panels:
                self._render_modular_ui()
            else:
                # Fallback to legacy rendering
                self._render_legacy_ui()
                
        except Exception as e:
            # Ultimate fallback to minimal UI
            self._render_minimal_ui()
    
    def _render_modular_ui(self):
        """Render UI using the modular panel system."""
        current_y = 10
        
        # Render left panels in order
        left_panel_order = ['character_info', 'game_status', 'time_controls', 'weather', 'village_overview', 'stats', 'achievements', 'selected_character']
        
        for panel_name in left_panel_order:
            panel = self.ui_panels.get(panel_name)
            if panel and panel.visible:
                # Update panel position if needed
                if getattr(panel, 'auto_position', True):
                    x, y = panel.position[0], current_y
                    if panel_name == 'selected_character':
                        x = panel._stacked_x = getattr(panel, '_stacked_x', x)
                        char = getattr(self.map_controller, 'selected_character', None)
                        rows = _personal_badge_rows(char)
                        if rows:
                            tiny = self.ui_fonts.get('tiny') or pygame.font.Font(None, 16)
                            small = self.ui_fonts.get('small') or pygame.font.Font(None, 18)
                            help_panel = self.ui_panels.get('instructions')
                            bottom = (self.screen.get_height() - INSTRUCTIONS_BOTTOM_MARGIN
                                      if help_panel and help_panel.visible else self.screen.get_height())
                            needed = small.get_height() + 2 + len(rows) * (tiny.get_height() + 1)
                            right_x = self.screen.get_width() // 2
                            badge_width = max(tiny.size(row)[0] for row in rows)
                            if y + needed > bottom and right_x + badge_width + 10 <= self.screen.get_width():
                                notices = self.ui_panels.get('event_notifications')
                                count = len(notices.notification_queue) if notices and notices.visible else 0
                                notice_bottom = (notices.position[1] + 12 + (1 + 2 * count) * (small.get_height() + 2)
                                                 if count else 0)
                                x, y = right_x, max(10, notice_bottom + PANEL_SPACING)
                    panel.position = (x, y)
                
                # Render panel and update y position
                height = panel.render(self.screen, self, self.ui_fonts)
                current_y += height + PANEL_SPACING  # Add spacing between panels
        
        # Render right-side panels (notifications, building interactions)
        right_panels = ['event_notifications', 'building_interaction']
        for panel_name in right_panels:
            panel = self.ui_panels.get(panel_name)
            if panel and panel.visible:
                panel.render(self.screen, self, self.ui_fonts)
        
        # Render instructions at bottom
        instructions_panel = self.ui_panels.get('instructions')
        if instructions_panel and instructions_panel.visible:
            # Position instructions at bottom of screen
            instructions_y = self.screen.get_height() - INSTRUCTIONS_BOTTOM_MARGIN  # Reserve space for instructions
            instructions_panel.position = (10, instructions_y)
            instructions_panel.render(self.screen, self, self.ui_fonts)
        
        # Show feature status overlay if enabled
        if getattr(self, "_show_feature_status", False):
            self._render_feature_status_overlay()
    
    def _render_legacy_ui(self):
        """Legacy UI rendering method for fallback."""
        try:
 
            # TODO: Implement modular UI system with panels
            # TODO: Add character relationship visualization
            # TODO: Add village statistics dashboard
            # TODO: Add interactive building information panels
            # TODO: Add mini-map and overview mode - IMPLEMENTED: Toggle mini-map with 'M' key and overview mode with 'O' key
            # TODO: Add save/load game functionality UI
            # TODO: Add settings and configuration panels
            # TODO: Add help and tutorial overlays
            # TODO: Add drag-and-drop interaction hints
            # TODO: Add notification system for important events

            # Create font for UI text
            font = pygame.font.Font(None, 24)
            small_font = pygame.font.Font(None, 18)
            tiny_font = pygame.font.Font(None, 16)

            # Render character count and basic info
            char_count_text = font.render(
                f"Characters: {len(self.characters)}", True, (255, 255, 255)
            )
            self.screen.blit(char_count_text, (10, 10))

            # Render pause status
            if getattr(self, "paused", False):
                pause_text = font.render("PAUSED", True, (255, 255, 0))
                self.screen.blit(pause_text, (self.screen.get_width() - 100, 10))

            # Show basic error message
            error_text = small_font.render("Using legacy UI (panels unavailable)", True, (255, 200, 0))
            self.screen.blit(error_text, (10, 40))
            
        except Exception as e:
            logger.error(f"Error in legacy UI rendering: {e}")
            # Display minimal error state
            try:
                font = pygame.font.Font(None, 24)
                error_text = font.render("UI Error - Basic mode active", True, (255, 0, 0))
                self.screen.blit(error_text, (10, 10))
            except:
                pass  # If even basic rendering fails, just continue
    
    def _render_minimal_ui(self):
        """Ultimate fallback UI rendering when all else fails."""
        try:
            font = pygame.font.Font(None, 24)
            text = font.render("Tiny Village (Safe Mode)", True, (255, 255, 255))
            self.screen.blit(text, (10, 10))
        except Exception as e:
            logger.error(f"Even minimal UI rendering failed: {e}")

    def _execute_fallback_character_action(self, character) -> bool:
        """Stage a real fallback choice; never mutate energy or fabricate success."""
        actions = self.strategy_manager.get_daily_actions(character) if self.strategy_manager else ()
        if not actions:
            logger.warning('No actions available for %s', character.name)
            return False
        return self._stage_action_sequence(character, actions[:1])

    def _get_basic_fallback_actions(self, character):
        """Get basic fallback actions when no other actions are available."""
        try:
            # Return simple action descriptions for fallback processing
            actions = []
            
            # Create basic actions based on character needs
            if hasattr(character, 'energy') and character.energy < 50:
                actions.append({"name": "Rest", "cost": 0, "energy_gain": 10})
            
            if hasattr(character, 'hunger_level') and character.hunger_level > 70:
                actions.append({"name": "Eat", "cost": 0, "hunger_reduction": 30})
            
            # Always add a basic action as final fallback
            actions.append({"name": "Idle", "cost": 0, "energy_cost": 1})
            
            return actions
            
        except Exception as e:
            logger.warning(f"Error creating fallback actions: {e}")
            # Return empty list if we can't even create basic actions
            return []

    def _process_events_and_drive_strategy(self, update_errors):
        """Process one EventHandler batch and stage requests for its successful events."""
        if self._runtime_halted():
            return
        if not self.event_handler:
            # Fallback to basic event processing for legacy compatibility
            self._process_basic_events_fallback(update_errors)
            return

        try:
            # Forward locally queued events before the handler polls for them.
            if self.events:
                remaining_events = []
                for event in list(self.events):
                    try:
                        if hasattr(self.event_handler, "add_event"):
                            self.event_handler.add_event(event)
                        else:
                            remaining_events.append(event)
                    except WorldIntegrityError:
                        raise
                    except Exception as e:
                        if getattr(self, '_runtime_graph', None) is not None:
                            raise WorldIntegrityError('Event forwarding did not reach a safe boundary') from e
                        logger.warning(
                            f"Failed to forward event {getattr(event, 'name', str(event))} to handler: {e}"
                        )
                        update_errors.append("Event forwarding failed")
                        remaining_events.append(event)
                self.events = remaining_events

            village = getattr(getattr(self, '_runtime_economy', None), 'village_terms', None) is not None
            if village:
                event_results, successful = self.event_handler.process_events_with_receipts(
                    current_time=VILLAGE_START + timedelta(minutes=5 * self._planning_time),
                    verify_world=self._assert_event_world,
                )
            elif getattr(self, '_runtime_graph', None) is not None:
                event_results, successful = self.event_handler.process_events_with_receipts(
                    verify_world=self._assert_event_world,
                )
            else:
                event_results, successful = self.event_handler.process_events_with_receipts()
            for event_id, name, error in getattr(self.event_handler, 'last_dispatch_failures', ()):
                self._record_runtime_fault('events', 'event', 'Event occurrence rejected',
                                           cause=error, event_id=event_id, event_name=name)
            failures = event_results["failed_events"]
            if failures:
                logger.warning("Some events failed processing: %s", failures)
                update_errors.append(f"Event processing failures: {len(failures)}")

            events = self._normalize_and_prioritize_events(
                successful, update_errors, prioritize=False,
                occurrences=getattr(self.event_handler, 'last_successful_occurrences', None),
            )
            if successful:
                self._apply_event_consequences(
                    events, event_results, update_errors, successful_only=True,
                )
            if not village:
                self._stage_event_requests(events, update_errors)
                self._generate_dynamic_events(update_errors)
            
        except WorldIntegrityError:
            raise
        except Exception as error:
            if getattr(self, '_runtime_graph', None) is not None:
                self._halt_runtime('events', 'Event processing did not reach a safe boundary',
                                   cause=error)
            else:
                update_errors.append(f"Event-driven strategy system failure: {error}")

    def _assert_event_world(self):
        try:
            self._assert_live_world(actors=True)
        except WorldIntegrityError:
            raise
        except Exception as error:
            raise WorldIntegrityError('Cannot verify the world during event dispatch') from error

    def _stage_event_requests(self, events, update_errors, *, route: str = 'handler_receipt'):
        """Admit explicit actors only, without letting one bad reference stop the rest."""
        if self.strategy_manager is None:
            return
        for event in events:
            read = event.get if isinstance(event, dict) else lambda key, default=None: getattr(event, key, default)
            event_type = read('_normalized_event_type', DEFAULT_EVENT_TYPE)
            name = read('name') or event_type
            origin = EventOrigin(read('_occurrence_id') or str(uuid4()), str(name), event_type, route)

            def reject_actor(subject, error):
                logger.warning("Event %r rejected actor %r: %s", name, getattr(subject, "uuid", subject), error)
                update_errors.append("Event actor resolution failed")

            try:
                requests = self.strategy_manager.create_event_requests(
                    [event], on_invalid_subject=reject_actor,
                )
            except WorldIntegrityError:
                raise
            except Exception as error:
                logger.warning("Could not build strategy for event %r: %s", name, error)
                update_errors.append("Strategy request failed")
                continue

            for request in requests:
                try:
                    self.queue_plan_request(request, event_origin=origin)
                except (AttributeError, KeyError, TypeError, ValueError) as error:
                    reject_actor(request.actor_uuid, error)

    def _normalize_and_prioritize_events(self, events, update_errors, *, prioritize=True, occurrences=None):
        """Normalize events; live success receipts already have their effect order."""
        normalized = []
        for event in events:
            try:
                result = normalize_event(event)
                if isinstance(result, dict):
                    result.pop('_occurrence_id', None)
                else:
                    result._occurrence_id = None
                if occurrences and id(event) in occurrences:
                    if isinstance(result, dict):
                        result['_occurrence_id'] = occurrences[id(event)]
                    else:
                        result._occurrence_id = occurrences[id(event)]
                normalized.append(result)
            except (AttributeError, TypeError, ValueError, OverflowError) as error:
                logger.warning("Failed to normalize event %r: %s", event, error)
                update_errors.append("Event normalization failed")
        if prioritize:
            normalized.sort(key=event_priority_key)
        return normalized

    def _apply_event_consequences(self, events, event_results, update_errors, *, successful_only=False):
        """Apply lightweight event consequences and dispatch bookkeeping by event type."""
        try:
            if not hasattr(self, "game_state") or self.game_state is None:
                self.game_state = {}
            if not hasattr(self, "game_statistics") or self.game_statistics is None:
                self.game_statistics = {}

            processed_events = event_results.get("processed_events", []) if isinstance(event_results, dict) else []
            processed_count = len(processed_events)
            if processed_count:
                self.game_statistics["events_processed"] = self.game_statistics.get("events_processed", 0) + processed_count
            elif isinstance(event_results, dict) and (
                "processed_events" not in event_results or not event_results["processed_events"]
            ):
                return

            processed_event_names = set()
            for processed_event in processed_events:
                if isinstance(processed_event, str):
                    processed_event_names.add(processed_event)
                elif isinstance(processed_event, dict):
                    processed_name = processed_event.get("name")
                    if processed_name:
                        processed_event_names.add(processed_name)
                else:
                    processed_name = getattr(processed_event, "name", None)
                    if processed_name:
                        processed_event_names.add(processed_name)

            for event in events:
                event_name = event.get("name") if isinstance(event, dict) else getattr(event, "name", None)
                if not successful_only and processed_event_names and event_name not in processed_event_names:
                    continue

                if isinstance(event, dict):
                    event_type = str(event.get("_normalized_event_type", DEFAULT_EVENT_TYPE)).strip().lower()
                    impact = event.get("_normalized_impact", 0)
                else:
                    event_type = str(getattr(event, "_normalized_event_type", DEFAULT_EVENT_TYPE)).strip().lower()
                    impact = getattr(event, "_normalized_impact", 0)

                # Track event type distribution for downstream systems/analytics.
                self.game_statistics[f"events_{event_type}"] = self.game_statistics.get(f"events_{event_type}", 0) + 1

                # Lightweight world-state ripple hooks.
                consequence = EVENT_CONSEQUENCE_DISPATCH.get(event_type)
                if consequence:
                    state_key, default_value, use_abs_impact = consequence
                    impact_value = abs(impact) if use_abs_impact else impact
                    self.game_state[state_key] = self.game_state.get(state_key, default_value) + impact_value

        except WorldIntegrityError:
            raise
        except Exception as e:
            if getattr(self, '_runtime_graph', None) is not None:
                raise WorldIntegrityError('Event consequences did not reach a safe boundary') from e
            logger.warning(f"Error applying event consequences: {e}")
            update_errors.append("Event consequence application failed")

    def _apply_strategy_result(self, strategy_result, update_errors):
        """Stage strategies, preserving goal metadata whenever it is supplied."""
        if strategy_result is None:
            return
        try:
            if isinstance(strategy_result, PlanRequest):
                self.queue_plan_request(strategy_result)
            elif isinstance(strategy_result, PlanProposal):
                self.queue_plan_request(strategy_result.request)
            elif isinstance(strategy_result, (list, tuple)):
                if strategy_result and all(isinstance(item, Action) for item in strategy_result):
                    actor = strategy_result[0].initiator
                    self._stage_action_sequence(actor, strategy_result)
                else:
                    for item in strategy_result:
                        self._apply_strategy_result(item, update_errors)
            elif isinstance(strategy_result, dict):
                if 'type' in strategy_result:
                    self.apply_decision(strategy_result, None)
                else:
                    for actor, value in strategy_result.items():
                        if value is not None:
                            self._apply_strategy_to_character(actor, value)
            elif isinstance(strategy_result, Action):
                self._stage_action_sequence(strategy_result.initiator, (strategy_result,))
            else:
                raise TypeError('Unsupported strategy result')
        except Exception as error:
            logger.warning('Strategy request rejected: %s', error)
            update_errors.append(f'Strategy request failed: {error}')

    def _apply_strategic_decisions(self, decisions, update_errors):
        """
        DEPRECATED: Use _apply_strategy_result instead.
        Apply strategic decisions generated by the strategy manager.
        """
        logger.warning("_apply_strategic_decisions is deprecated. Use _apply_strategy_result instead.")
        self._apply_strategy_result(decisions, update_errors)

    def _generate_dynamic_events(self, update_errors):
        """Generate future events after the ordered event batch."""
        generate = getattr(self.event_handler, "generate_dynamic_events", None)
        if not callable(generate):
            return
        try:
            generated = generate(
                self._get_current_world_state(),
                list(self.characters.values()) if self.characters else None,
            )
            if generated:
                logger.info("Generated %d dynamic events", len(generated))
        except Exception as error:
            logger.warning("Error generating dynamic events: %s", error)
            update_errors.append("Dynamic event generation failed")

    def _get_current_world_state(self):
        """Get current world state for dynamic event generation."""
        try:
            if not self.characters:
                return {"average_wealth": 50, "average_relationships": 50, "average_health": 75}
                
            # Calculate averages for world state analysis
            total_chars = len(self.characters)
            avg_wealth = sum(getattr(char, 'wealth_money', 50) for char in self.characters.values()) / total_chars
            avg_health = sum(getattr(char, 'health_status', 75) for char in self.characters.values()) / total_chars
            
            # Calculate average relationships if social networks exist
            avg_relationships = 50
            if hasattr(self, 'social_networks') and self.social_networks.get('relationships'):
                relationship_values = []
                for char_relationships in self.social_networks['relationships'].values():
                    relationship_values.extend(char_relationships.values())
                if relationship_values:
                    avg_relationships = sum(relationship_values) / len(relationship_values)
            
            try:
                time_value = _ticks_ms()
            except (AttributeError, ImportError):
                time_value = 0
            
            return {
                "average_wealth": avg_wealth,
                "average_relationships": avg_relationships,
                "average_health": avg_health,
                "population": total_chars,
                "time": time_value
            }
            
        except Exception as e:
            logger.warning(f"Error calculating world state: {e}")
            return {"average_wealth": 50, "average_relationships": 50, "average_health": 75}

    def _process_basic_events_fallback(self, update_errors):
        """When no handler is available, stage explicit actors from the original queue."""
        if self._runtime_halted() or not self.events:
            return
        pending, self.events = self.events, []
        self._stage_event_requests(
            self._normalize_and_prioritize_events(pending, update_errors), update_errors,
            route='handlerless_fallback',
        )

    def _process_pending_events(self):
        """
        Deprecated: forwards queued events into the unified event pipeline.
        Use _process_events_and_drive_strategy for new code paths.
        """
        if self._runtime_halted():
            return
        update_errors = []
        remaining_events = None
        try:
            # Forward any locally queued events to the primary event handler
            if self.events:
                pending_events = list(self.events)
                remaining_events = []
                if self.event_handler:
                    for event in pending_events:
                        try:
                            self.event_handler.add_event(event)
                        except Exception as e:
                            logger.warning(
                                f"Failed to add event to event handler via add_event "
                                f"(event={getattr(event, 'name', str(event))}): {e}"
                            )
                            remaining_events.append(event)
                else:
                    # Fallback: still let storytelling consume the events directly
                    for event in pending_events:
                        if not self.storytelling_system:
                            remaining_events.append(event)
                            continue
                        try:
                            self.storytelling_system.process_event_for_stories(event)
                        except Exception as e:
                            logger.warning(
                                f"Error processing event with storytelling system: {e}; event={event}"
                            )
                            update_errors.append(
                                f"Error forwarding event to storytelling: {e}"
                            )
                            remaining_events.append(event)

            # Use the unified event/strategy pipeline
            self._process_events_and_drive_strategy(update_errors)
            if self.events and remaining_events is not None:
                self.events = remaining_events

        except Exception as e:
            logger.warning(f"Error in deprecated _process_pending_events: {e}")
            self._process_basic_events_fallback(update_errors)

        if update_errors:
            logger.warning(f"Deprecated _process_pending_events completed with errors: {update_errors}")

    def _process_events_and_update_strategy(self, dt):
        """
        DEPRECATED: This method has been replaced by _process_events_and_drive_strategy.
        Kept for backward compatibility but functionality is now integrated into update_game_state.
        """
        logger.warning("_process_events_and_update_strategy is deprecated. Event processing is now integrated into update_game_state.")
        # No operation - functionality moved to _process_events_and_drive_strategy

    def apply_decision(self, decision, game_state=None):
        """Admit a typed decision or one legacy executable sequence for later ticks."""
        try:
            if isinstance(decision, Mapping) and 'type' in decision:
                decision_type = decision.get('type')
                if decision_type == 'character_action':
                    action = decision.get('action')
                    if action:
                        return self._stage_action_sequence(decision.get('character_id'), (action,))
                elif decision_type == 'event_response':
                    logger.info("Responding to event %s: %s", decision.get('event_id'),
                                decision.get('response'))
                else:
                    logger.warning("Unknown decision type: %s", decision_type)
                return None

            from tiny_goap_system import Plan

            # A Plan executes its own queue, bypassing this scheduler's cadence.
            if isinstance(decision, Plan):
                return False
            references = []
            if isinstance(decision, Mapping):
                if 'actions' not in decision:
                    return False
                actions = decision['actions']
                references.extend(decision.get(key) for key in ('character', 'character_id', 'initiator')
                                  if decision.get(key) is not None)
            elif isinstance(decision, (list, tuple)):
                actions = decision
            elif hasattr(decision, 'actions'):
                actions = decision.actions
                references.extend(getattr(decision, key, None) for key in ('character', 'character_id', 'initiator')
                                  if getattr(decision, key, None) is not None)
            elif callable(getattr(decision, 'execute', None)):
                actions = (decision,)
            else:
                return False

            if not isinstance(actions, (list, tuple)) or not actions:
                return False
            for action in actions:
                if (isinstance(action, Plan) or hasattr(action, 'actions')
                        or not callable(getattr(action, 'execute', None))):
                    return False
                references.extend(getattr(action, key, None) for key in ('character', 'character_id', 'initiator')
                                  if getattr(action, key, None) is not None)

            if not references or not self._validate_live_world(actors=True):
                return False
            actors = [resolve_registered_actor(self.graph_manager, reference) for reference in references]
            actor = actors[0]
            if (any(other is not actor for other in actors)
                    or not any(registered is actor for registered in self.characters.values())):
                return False
            return self._stage_action_sequence(actor, actions, executable_only=True)
        except Exception as error:
            logger.warning("Decision rejected: %s", error)
            return False

    def render(self):
        """Render the game with modular UI system and error handling."""
        if self.headless:
            return
        if not self.screen:
            return

        try:
            # Get background color from config
            bg_color = self.config.get("render", {}).get("background_color", [20, 50, 80])
            self.screen.fill(bg_color)
            if self._runtime_halted():
                self._render_recovery_notice()
                pygame.display.flip()
                return

            if getattr(self, "_overview_mode", False):
                self._render_overview()
            else:
                # Render map controller (characters, buildings, etc.)
                if self.map_controller and self._recovery.render_incident is None:
                    try:
                        self.map_controller.render(self.screen)
                    except WorldIntegrityError as error:
                        self._halt_runtime('presentation', str(error), cause=error)
                        self._render_recovery_notice()
                        pygame.display.flip()
                        return
                    except Exception as error:
                        self._recovery.render_incident = self._record_runtime_fault(
                            'presentation', 'optional', 'Map draw failed', cause=error,
                            disposition='retry_available',
                        )

                # Render modular UI panels
                self._render_ui_panels()

                if getattr(self, "_minimap_mode", False):
                    self._render_minimap()

            # Render feature status overlay if enabled
            if getattr(self, "_show_feature_status", False):
                self._render_feature_status_overlay()
            if self._recovery.render_incident is not None or self._recovery.actor_incident is not None:
                self._render_recovery_notice()

            pygame.display.flip()

        except Exception as e:
            logger.error(f"Error during rendering: {e}")

    def _actor_recovery_notice(self, incident):
        """Read the affected villager's matching plan without changing the journal."""
        actor_id = incident['actor_id']
        actor = next((villager for villager in (self.characters or {}).values()
                      if actor_id is not None and str(villager.uuid) == actor_id), None)
        name = optional_label(actor) or 'Villager'
        disposition = incident['disposition']
        if disposition in ('recovering', 'running', 'blocked'):
            record = self._plan_records.get(actor.uuid) if actor is not None else None
            active = record['active'] if record is not None else None
            incident_id = incident['incident_id']
            # A subsequent planning tick can change the phase without recording
            # a second incident. A different request must not stand in for it.
            if active is not None and active.get('recovery_incident') == incident_id:
                disposition = active['phase'].lower()
            elif record is not None and any(plan.get('recovery_incident') == incident_id
                                            for plan in record['pending']):
                disposition = 'queued'
            else:
                disposition = 'inactive'
        outcome = {
            'ready': 'Recovery needs a fresh plan.',
            'running': 'Replacement planned. It has not run yet.',
            'recovering': 'Waiting for the next chance to find a replacement.',
            'blocked': 'Blocked until the relevant state changes.',
            'queued': 'Recovery is queued and not running.',
            'inactive': 'This recovery plan is no longer active.',
            'recovered': 'Replacement action made verified progress.',
            'complete': 'Current state already satisfies the request.',
            'error': 'Replacement planning failed. See recovery history.',
        }.get(disposition, 'Actor request failed. The attempt will not be replayed.')
        return f'Recovery for {name} — {incident["incident_id"]}', outcome

    def _render_recovery_notice(self):
        """Use a small non-modal shell that does not inspect the faulted world."""
        journal = self._recovery
        incident = journal.fatal or journal.render_incident or journal.actor_incident
        if incident is None:
            return
        if journal.fatal is not None:
            lines = (f"Simulation halted — {incident['incident_id']}", incident['reason'],
                     'D Export diagnostics   Esc Quit', self._recovery_export_notice)
        elif journal.render_incident is not None:
            exhausted = incident['disposition'] == 'exhausted'
            lines = (f"Map display unavailable — {incident['incident_id']}",
                     'Redraw retry limit reached' if exhausted else 'F5 Retry drawing the map')
        else:
            lines = self._actor_recovery_notice(incident)
        font = pygame.font.Font(None, 24)
        height = 24 * len(lines) + 12
        y = max(0, self.screen.get_height() - height)
        pygame.draw.rect(self.screen, (42, 25, 24), (0, y, self.screen.get_width(), height))
        for index, line in enumerate(lines):
            text = font.render(line[:140], True, (255, 238, 212))
            self.screen.blit(text, (10, y + 6 + index * 24))

    def _render_ui_panels(self):
        """Render all visible UI panels using the modular system."""
        try:
            current_y = 10
            
            for panel_name, panel in self.ui_panels.items():
                if panel.visible:
                    try:
                        # Update panel position for stacking
                        if panel_name == 'instructions':
                            # Position instructions at bottom
                            panel.position = (10, self.screen.get_height() - 150)
                        elif panel.position[1] is None:
                            panel.position = (panel.position[0], current_y)
                        
                        # Render panel and get height
                        panel_height = panel.render(self.screen, self, self.ui_fonts)
                        
                        # Update current_y for next panel (only for left-side panels)
                        if panel.position[0] <= 20:  # Left-side panels
                            current_y += panel_height + 10
                            
                    except Exception as e:
                        logger.warning(f"Error rendering UI panel {panel_name}: {e}")
                        
        except Exception as e:
            logger.error(f"Error rendering UI panels: {e}")

    def _render_feature_status_overlay(self):
        """Render feature status overlay."""
        try:
            font = self.ui_fonts.get('small', pygame.font.Font(None, 18))
            feature_status = self.get_feature_implementation_status()
            
            overlay_x = self.screen.get_width() - 300
            overlay_y = 50
            
            # Background for overlay
            overlay_rect = pygame.Rect(overlay_x - 10, overlay_y - 10, 290, len(feature_status) * 20 + 20)
            overlay_surface = pygame.Surface((overlay_rect.width, overlay_rect.height))
            overlay_surface.set_alpha(180)
            overlay_surface.fill((0, 0, 0))
            self.screen.blit(overlay_surface, overlay_rect)
            
            # Feature status text
            for i, (feature, status) in enumerate(feature_status.items()):
                color = {
                    "NOT_STARTED": (255, 100, 100),
                    "STUB_IMPLEMENTED": (255, 255, 100),  
                    "BASIC_IMPLEMENTED": (100, 255, 100),
                    "FULLY_IMPLEMENTED": (100, 255, 200)
                }.get(status, (255, 255, 255))
                
                text = font.render(f"{feature}: {status}", True, color)
                self.screen.blit(text, (overlay_x, overlay_y + i * 20))
                
        except Exception as e:
            logger.error(f"Error rendering feature status overlay: {e}")

    def _render_minimap(self):
        """Render a lightweight minimap overlay from the current map image and metadata."""
        if not self.screen or not self.map_controller:
            return

        try:
            margin = 10
            inner_padding = 3
            minimap_rect = pygame.Rect(
                self.screen.get_width() - MINIMAP_SIZE - margin,
                margin,
                MINIMAP_SIZE,
                MINIMAP_SIZE,
            )
            pygame.draw.rect(self.screen, (15, 15, 20), minimap_rect)
            pygame.draw.rect(self.screen, (220, 220, 220), minimap_rect, 2)

            inner_size = MINIMAP_SIZE - inner_padding * 2
            map_image = getattr(self.map_controller, "map_image", None)
            if map_image:
                scaled_map = self._get_cached_scaled_surface(
                    map_image,
                    (inner_size, inner_size),
                    "_minimap_scaled_surface",
                    "_minimap_cache_key",
                )
                self.screen.blit(
                    scaled_map,
                    (minimap_rect.x + inner_padding, minimap_rect.y + inner_padding),
                )

            map_width = max(1, self.map_controller.map_data.get("width", inner_size))
            map_height = max(1, self.map_controller.map_data.get("height", inner_size))
            scale_x = inner_size / map_width
            scale_y = inner_size / map_height

            for building in self.map_controller.map_data.get("buildings", []):
                try:
                    rect = self._get_minimap_building_rect(building)
                    if not rect:
                        continue

                    scaled_rect = pygame.Rect(
                        int(minimap_rect.x + inner_padding + rect.x * scale_x),
                        int(minimap_rect.y + inner_padding + rect.y * scale_y),
                        max(2, int(rect.width * scale_x)),
                        max(2, int(rect.height * scale_y)),
                    )
                    pygame.draw.rect(self.screen, (255, 180, 90), scaled_rect)
                except Exception as building_error:
                    logger.warning(
                        f"Skipping invalid minimap building entry: {building_error}"
                    )

        except Exception as e:
            logger.error(f"Error rendering minimap: {e}")

    def _render_overview(self):
        """Render an overview scene using the map image plus a compact village summary."""
        if not self.screen:
            return

        try:
            self.screen.fill((18, 24, 34))

            margin = 40
            available_width = max(50, self.screen.get_width() - margin * 2)
            available_height = max(50, self.screen.get_height() - margin * 2)

            if self.map_controller and getattr(self.map_controller, "map_image", None):
                scaled_map = self._get_cached_scaled_surface(
                    self.map_controller.map_image,
                    (available_width, available_height),
                    "_overview_scaled_surface",
                    "_overview_cache_key",
                )
                self.screen.blit(scaled_map, (margin, margin))

            title_font = self.ui_fonts.get("normal", pygame.font.Font(None, 24))
            subtitle_font = self.ui_fonts.get("small", pygame.font.Font(None, 18))

            title = title_font.render("Village Overview", True, (255, 255, 255))
            summary = subtitle_font.render(
                f"Buildings: {len(getattr(self.map_controller, 'map_data', {}).get('buildings', []))}  Characters: {len(getattr(self, 'characters', {}))}",
                True,
                (220, 220, 220),
            )
            self.screen.blit(title, (margin, 10))
            self.screen.blit(summary, (margin, 10 + title.get_height()))

            overview_panel = getattr(self, "ui_panels", {}).get("village_overview")
            if overview_panel:
                original_position = overview_panel.position
                original_visibility = overview_panel.visible
                try:
                    overview_panel.position = (margin, self.screen.get_height() - 130)
                    overview_panel.visible = True
                    overview_panel.render(self.screen, self, self.ui_fonts)
                finally:
                    overview_panel.position = original_position
                    overview_panel.visible = original_visibility

            if self.map_controller:
                self._render_minimap()

        except Exception as e:
            logger.error(f"Error rendering overview: {e}")

    def _get_cached_scaled_surface(
        self,
        source_surface,
        target_size,
        cache_surface_attr,
        cache_key_attr,
    ):
        """Return a cached scaled surface for the given source image and target size."""
        normalized_size = (int(target_size[0]), int(target_size[1]))
        cache_key = (source_surface, source_surface.get_size(), normalized_size)

        if getattr(self, cache_key_attr, None) != cache_key:
            setattr(
                self,
                cache_surface_attr,
                pygame.transform.smoothscale(source_surface, normalized_size),
            )
            setattr(self, cache_key_attr, cache_key)

        return getattr(self, cache_surface_attr)

    def _get_minimap_building_rect(self, building):
        """Resolve a rect-like building shape for minimap rendering."""
        map_controller = getattr(self, "map_controller", None)
        if map_controller and hasattr(map_controller, "get_building_rect"):
            rect = map_controller.get_building_rect(building)
            if rect is not None:
                return rect

        if hasattr(building, "get"):
            return building.get("rect")

        rect = getattr(building, "rect", None)
        if rect is not None:
            return rect

        location = getattr(building, "location", None)
        if location is None and hasattr(building, "get_location"):
            location = building.get_location()

        if isinstance(location, pygame.Rect):
            return location

        if location is not None:
            x = getattr(location, "x", getattr(location, "left", None))
            y = getattr(location, "y", getattr(location, "top", None))
            width = getattr(location, "width", None)
            height = getattr(location, "height", None)
            if None not in (x, y, width, height):
                return pygame.Rect(x, y, width, height)

        return None

    def run(self):
        """Main run method to start the game loop."""
        try:
            logger.info("Starting Tiny Village...")
            logger.info(f"Initialized with {len(self.characters)} characters")
            
            if self.initialization_errors:
                logger.warning(f"Started with {len(self.initialization_errors)} initialization errors")
            
            self.game_loop()
            
        except Exception as e:
            logger.error(f"Critical error in main run loop: {e}")
            logger.error(traceback.format_exc())
        finally:
            logger.info("Tiny Village shutting down...")

    @staticmethod
    def _checkpoint_quest_keys(quests, key_for):
        return {**quests, **{field: {key_for(key): value for key, value in quests[field].items()}
                             for field in ('active_quests', 'completed_quests') if field in quests}}

    @staticmethod
    def _validate_partial_checkpoint_sections(game_state):
        """Check fields consumed by the controller before applying any legacy data."""
        def require(path, valid, expected):
            if not valid:
                raise SnapshotFormatError(f'Invalid partial checkpoint {path}: expected {expected}')

        def require_reward(path, quest):
            try:
                GameplayController._quest_reward(quest)
            except (TypeError, ValueError, ArithmeticError) as error:
                raise SnapshotFormatError(f'Invalid partial checkpoint {path}.reward: {error}') from error

        sections = ('characters', 'achievements', 'statistics', 'weather', 'quest_system')
        if not any(name in game_state for name in sections):
            raise SnapshotFormatError('Unversioned file has no supported partial checkpoint sections')
        for name in sections:
            if name in game_state:
                require(name, isinstance(game_state[name], dict), 'an object')

        if 'weather' in game_state:
            weather = game_state['weather']
            require('weather.current_weather', isinstance(weather.get('current_weather'), str), 'a string')
            require('weather.temperature', type(weather.get('temperature')) in (int, float), 'a number')
            require('weather.last_change', type(weather.get('last_change')) in (int, float), 'a number')

        counters = ('actions_executed', 'actions_failed', 'characters_created', 'errors_recovered')
        for name, value in game_state.get('statistics', {}).items():
            if name in counters or name.startswith('events_'):
                require(f'statistics.{name}', type(value) is int and value >= 0, 'a non-negative integer')

        achievements = game_state.get('achievements', {})
        for name in ('village_milestones', 'social_achievements', 'economic_achievements'):
            if name in achievements:
                require(f'achievements.{name}', isinstance(achievements[name], dict), 'an object')

        if 'quest_system' not in game_state:
            return
        quests = game_state['quest_system']
        for name in ('active_quests', 'completed_quests'):
            records = quests.get(name)
            require(f'quest_system.{name}', isinstance(records, dict), 'an object')
            for actor_id, entries in records.items():
                path = f'quest_system.{name}.{actor_id}'
                require(path, isinstance(entries, list), 'an array')
                for index, entry in enumerate(entries):
                    entry_path = f'{path}[{index}]'
                    require(entry_path, isinstance(entry, dict), 'an object')
                    if name == 'active_quests':
                        require(f'{entry_path}.name', isinstance(entry.get('name'), str), 'a string')
                        for field in ('assigned_time', 'progress', 'target'):
                            if field in entry:
                                require(f'{entry_path}.{field}', type(entry[field]) in (int, float), 'a number')
                    if 'id' in entry:
                        require(f'{entry_path}.id', isinstance(entry['id'], str), 'a string')
                    if 'reward' in entry and name == 'active_quests':
                        require_reward(entry_path, entry)
        templates = quests.get('quest_templates')
        require('quest_system.quest_templates', isinstance(templates, list) and templates, 'a non-empty array')
        for index, template in enumerate(templates):
            path = f'quest_system.quest_templates[{index}]'
            require(path, isinstance(template, dict), 'an object')
            for name in ('name', 'description', 'type'):
                require(f'{path}.{name}', isinstance(template.get(name), str), 'a string')
            if 'reward' in template:
                require_reward(path, template)

    def save_game_state(self, filepath: str) -> bool:
        """Atomically save the current unversioned, partial same-session checkpoint."""
        if not self._validate_live_world(actors=True):
            return False
        try:
            from tiny_jobs import JobManager

            social = self.get_social_networks()
            social = {**social, 'relationships': {
                str(actor_id): {str(other_id): score for other_id, score in neighbors.items()}
                for actor_id, neighbors in social.get('relationships', {}).items()
            }}
            # Collect saveable game state
            game_state = {
                "timestamp": _ticks_ms(),
                "characters": {},
                "achievements": self.global_achievements,
                "statistics": self.game_statistics,
                "weather": getattr(self, "weather_system", {}),
                "quest_system": self._checkpoint_quest_keys(getattr(self, "quest_system", {}), str),
                # Social networks are now managed by GraphManager
                "social_networks": social
            }
            jobs = JobManager()
            for character in self.characters.values():
                career = jobs.career_checkpoint(character)
                state = self.graph_manager.get_character_state(character)
                shifts = validate_shift_count(state.get('work_shifts_completed', 0))
                position = getattr(character, 'position', (0, 0))
                x, y = (position.x, position.y) if hasattr(position, 'x') else position
                game_state['characters'][str(character.uuid)] = {
                    'name': character.name, 'energy': character.energy,
                    'health_status': character.health_status, 'position': {'x': x, 'y': y},
                    'job': career['role'], 'career': career,
                    'achievement_ids': saved_badge_ids(character),
                    'work_shifts_completed': shifts,
                }

            write_json_atomically(filepath, game_state)
            logger.info(f"Partial same-session checkpoint saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving game state: {e}")
            return False

    def load_game_state(self, filepath: str) -> bool:
        """Apply supported fields from a partial checkpoint to the current session."""
        if not self._validate_live_world(actors=True):
            return False
        try:
            game_state = decode_save_document(Path(filepath).read_bytes())
            if has_snapshot_marker(game_state):
                validate_snapshot(game_state)
                if game_state['scenario']['id'] == 'village-economy-v1':
                    raise SnapshotFormatError('Open a village-economy-v1 portable save with VillageEconomyEpisode.load_snapshot')
                raise SnapshotFormatError('The checkpoint loader does not open portable snapshots')

            self._validate_partial_checkpoint_sections(game_state)
            quests = None
            if 'quest_system' in game_state:
                actor_keys = {str(actor.uuid): actor.uuid for actor in self.characters.values()}
                quests = self._checkpoint_quest_keys(game_state['quest_system'],
                                                     lambda key: actor_keys.get(key, key))
                self._retain_paid_quests(quests)

            # Career restores only onto the same registered actors. Legacy
            # checkpoints without career records retain their prior behavior.
            from tiny_jobs import JobManager
            saved_characters = game_state.get('characters', {})
            records = []
            for character in self.characters.values():
                actor_id = str(character.uuid)
                if actor_id not in saved_characters:
                    continue
                saved = saved_characters[actor_id]
                if not isinstance(saved, dict):
                    raise SnapshotFormatError(f'Invalid partial checkpoint characters.{actor_id}: expected an object')
                try:
                    badge_ids = (validate_badge_ids(saved['achievement_ids'])
                                 if 'achievement_ids' in saved else None)
                    count = (validate_shift_count(saved['work_shifts_completed'])
                             if 'work_shifts_completed' in saved else None)
                except ValueError as error:
                    raise SnapshotFormatError(f'Invalid partial checkpoint characters.{actor_id}: {error}') from error
                records.append((character, saved, badge_ids, count))
            jobs = JobManager()
            prepared = []
            badge_updates = []
            for actor, saved, badge_ids, count in records:
                if badge_ids is not None:
                    badge_updates.append((actor, set(getattr(actor, 'achievements', ())) | badge_ids))
                action = (jobs.prepare_career_restore(actor, saved['career']) if 'career' in saved
                          else Action('Restore Work Progress', [], [], initiator=actor, graph_manager=self.graph_manager))
                if count is not None:
                    state = self.graph_manager.get_character_state(actor)
                    current = validate_shift_count(state.get('work_shifts_completed',
                                                              getattr(actor, 'work_shifts_completed', 0)))
                    # An additive integer effect keeps the existing atomic actor batch
                    # and never rolls back progress made after the checkpoint.
                    object_count = getattr(actor, 'work_shifts_completed', None)
                    if (count > current or 'work_shifts_completed' not in state
                            or type(object_count) is not int or object_count != current):
                        action.effects.append({'targets': ['initiator'], 'attribute': 'work_shifts_completed',
                                               'change_value': max(current, count) - current})
                if action.effects:
                    prepared.append((actor, action))
            if prepared:
                if not Action.execute_atomic_actor_batch(prepared, self.graph_manager):
                    raise ValueError('Career checkpoint did not restore')
            for actor, badge_ids in badge_updates:
                actor.achievements = badge_ids
            
            # Restore achievements
            if "achievements" in game_state:
                self.global_achievements.update(game_state["achievements"])
            
            # Restore statistics  
            if "statistics" in game_state:
                self.game_statistics.update(game_state["statistics"])
                
            # Restore weather
            if "weather" in game_state:
                self.weather_system = game_state["weather"]
                
            # Restore quest system
            if quests is not None:
                self.quest_system = quests
                
            # Restore social networks
            if "social_networks" in game_state:
                # Note: Social networks are now managed by GraphManager
                # The saved data will be used to restore relationships in GraphManager if needed
                logger.info("Social network data found in save file - managed by GraphManager")
            
            # Recreating a roster or restoring the rest of an actor is outside this checkpoint path.
            self._clear_plan_execution()
            logger.info(f"Partial same-session checkpoint loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading game state: {e}")
            return False

    def implement_achievement_system(self):
        """Implement basic achievement tracking system."""
        try:
            # Achievement checking logic
            current_time = _ticks_ms()
            
            # First character created achievement
            if len(self.characters) > 0:
                self.global_achievements["village_milestones"]["first_character_created"] = True
            
            # Five characters active achievement
            if len(self.characters) >= 5:
                self.global_achievements["village_milestones"]["five_characters_active"] = True
            
            # First week survived (based on game ticks - roughly 7 real minutes)
            if current_time > 420000:  # 7 minutes in milliseconds
                self.global_achievements["village_milestones"]["first_week_survived"] = True
                
        except Exception as e:
            logger.error(f"Error in achievement system: {e}")

    def implement_weather_system(self):
        """Implement basic weather simulation."""
        try:
            if not hasattr(self, "weather_system"):
                self.weather_system = {
                    "current_weather": "clear",
                    "temperature": 20,
                    "last_change": _ticks_ms()
                }
            
            current_time = _ticks_ms()
            
            # Change weather every 2 minutes (120,000 ms)
            if current_time - self.weather_system["last_change"] > 120000:
                weather_options = ["clear", "cloudy", "rainy"]
                self.weather_system["current_weather"] = random.choice(weather_options)
                self.weather_system["temperature"] = random.randint(10, 30)
                self.weather_system["last_change"] = current_time
                
        except Exception as e:
            logger.error(f"Error in weather system: {e}")

    def get_social_networks(self):
        """
        Get social network data by delegating to GraphManager (single source of truth).
        
        Returns:
            dict: Social network data from GraphManager
        """
        if self.graph_manager:
            return self.graph_manager.get_social_networks()
        else:
            # Fallback if GraphManager not available
            return {"relationships": {}, "last_update": _ticks_ms()}
    
    # Note: social_networks property now delegates to GraphManager
    @property 
    def social_networks(self):
        """
        Read-only property that delegates to GraphManager for social network data.
        This property is now a read-only view; direct modification is not supported.
        Any changes to social network data must be performed via GraphManager.
        This may differ from previous implementations where direct access or mutation was allowed.
        """
        return self.get_social_networks()

    def implement_quest_system(self):
        """Implement basic quest and goal system."""
        try:
            if not hasattr(self, "quest_system"):
                self.quest_system = {
                    "active_quests": {},
                    "completed_quests": {},
                    "quest_templates": [
                        {
                            "name": "Social Interaction",
                            "description": "Talk to other villagers", 
                            "type": "social"
                        },
                        {
                            "name": "Skill Development",
                            "description": "Improve your abilities",
                            "type": "skill"
                        }
                    ]
                }
            
            # Initialize quest tracking for all characters
            for char_id in self.characters.keys():
                if char_id not in self.quest_system["active_quests"]:
                    self.quest_system["active_quests"][char_id] = []
                if char_id not in self.quest_system["completed_quests"]:
                    self.quest_system["completed_quests"][char_id] = []
                    
        except Exception as e:
            logger.error(f"Error in quest system: {e}")

    def initialize_world_events(self):
        """Initialize world events for emergent storytelling."""
        try:
            # Initialize basic event system
            if not hasattr(self, "world_events"):
                self.world_events = {
                    "event_queue": [],
                    "last_event_time": _ticks_ms(),
                    "event_templates": [
                        {"type": "weather_change", "description": "Weather patterns shift"},
                        {"type": "visitor_arrival", "description": "A stranger visits the village"},
                        {"type": "resource_discovery", "description": "New resources are discovered"},
                        {"type": "festival", "description": "The village celebrates a festival"}
                    ]
                }
                
        except Exception as e:
            logger.error(f"Error initializing world events: {e}")

    def add_event_notification(self, message: str, priority: str = "normal"):
        """Add an event notification to the UI."""
        try:
            if self.headless:
                logger.info("Event notification: %s (priority: %s)", message, priority)
                return
            if hasattr(self, 'ui_panels') and 'event_notifications' in self.ui_panels:
                if self.ui_panels['event_notifications'].add_notification(message, priority) is False:
                    return False
                logger.info(f"Added event notification: {message} (priority: {priority})")
        except Exception as e:
            logger.error(f"Error adding event notification: {e}")
            return False
    
    def show_building_interaction(self, building, mouse_pos):
        """Show building interaction prompts."""
        try:
            if hasattr(self, 'ui_panels') and 'building_interaction' in self.ui_panels:
                self.ui_panels['building_interaction'].show_building_interaction(building, mouse_pos)
        except Exception as e:
            logger.error(f"Error showing building interaction: {e}")
    
    def handle_ui_click(self, position):
        """Handle clicks on UI elements."""
        if self._runtime_halted():
            return False
        try:
            # Check time control panel
            if hasattr(self, 'ui_panels') and 'time_controls' in self.ui_panels:
                time_panel = self.ui_panels['time_controls']
                if time_panel.visible and time_panel.handle_click(position, self):
                    return True
            
            # Check other clickable UI elements here
            return False
        except Exception as e:
            logger.error(f"Error handling UI click: {e}")
            return False
    
    def cycle_help_mode(self):
        """Cycle through help modes in the instructions panel."""
        try:
            if hasattr(self, 'ui_panels') and 'instructions' in self.ui_panels:
                self.ui_panels['instructions'].cycle_help_mode()
        except Exception as e:
            logger.error(f"Error cycling help mode: {e}")
    
    def provide_action_feedback(self, action_name: str, success: bool, character_name: str = None):
        """Provide visual feedback for actions taken."""
        try:
            if success:
                if character_name:
                    message = f"{character_name} completed: {action_name}"
                else:
                    message = f"Action completed: {action_name}"
                return self.add_event_notification(message, "normal")
            else:
                if character_name:
                    message = f"{character_name} failed: {action_name}"
                else:
                    message = f"Action failed: {action_name}"
                return self.add_event_notification(message, "medium")
        except Exception as e:
            logger.error(f"Error providing action feedback: {e}")
            return False
    
    def notify_major_event(self, event_name: str, description: str = None):
        """Notify about major village events."""
        try:
            if description:
                message = f"{event_name}: {description}"
            else:
                message = event_name
            self.add_event_notification(message, "high")
            logger.info(f"Major event notification: {message}")
        except Exception as e:
            logger.error(f"Error notifying major event: {e}")

    def initialize_modular_ui_system(self) -> bool:
        """
        Compatibility wrapper around the controller's UI initialization.
        """
        try:
            self._init_ui_system()
            return bool(getattr(self, "ui_panels", {})) and bool(getattr(self, "ui_fonts", {}))
        except Exception as e:
            logger.error(f"Error initializing modular UI system: {e}")
            return False

    def get_feature_implementation_status(self) -> Dict[str, str]:
        """
        Report the implementation status of all planned features.
        
        Returns a dictionary with feature names and their implementation status:
        - NOT_STARTED: Feature not yet implemented
        - STUB_IMPLEMENTED: Basic structure in place, core functionality missing
        - BASIC_IMPLEMENTED: Core functionality working, needs enhancement
        - FULLY_IMPLEMENTED: Feature complete and polished
        """
        return {
            "save_load_system": "BASIC_IMPLEMENTED",
            "achievement_system": "BASIC_IMPLEMENTED",
            "weather_system": "STUB_IMPLEMENTED",
            "social_network_system": "FULLY_IMPLEMENTED",  # Now properly managed by GraphManager 
            "quest_system": "STUB_IMPLEMENTED",
            "skill_progression": "BASIC_IMPLEMENTED",
            "reputation_system": "BASIC_IMPLEMENTED",
            "economic_simulation": "BASIC_IMPLEMENTED",
            "event_driven_storytelling": "BASIC_IMPLEMENTED",
            "character_status_display": "FULLY_IMPLEMENTED",  # NEW: Enhanced character needs tracking
            "village_overview": "FULLY_IMPLEMENTED",  # NEW: Village-wide information panel
            "interaction_prompts": "BASIC_IMPLEMENTED",  # NEW: Building interaction prompts
            "feedback_system": "FULLY_IMPLEMENTED",  # NEW: Visual/textual feedback for actions
            "time_controls": "FULLY_IMPLEMENTED",  # NEW: UI buttons for time control
            "event_notifications": "FULLY_IMPLEMENTED",  # NEW: Event notification system
            "enhanced_help_system": "FULLY_IMPLEMENTED",  # NEW: Improved help with tutorial modes
            "mouse_interactions": "BASIC_IMPLEMENTED",  # NEW: Enhanced mouse handling with right-click
            "mod_system": "NOT_STARTED",
            "multiplayer_support": "NOT_STARTED",
            "advanced_ai_behaviors": "IMPLEMENTED",
            "procedural_content_generation": "NOT_STARTED",
            "advanced_graphics_effects": "NOT_STARTED",
            "sound_and_music_system": "NOT_STARTED",
            "accessibility_features": "NOT_STARTED",
            "performance_optimization": "NOT_STARTED",
            "automated_testing": "NOT_STARTED",
            "configuration_ui": "NOT_STARTED",
            "modular_ui_system": "BASIC_IMPLEMENTED",
        }

    def get_current_stories(self) -> Dict[str, Any]:
        """Get current story state and narratives from the storytelling system."""
        if not self.storytelling_system:
            return {
                "error": "Storytelling system not available",
                "feature_status": "NOT_AVAILABLE"
            }
        
        try:
            return self.storytelling_system.get_current_stories()
        except Exception as e:
            logger.error(f"Error getting current stories: {e}")
            return {
                "error": str(e),
                "feature_status": "ERROR"
            }

    def get_story_summary(self, days_back: int = 7) -> str:
        """Get a summary of recent story developments."""
        if not self.storytelling_system:
            return "Storytelling system not available."
        
        try:
            return self.storytelling_system.generate_story_summary(days_back)
        except Exception as e:
            logger.error(f"Error generating story summary: {e}")
            return f"Error generating story summary: {e}"

    def get_character_stories(self, character_name: str) -> Dict[str, Any]:
        """Get a character's involvement in current stories."""
        if not self.storytelling_system:
            return {
                "error": "Storytelling system not available",
                "character": character_name
            }
        
        try:
            return self.storytelling_system.get_character_story_involvement(character_name)
        except Exception as e:
            logger.error(f"Error getting character stories for {character_name}: {e}")
            return {
                "error": str(e),
                "character": character_name
            }


if __name__ == "__main__":
    game_controller = GameplayController()
    game_controller.run()
    pygame.quit()
