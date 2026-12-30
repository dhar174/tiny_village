# tiny_map_controller.py
import pygame
import heapq
import time
import logging
import os
from typing import Dict, List, Tuple, Optional, Set
from functools import lru_cache
from zlib import crc32
from tiny_locations import LocationManager, PointOfInterest
from tiny_village_art import meadow, paint_building, villager_sprite

BUILDING_INFO_METADATA_KEYS = ('capacity', 'owner', 'value', 'description')


class InfoPanel:
    """Information panel for displaying detailed information about locations and buildings."""
    
    def __init__(self, x, y, width=300, height=200):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.visible = False
        self.content = {}
        self.background_color = (240, 240, 240)
        self.border_color = (50, 50, 50)
        self.text_color = (20, 20, 20)
        self.title_color = (80, 80, 80)
        self.font_size = 16
        self.title_font_size = 18
        
    def show(self, content: Dict, mouse_pos: Tuple[int, int]):
        """Show the panel with given content near the mouse position."""
        self.content = content
        self.visible = True
        # Position panel near mouse but ensure it stays on screen
        self.x = min(mouse_pos[0] + 10, 800 - self.width)  # Assume 800px screen width
        self.y = min(mouse_pos[1] + 10, 600 - self.height)  # Assume 600px screen height
        
    def hide(self):
        """Hide the information panel."""
        self.visible = False
        self.content = {}
        
    def render(self, surface):
        """Render the information panel if visible."""
        if not self.visible or not self.content:
            return
            
        try:
            # Draw background
            panel_rect = pygame.Rect(self.x, self.y, self.width, self.height)
            pygame.draw.rect(surface, self.background_color, panel_rect)
            pygame.draw.rect(surface, self.border_color, panel_rect, 2)
            
            # Initialize fonts (with fallback)
            try:
                title_font = pygame.font.Font(None, self.title_font_size)
                text_font = pygame.font.Font(None, self.font_size)
            except:
                title_font = pygame.font.SysFont('Arial', self.title_font_size)
                text_font = pygame.font.SysFont('Arial', self.font_size)
            
            # Render content
            y_offset = self.y + 10
            
            # Title
            if 'name' in self.content:
                title_surface = title_font.render(self.content['name'], True, self.title_color)
                surface.blit(title_surface, (self.x + 10, y_offset))
                y_offset += 25
                
            # Other content
            for key, value in self.content.items():
                if key == 'name':
                    continue  # Already rendered as title
                    
                if y_offset + 20 > self.y + self.height - 10:
                    break  # Don't overflow panel
                    
                text = f"{key.replace('_', ' ').title()}: {value}"
                if len(text) > 35:  # Truncate long text
                    text = text[:32] + "..."
                    
                text_surface = text_font.render(text, True, self.text_color)
                surface.blit(text_surface, (self.x + 10, y_offset))
                y_offset += 18
                
        except pygame.error as e:
            logging.warning(f"Pygame error while rendering info panel: {e}")
        except Exception as e:
            logging.warning(f"Unexpected error rendering info panel: {e}")


class ContextMenu:
    """Context menu for buildings and locations with interactive options."""
    
    def __init__(self):
        self.visible = False
        self.x = 0
        self.y = 0
        self.width = 150
        self.options = []
        self.selected_option = -1
        self.target_object = None
        self.background_color = (255, 255, 255)
        self.border_color = (100, 100, 100)
        self.text_color = (20, 20, 20)
        self.hover_color = (200, 220, 255)
        self.font_size = 14
        
    def show(self, options: List[Dict], mouse_pos: Tuple[int, int], target_object):
        """Show context menu with given options at mouse position."""
        self.options = options
        self.target_object = target_object
        self.visible = True
        self.selected_option = -1
        
        # Calculate menu height based on options
        option_height = 25
        self.height = len(options) * option_height + 10
        
        # Position menu near mouse but ensure it stays on screen
        self.x = min(mouse_pos[0], 800 - self.width)  # Assume 800px screen width
        self.y = min(mouse_pos[1], 600 - self.height)  # Assume 600px screen height
        
    def hide(self):
        """Hide the context menu."""
        self.visible = False
        self.options = []
        self.target_object = None
        self.selected_option = -1
        
    def handle_mouse_motion(self, mouse_pos: Tuple[int, int]):
        """Handle mouse motion to highlight menu options."""
        if not self.visible:
            return
            
        # Check if mouse is over menu
        if (self.x <= mouse_pos[0] <= self.x + self.width and 
            self.y <= mouse_pos[1] <= self.y + self.height):
            
            # Calculate which option is being hovered
            option_height = 25
            relative_y = mouse_pos[1] - self.y - 5
            self.selected_option = max(0, min(len(self.options) - 1, relative_y // option_height))
        else:
            self.selected_option = -1
            
    def handle_click(self, mouse_pos: Tuple[int, int]) -> Optional[Dict]:
        """Handle click on context menu. Returns selected option or None."""
        if not self.visible:
            return None
            
        # Check if click is within menu bounds
        if (self.x <= mouse_pos[0] <= self.x + self.width and 
            self.y <= mouse_pos[1] <= self.y + self.height):
            
            option_height = 25
            relative_y = mouse_pos[1] - self.y - 5
            option_index = relative_y // option_height
            
            if 0 <= option_index < len(self.options):
                selected_option = self.options[option_index]
                self.hide()
                return selected_option
                
        return None
        
    def render(self, surface):
        """Render the context menu if visible."""
        if not self.visible or not self.options:
            return
            
        try:
            # Draw background
            menu_rect = pygame.Rect(self.x, self.y, self.width, self.height)
            pygame.draw.rect(surface, self.background_color, menu_rect)
            pygame.draw.rect(surface, self.border_color, menu_rect, 2)
            
            # Initialize font
            try:
                font = pygame.font.Font(None, self.font_size)
            except:
                font = pygame.font.SysFont('Arial', self.font_size)
            
            # Render options
            option_height = 25
            for i, option in enumerate(self.options):
                option_y = self.y + 5 + i * option_height
                option_rect = pygame.Rect(self.x + 2, option_y, self.width - 4, option_height)
                
                # Highlight selected option
                if i == self.selected_option:
                    pygame.draw.rect(surface, self.hover_color, option_rect)
                
                # Render option text
                text = option.get('label', 'Unknown')
                text_surface = font.render(text, True, self.text_color)
                text_x = self.x + 8
                text_y = option_y + (option_height - text_surface.get_height()) // 2
                surface.blit(text_surface, (text_x, text_y))
                
        except pygame.error as e:
            logging.warning(f"Pygame rendering error in context menu: {e}")


class MapController:
    @classmethod
    def from_restored_world(cls, world):
        """Project the staged entities into the same grid used for clicks and drawing."""
        footprints = []
        for building in world.buildings.values():
            lot = building.location
            footprints.append({
                "uuid": building.uuid, "name": building.name, "type": building.building_type,
                "rect": pygame.Rect(lot.x, lot.y, lot.width, lot.height),
            })
        data = {"width": world.width, "height": world.height, "terrain": dict(world.terrain),
                "buildings": footprints}
        village = cls(None, data, canvas_size=(world.width, world.height),
                      restored_buildings=world.buildings.values())
        for location in world.locations.values():
            village.add_location(location)
        return village

    def __init__(self, map_image_path, map_data, *, canvas_size=(800, 600), restored_buildings=None):
        self.map_data = map_data
        self._canvas_size = canvas_size
        self._name_font = None
        self.map_image = (self._create_village_meadow() if map_image_path is None
                          else self._load_map_image_safely(map_image_path))
        self.characters = {}  # Dictionary of characters currently on the map
        self.selected_character = None  # For user interactions
        self.pathfinder = EnhancedAStarPathfinder(self.map_data)  # Enhanced pathfinding system
        self.dynamic_obstacles = set()  # Dynamic obstacles that can change
        self.obstacle_update_time = 0  # Track when obstacles were last updated
        self.path_cache = {}  # Cache for computed paths
        self.cache_timeout = 5.0  # Cache timeout in seconds
        
        # New interactive components
        self.info_panel = InfoPanel(0, 0)
        self.context_menu = ContextMenu()
        self.selected_building = None
        self.selected_location = None
        # Location and POI management
        self.location_manager = LocationManager()
        self.points_of_interest = []  # List of PointOfInterest objects
        self.selected_location = None  # Currently selected location for info display
        self.selected_poi = None  # Currently selected POI
        
        # UI state for contextual information
        self.show_location_info = False
        self.info_display_time = 0
        self.info_timeout = 5.0  # How long to show info panels
        # Building management - convert legacy building data to Building objects
        if restored_buildings is None:
            self.buildings = []
            self._initialize_buildings()
        else:
            self.buildings = list(restored_buildings)
    
    def _load_map_image_safely(self, map_image_path):
        """
        Safely load map image with comprehensive error handling and fallback mechanisms.
        
        Args:
            map_image_path (str): Path to the map image file
            
        Returns:
            pygame.Surface: The loaded image or a fallback image
        """
        try:
            if not map_image_path:
                return self._create_default_map_image()
            
            # Check if file exists
            if not os.path.exists(map_image_path):
                logging.error(f"Map image file not found: {map_image_path}")
                return self._create_default_map_image()
            
            # Try to load the image
            try:
                image = pygame.image.load(map_image_path)
                logging.info(f"Successfully loaded map image: {map_image_path}")
                return image
            except pygame.error as e:
                logging.error(f"Pygame error loading map image '{map_image_path}': {e}")
                return self._create_default_map_image()
            except Exception as e:
                logging.error(f"Unexpected error loading map image '{map_image_path}': {e}")
                return self._create_default_map_image()
                
        except Exception as e:
            logging.error(f"Critical error in map image loading: {e}")
            return self._create_default_map_image()
    
    def _create_village_meadow(self):
        """Generate the normal-launch art with paths to the painted doors."""
        try:
            footprints = tuple(rect for building in self.map_data.get("buildings", ())
                               if (rect := self.get_building_rect(building)))
            return meadow(self._canvas_size, footprints)
        except Exception as error:
            logging.error("Could not generate pixel meadow: %s", error)
            return self._create_default_map_image(*self._canvas_size)

    def _create_default_map_image(self, width=800, height=600):
        """
        Create a default map image when the original cannot be loaded.
        
        Args:
            width (int): Width of the default map
            height (int): Height of the default map
            
        Returns:
            pygame.Surface: A simple default map image
        """
        try:
            # Create a simple default map with grass background and some basic features
            default_map = pygame.Surface((width, height))
            
            # Fill with grass green background
            grass_color = (34, 139, 34)  # Forest green
            default_map.fill(grass_color)
            
            # Add some basic features for visual interest
            road_color = (139, 69, 19)  # Brown road
            water_color = (65, 105, 225)  # Royal blue water
            
            # Draw a simple road
            pygame.draw.rect(default_map, road_color, (width//2 - 20, 0, 40, height))
            pygame.draw.rect(default_map, road_color, (0, height//2 - 20, width, 40))
            
            # Draw a small pond
            pygame.draw.circle(default_map, water_color, (width//4, height//4), 50)
            
            # Add a simple border
            border_color = (101, 67, 33)  # Dark brown
            pygame.draw.rect(default_map, border_color, (0, 0, width, height), 5)
            
            logging.info(f"Created default map image ({width}x{height})")
            return default_map
            
        except Exception as e:
            logging.error(f"Failed to create default map image: {e}")
            # Ultimate fallback - just a solid color surface
            try:
                fallback = pygame.Surface((width, height))
                fallback.fill((50, 50, 50))  # Dark gray
                return fallback
            except Exception as e2:
                logging.critical(f"Even fallback map creation failed: {e2}")
                # This should never happen, but if it does, return None
                # The calling code will need to handle this case
                return None
    
    def _initialize_buildings(self):
        """Initialize Building objects from map_data"""
        try:
            from tiny_buildings import Building
            # Convert legacy building data to Building objects if they exist
            for building_data in self.map_data.get("buildings", []):
                if isinstance(building_data, dict) and "rect" in building_data:
                    rect = building_data["rect"]
                    building = Building(
                        name=building_data.get("name", "Unknown Building"),
                        x=rect.left,
                        y=rect.top, 
                        width=rect.width,
                        height=rect.height,
                        length=rect.height,  # Use height as length for compatibility
                        building_type=building_data.get("type", "building")
                    )
                    self.buildings.append(building)
        except ImportError:
            # Fall back to legacy building handling if imports fail
            pass
    
    def add_building(self, building):
        """Add a Building object to the map"""
        self.buildings.append(building)
        # Also add it to pathfinding obstacles
        location = building.get_location()
        self.add_dynamic_obstacle((location.x, location.y, location.width, location.height))
    
    def get_buildings_at_position(self, position):
        """Get all buildings that contain the given position"""
        x, y = position
        buildings_at_pos = []
        for building in self.buildings:
            if building.is_within_building((x, y)):
                buildings_at_pos.append(building)
        return buildings_at_pos
    
    def get_building_by_location_properties(self, min_security=None, min_popularity=None, 
                                          required_activities=None):
        """Find buildings based on location properties"""
        matching_buildings = []
        for building in self.buildings:
            location = building.get_location()
            
            # Check security requirement
            if min_security is not None and location.security < min_security:
                continue
                
            # Check popularity requirement  
            if min_popularity is not None and location.popularity < min_popularity:
                continue
                
            # Check activity requirements
            if required_activities:
                available_activities = set(location.activities_available)
                required_set = set(required_activities)
                if not required_set.issubset(available_activities):
                    continue
                    
            matching_buildings.append(building)
        
        return matching_buildings

    def add_dynamic_obstacle(self, position: Tuple[int, int]):
        """Add a dynamic obstacle that can be updated in real-time"""
        self.dynamic_obstacles.add(position)
        self.pathfinder.add_dynamic_obstacle(position)
        self.invalidate_path_cache()
        self.obstacle_update_time = time.time()

    def remove_dynamic_obstacle(self, position: Tuple[int, int]):
        """Remove a dynamic obstacle"""
        self.dynamic_obstacles.discard(position)
        self.pathfinder.remove_dynamic_obstacle(position)
        self.invalidate_path_cache()
        self.obstacle_update_time = time.time()

    def add_location(self, location):
        """Add a location to the map"""
        self.location_manager.add_location(location)
    
    def add_point_of_interest(self, poi):
        """Add a point of interest to the map"""
        self.points_of_interest.append(poi)
    
    def find_location_at_point(self, x, y):
        """Find location at a specific point"""
        return self.location_manager.find_locations_containing_point(x, y)
    
    def find_poi_at_point(self, x, y, radius=10):
        """Find POI near a specific point"""
        for poi in self.points_of_interest:
            if poi.distance_to_point(x, y) <= radius:
                return poi
        return None
    
    def get_terrain_movement_modifier(self, position: Tuple[int, int]) -> float:
        """Get movement speed modifier based on terrain at position"""
        x, y = position
        
        # Check if position is in any location with special properties
        locations = self.find_location_at_point(x, y)
        if locations:
            location = locations[0]  # Use first location if multiple
            
            # Terrain modifiers based on location properties
            if "road" in location.name.lower():
                return 1.2  # Faster on roads
            elif "forest" in location.name.lower() or "woods" in location.name.lower():
                return 0.8  # Slower in forests
            elif "water" in location.name.lower():
                return 0.3  # Much slower in water
            elif "mountain" in location.name.lower() or "hill" in location.name.lower():
                return 0.6  # Slower on hills
            elif "beach" in location.name.lower() or "sand" in location.name.lower():
                return 0.7  # Slower on sand
        
        # Default terrain cost from map data
        terrain_cost = self.map_data.get("terrain", {}).get(position, 1.0)
        
        # Convert terrain cost to movement modifier (higher cost = slower movement)
        if terrain_cost <= 1.0:
            return 1.0  # Normal movement
        elif terrain_cost <= 2.0:
            return 0.8  # Slightly slower
        elif terrain_cost <= 5.0:
            return 0.5  # Much slower
        else:
            return 0.1  # Nearly impassable
    
    def find_nearest_safe_location(self, character, from_position=None):
        """Find the nearest safe location for a character"""
        if from_position is None:
            from_position = character.location.coordinates_location
        
        suitable_locations = []
        for location in self.location_manager.locations:
            if location.is_suitable_for_character(character):
                distance = location.distance_to_point_from_center(*from_position)
                safety_score = location.get_safety_score()
                # Combine distance and safety (closer and safer is better)
                score = safety_score - (distance * 0.01)
                suitable_locations.append((location, score))
        
        if suitable_locations:
            # Sort by score (higher is better)
            suitable_locations.sort(key=lambda x: x[1], reverse=True)
            return suitable_locations[0][0]
        
        return None

    def invalidate_path_cache(self):
        """Clear the path cache when obstacles change"""
        self.path_cache.clear()

    def find_path_cached(self, start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Find path with caching for better performance"""
        cache_key = (start, goal)
        current_time = time.time()

        # Check if we have a valid cached path
        if cache_key in self.path_cache:
            cached_path, cache_time = self.path_cache[cache_key]
            if current_time - cache_time < self.cache_timeout and cache_time > self.obstacle_update_time:
                return cached_path

        # Compute new path
        path = self.pathfinder.find_path(start, goal)
        self.path_cache[cache_key] = (path, current_time)

        return path

    def find_path_with_terrain_preference(self, start: Tuple[int, int], goal: Tuple[int, int], 
                                        character=None) -> List[Tuple[int, int]]:
        """Find path considering character movement preferences and terrain costs"""
        # Use terrain-aware pathfinding
        path = self.pathfinder.find_path(start, goal)
        
        # If character is provided, apply character-specific movement preferences
        if character and path:
            # Check if character has movement preferences
            movement_preferences = getattr(character, 'movement_preferences', {})
            
            # Avoid dangerous areas if character prefers safety
            if movement_preferences.get('avoid_danger', False):
                path = self._filter_path_for_safety(path, character)
            
            # Prefer roads if character likes efficiency
            if movement_preferences.get('prefer_roads', False):
                path = self._optimize_path_for_roads(path)
        
        return path
    
    def _filter_path_for_safety(self, path: List[Tuple[int, int]], character) -> List[Tuple[int, int]]:
        """Filter path to avoid dangerous locations"""
        safe_path = []
        safety_threshold = getattr(character, 'safety_threshold', 0)
        
        for point in path:
            locations = self.find_location_at_point(point[0], point[1])
            is_safe = True
            
            for location in locations:
                if location.get_safety_score() < safety_threshold:
                    is_safe = False
                    break
            
            if is_safe:
                safe_path.append(point)
            else:
                # Try to find alternative point nearby
                alternative = self._find_safe_alternative_point(point, character)
                if alternative:
                    safe_path.append(alternative)
                else:
                    safe_path.append(point)  # Keep original if no alternative
        
        return safe_path
    
    def _find_safe_alternative_point(self, point: Tuple[int, int], character) -> Optional[Tuple[int, int]]:
        """Find a safe alternative point near the given point"""
        x, y = point
        safety_threshold = getattr(character, 'safety_threshold', 0)
        
        # Check nearby points in expanding radius
        for radius in range(1, 6):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx*dx + dy*dy <= radius*radius:  # Within circle
                        alt_point = (x + dx, y + dy)
                        if self.pathfinder.is_walkable(alt_point):
                            locations = self.find_location_at_point(alt_point[0], alt_point[1])
                            is_safe = True
                            for location in locations:
                                if location.get_safety_score() < safety_threshold:
                                    is_safe = False
                                    break
                            if is_safe:
                                return alt_point
        return None
    
    def _optimize_path_for_roads(self, path: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Optimize path to prefer roads when possible"""
        # This is a simplified implementation - in a full system you'd use more sophisticated routing
        optimized_path = []
        for point in path:
            locations = self.find_location_at_point(point[0], point[1])
            on_road = any("road" in loc.name.lower() for loc in locations)
            
            if not on_road:
                # Try to find nearby road
                road_point = self._find_nearby_road(point)
                if road_point and self.pathfinder.is_walkable(road_point):
                    optimized_path.append(road_point)
                else:
                    optimized_path.append(point)
            else:
                optimized_path.append(point)
        
        return optimized_path
    
    def _find_nearby_road(self, point: Tuple[int, int], max_radius=3) -> Optional[Tuple[int, int]]:
        """Find nearby road point"""
        x, y = point
        for radius in range(1, max_radius + 1):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx*dx + dy*dy <= radius*radius:
                        check_point = (x + dx, y + dy)
                        locations = self.find_location_at_point(check_point[0], check_point[1])
                        if any("road" in loc.name.lower() for loc in locations):
                            return check_point
        return None

    def render(self, surface):
        # Render the map image with error handling
        try:
            if self.map_image is not None:
                surface.blit(self.map_image, (0, 0))
            else:
                # Fallback rendering if no map image is available
                logging.warning("No map image available for rendering")
                surface.fill((34, 139, 34))  # Fill with grass green as emergency fallback
        except pygame.error as e:
            logging.error(f"Pygame error rendering map image: {e}")
            surface.fill((34, 139, 34))  # Emergency fallback
        except Exception as e:
            logging.error(f"Unexpected error rendering map image: {e}")
            surface.fill((34, 139, 34))  # Emergency fallback


        # Render locations (optional - for debugging or special visualization)
        for location in getattr(self.location_manager, 'locations', ()):
            # Draw location boundaries with different colors based on properties
            color = self._get_location_render_color(location)
            pygame.draw.rect(surface, color, 
                           pygame.Rect(location.x, location.y, location.width, location.height), 1)

        # Render points of interest
        for poi in self.points_of_interest:
            color = self._get_poi_render_color(poi)
            pygame.draw.circle(surface, color, (poi.x, poi.y), poi.interaction_radius, 2)
            # Draw POI center
            pygame.draw.circle(surface, (255, 255, 255), (poi.x, poi.y), 3)

        for building in self.buildings or self.map_data.get("buildings", ()):
            rect = self.get_building_rect(building)
            if rect is None:
                continue
            paint_building(surface, rect, self._get_building_type(building))
            if hasattr(building, 'get_security_level') and building.get_security_level() > 7:
                pygame.draw.circle(surface, (0, 255, 0), rect.center, 3)

        for _, character in self._villagers_in_draw_order():
            art, rect = self._villager_art(character)
            x, y = rect.midbottom
            shadow = (x - 11, y - 6, 22, 9)
            pygame.draw.ellipse(surface, '#45613c', shadow)
            if self.selected_character is character:
                pygame.draw.ellipse(surface, '#f8de95', shadow, 2)
            surface.blit(art, rect)
            self._draw_villager_name(surface, character.name, (x, y + 4))

        self.context_menu.render(surface)
        self.info_panel.render(surface)

    def _villagers_in_draw_order(self):
        return sorted(self.characters.items(), key=lambda item: item[1].position[1])

    @staticmethod
    def _villager_art(character):
        color = tuple(pygame.Color(character.color))[:3]
        variant = crc32(character.name.encode('utf-8')) % 3
        sprite = villager_sprite(color, variant)
        return sprite, sprite.get_rect(midbottom=tuple(character.position))

    def _draw_villager_name(self, surface, name, anchor):
        if not pygame.font.get_init():
            return
        if self._name_font is None:
            self._name_font = pygame.font.Font(None, 17)
        label = self._name_font.render(name, True, '#faefce')
        rect = label.get_rect(midtop=anchor)
        pygame.draw.rect(surface, '#263b31', rect.inflate(8, 4))
        surface.blit(label, rect)

    def _get_building_color(self, building):
        """Get color for building based on its properties"""
        # Default building color
        base_color = (150, 150, 150)
        
        try:
            building_type = getattr(building, 'building_type', 'building')
            if building_type == 'house':
                base_color = (139, 69, 19)  # Brown for houses
            elif building_type == 'commercial':
                base_color = (70, 130, 180)  # Steel blue for commercial
            elif building_type == 'office':
                base_color = (105, 105, 105)  # Dim gray for offices
                
            # Modify based on popularity (brighter = more popular)
            if hasattr(building, 'get_popularity_level'):
                popularity = building.get_popularity_level()
                brightness_factor = 1.0 + (popularity / 20.0)  # Up to 50% brighter
                base_color = tuple(min(255, int(c * brightness_factor)) for c in base_color)
                
        except Exception:
            # Fall back to default color if anything goes wrong
            pass
            
        return base_color

        # Render selected location/POI info
        if self.show_location_info and (self.selected_location or self.selected_poi):
            self._render_info_panel(surface)

    def _get_location_render_color(self, location):
        """Get color for rendering location based on its properties"""
        # Color coding: Green = safe, Yellow = neutral, Red = dangerous
        safety_score = location.get_safety_score()
        if safety_score >= 5:
            return (0, 255, 0)  # Green - safe
        elif safety_score >= 2:
            return (255, 255, 0)  # Yellow - neutral
        else:
            return (255, 0, 0)  # Red - dangerous

    def _get_poi_render_color(self, poi):
        """Get color for rendering POI based on its type and availability"""
        if len(poi.current_users) >= poi.max_users:
            return (255, 0, 0)  # Red - full
        elif poi.poi_type == "bench":
            return (139, 69, 19)  # Brown
        elif poi.poi_type == "well":
            return (0, 0, 255)  # Blue
        elif poi.poi_type == "garden":
            return (0, 255, 0)  # Green
        else:
            return (128, 128, 128)  # Gray - generic

    def _render_info_panel(self, surface):
        """Render information panel for selected location or POI"""
        panel_width = 250
        panel_height = 150
        panel_x = surface.get_width() - panel_width - 10
        panel_y = 10

        # Draw panel background
        panel_rect = pygame.Rect(panel_x, panel_y, panel_width, panel_height)
        # Create a new surface with SRCALPHA for transparency
        panel_surface = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        pygame.draw.rect(panel_surface, (0, 0, 0, 180), panel_surface.get_rect())  # Semi-transparent black
        surface.blit(panel_surface, (panel_x, panel_y))  # Blit the transparent panel onto the main surface
        pygame.draw.rect(surface, (255, 255, 255), panel_rect, 2)  # White border

        # Prepare info text
        if self.selected_location:
            info = self._get_location_info_text(self.selected_location)
        elif self.selected_poi:
            info = self._get_poi_info_text(self.selected_poi)
        else:
            return

        # Render text (this is a simplified version - you'd want better text rendering)
        font_size = 12
        line_height = font_size + 2
        y_offset = panel_y + 10

        font = pygame.font.Font(None, font_size)  # Use default font with specified size
        for line in info:
            text_surface = font.render(line, True, (255, 255, 255))  # Render text in white
            surface.blit(text_surface, (panel_x + 10, y_offset))  # Draw text on the panel
            y_offset += line_height

    def _get_location_info_text(self, location):
        """Get formatted text information for a location"""
        return [
            f"Location: {location.name}",
            f"Security: {location.security}",
            f"Popularity: {location.popularity}",
            f"Visitors: {len(location.current_visitors)}",
            f"Activities: {len(location.activities_available)}",
            f"Safety Score: {location.get_safety_score():.1f}"
        ]

    def _get_poi_info_text(self, poi):
        """Get formatted text information for a POI"""
        return [
            f"POI: {poi.name}",
            f"Type: {poi.poi_type}",
            f"Users: {len(poi.current_users)}/{poi.max_users}",
            f"Available: {'Yes' if poi.get_info()['available'] else 'No'}",
            f"Description: {poi.description[:20]}..."
        ]

    def update(self, dt):
        # Update each character's position on the map
        for char_id, character in self.characters.items():
            self.update_character_position(char_id, dt)

        # Update location visitor tracking
        self._update_location_visitors()

        # Handle info display timeout
        if self.show_location_info and time.time() - self.info_display_time > self.info_timeout:
            self.show_location_info = False

    def _update_location_visitors(self):
        """Update visitor tracking for all locations"""
        for location in getattr(self.location_manager, 'locations', ()):
            # Check for missing visitors (characters that left)
            location.check_for_missing_visitors()

            # Add new visitors
            for char_id, character in self.characters.items():
                if hasattr(character, 'location') and hasattr(character.location, 'coordinates_location'):
                    if location.contains_point(*character.location.coordinates_location):
                        if character not in location.current_visitors:
                            location.character_within_location(character)

    def handle_event(self, event):
        # Handle events like mouse clicks or key presses
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click
                self.handle_left_click(event.pos)
            elif event.button == 3:  # Right click
                self.handle_right_click(event.pos)
        elif event.type == pygame.MOUSEMOTION:
            self.context_menu.handle_mouse_motion(event.pos)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.hide_ui_elements()

    def handle_left_click(self, position):
        # Check if clicking on context menu
        selected_option = self.context_menu.handle_click(position)
        if selected_option:
            self.execute_context_action(selected_option)
            return
            
        # Hide UI elements on left click elsewhere
        self.hide_ui_elements()
        
        # Determine what is at the clicked position
        try:
          self.handle_click(event.pos)
        except Exception:
          self.handle_click(position)

    def handle_click(self, position):
        # Determine what is at the clicked position (priority order)
        char_id = self.is_character(position)
        building = self.is_building(position)
        
        if char_id:
            self.select_character(char_id)
        elif building:
            self.select_building(building, position)
        else:
            self.clear_selections()

    def handle_right_click(self, position):
        # Hide existing UI elements
        self.hide_ui_elements()
        
        # Determine what is at the clicked position for context menu
        building = self.is_building(position)
        char_id = self.is_character(position)
        
        if building:
            self.show_building_context_menu(building, position)
        elif char_id:
            self.show_character_context_menu(char_id, position)
        else:
            self.show_general_context_menu(position)

    def hide_ui_elements(self):
        """Hide all interactive UI elements."""
        self.context_menu.hide()
        self.info_panel.hide()

    def select_location(self, location):
        """Select a location and show its information"""
        self.selected_location = location
        self.selected_poi = None
        self.show_location_info = True
        self.info_display_time = time.time()
        print(f"Selected location: {location.name}")

    def select_poi(self, poi):
        """Select a POI and show its information"""
        self.selected_poi = poi
        self.selected_location = None
        self.show_location_info = True
        self.info_display_time = time.time()
        print(f"Selected POI: {poi.name}")

    def clear_selections(self):
        """Clear all selections"""
        self.selected_character = None
        self.selected_building = None
        self.selected_location = None
        self.selected_poi = None
        self.show_location_info = False

    def get_contextual_menu_options(self, position):
        """Get available contextual menu options for a position"""
        options = []

        # Check what's at this position
        char_id = self.is_character(position)
        poi = self.find_poi_at_point(position[0], position[1])
        locations = self.find_location_at_point(position[0], position[1])
        building = self.is_building(position)

        if char_id:
            options.extend(["Select Character", "Follow Character", "Talk to Character"])

        if poi:
            options.extend([f"Interact with {poi.name}"])
            if hasattr(self, 'selected_character') and self.selected_character:
                options.extend([action.name for action in poi.get_possible_interactions(self.selected_character)])

        if locations:
            location = locations[0]
            options.extend([f"Visit {location.name}"])
            if self.selected_character:
                recommended_activities = location.get_recommended_activities_for_character(self.selected_character)
                options.extend(recommended_activities)

        if building:
            building_name = self._get_building_name(building)
            options.extend([f"Enter {building_name}", f"Inspect {building_name}"])

        if not options:
            options.append("Move here")

        return options

    def update_character_position(self, character_id, dt):
        # Update character positions based on pathfinding
        character = self.characters[character_id]
        if character.path:
            next_node = character.path[0]
            direction = pygame.math.Vector2(next_node) - character.position
            
            # Apply terrain movement modifier
            current_pos = (int(character.position.x), int(character.position.y))
            movement_modifier = self.get_terrain_movement_modifier(current_pos)
            modified_speed = character.speed * movement_modifier
            
            if direction.length() <= modified_speed * dt:
                character.position = pygame.math.Vector2(next_node)
                character.path.pop(0)
            else:
                character.position += direction.normalize() * modified_speed * dt
            graph = getattr(character, 'graph_manager', None)
            if graph is not None and getattr(graph, 'economic_simulation', None) is not None:
                graph.update_location(character, character.position)

    def is_character(self, position):
        # Let the actor that paints the visible pixel win over any foot radius.
        x, y = map(int, position)
        for char_id, char_info in reversed(self._villagers_in_draw_order()):
            art, rect = self._villager_art(char_info)
            if rect.collidepoint(x, y) and art.get_at((x - rect.x, y - rect.y)).a:
                return char_id

        point = pygame.Vector2(position)
        for char_id, char_info in self.characters.items():
            if point.distance_to(char_info.position) < 10:
                return char_id
        return None

    def select_character(self, char_id):
        # Select a character when clicked
        self.selected_character = self.characters[char_id]
        self.selected_building = None
        self.selected_location = None
        
        # Show character information panel
        character_info = self.get_character_info(self.selected_character)
        mouse_pos = pygame.mouse.get_pos()
        self.info_panel.show(character_info, mouse_pos)
        
        print(f"Selected {self.selected_character.name}")

    def select_building(self, building, position):
        """Select a building and show its information panel."""
        self.selected_building = building
        self.selected_character = None
        self.selected_location = None
        
        # Show building information panel
        building_info = self.get_building_info(building)
        self.info_panel.show(building_info, position)
        
        print(f"Selected {self._get_building_name(building)}")

    def get_character_info(self, character) -> Dict:
        """Get detailed information about a character for the info panel."""
        info = {
            'name': getattr(character, 'name', 'Unknown Character'),
            'type': 'Character',
            'position': f"({int(character.position.x)}, {int(character.position.y)})",
        }
        
        # Add additional character attributes if available
        if hasattr(character, 'energy'):
            info['energy'] = getattr(character, 'energy', 'Unknown')
        if hasattr(character, 'health'):
            info['health'] = getattr(character, 'health', 'Unknown')
        if hasattr(character, 'mood'):
            info['mood'] = getattr(character, 'mood', 'Unknown')
        if hasattr(character, 'job'):
            info['job'] = getattr(character, 'job', 'Unemployed')
            
        return info

    def _is_building_target(self, building) -> bool:
        """Return True for building dicts/objects based on building-specific shape.

        Legacy map-data buildings are dicts with a ``rect`` entry. Object-backed
        buildings expose attributes such as ``building_type`` or geometric
        dimensions like ``length`` and ``width``. Character objects may expose
        location-style helpers, but they typically do not have these
        building-specific attributes.
        """
        if isinstance(building, dict):
            return 'rect' in building

        return (
            hasattr(building, 'rect')
            or hasattr(building, 'building_type')
            or (hasattr(building, 'length') and hasattr(building, 'width'))
        )

    def _get_building_name(self, building) -> str:
        """Get a building name from either legacy dict data or a Building object."""
        if hasattr(building, 'get'):
            return building.get('name', 'Unknown Building')
        return getattr(building, 'name', 'Unknown Building')

    def _get_building_type(self, building) -> str:
        """Get a building type from either legacy dict data or a Building object."""
        if hasattr(building, 'get'):
            return building.get('building_type') or building.get('type', 'building')
        return getattr(
            building,
            'building_type',
            getattr(building, 'type', 'building'),
        )

    def get_building_rect(self, building) -> Optional[pygame.Rect]:
        """Return a pygame.Rect for either a Building object or legacy building mapping."""
        rect = None
        if hasattr(building, 'get'):
            rect = building.get('rect')
            if isinstance(rect, pygame.Rect):
                return rect

        location = getattr(building, 'location', None)
        if location is None and hasattr(building, 'get_location'):
            try:
                location = building.get_location()
            except (AttributeError, TypeError):
                logging.debug(
                    "Building object did not provide a usable location",
                    exc_info=True,
                )
                location = None

        if isinstance(location, pygame.Rect):
            return location

        rect_signature = self._get_rect_signature(location)
        if rect_signature is None:
            coordinates = getattr(building, 'coordinates_location', None)
            width = getattr(building, 'width', None)
            height = getattr(building, 'length', None)
            if height is None:
                height = getattr(building, 'height', None)
            if coordinates and width is not None and height is not None:
                rect_signature = (coordinates[0], coordinates[1], width, height)

        if rect_signature is None:
            return None

        return pygame.Rect(*rect_signature)

    def _get_building_rect(self, building) -> Optional[pygame.Rect]:
        """Backward-compatible private alias for building rect resolution."""
        return self.get_building_rect(building)

    def _get_rect_signature(self, rect) -> Optional[Tuple[int, int, int, int]]:
        """Return a comparable `(x, y, width, height)` tuple for a rect-like object."""
        if rect is None:
            return None

        x = getattr(rect, 'x', None)
        if x is None:
            x = getattr(rect, 'left', None)

        y = getattr(rect, 'y', None)
        if y is None:
            y = getattr(rect, 'top', None)

        width = getattr(rect, 'width', None)
        height = getattr(rect, 'height', None)

        if None in (x, y, width, height):
            return None

        return (x, y, width, height)

    def _get_building_rect_signature(self, building) -> Optional[Tuple[int, int, int, int]]:
        """Get a rect signature from either legacy dict data or a Building object."""
        return self._get_rect_signature(self.get_building_rect(building))

    def _get_original_building_data(self, building):
        """Look up the legacy building dictionary that matches a Building object's rect."""
        building_rect = self._get_building_rect_signature(building)
        if building_rect is None:
            return None

        for original_data in self.map_data.get("buildings", []):
            if not isinstance(original_data, dict):
                continue
            if self._get_rect_signature(original_data.get("rect")) == building_rect:
                return original_data

        return None

    def get_building_info(self, building) -> Dict:
        """Get detailed information about a building for the info panel."""
        info = {
            'name': self._get_building_name(building),
            'type': self._get_building_type(building),
        }
        
        # Add building-specific information
        building_rect = self._get_building_rect_signature(building)
        if building_rect is not None:
            x, y, width, height = building_rect
            info['position'] = f"({x}, {y})"
            info['size'] = f"{width} x {height}"
            info['area'] = width * height
             
        # Add additional building attributes if available
        if hasattr(building, 'get'):
            for key in BUILDING_INFO_METADATA_KEYS:
                if key in building:
                    info[key] = building[key]
        else:
            original_data = self._get_original_building_data(building)
            for key in BUILDING_INFO_METADATA_KEYS:
                if original_data and key in original_data:
                    info[key] = original_data[key]
                elif hasattr(building, key):
                    value = getattr(building, key)
                    if value is not None:
                        info[key] = value
                 
        return info

    def show_building_context_menu(self, building, position):
        """Show context menu for a building."""
        options = [
            {'label': 'Enter Building', 'action': 'enter', 'target': building},
            {'label': 'View Details', 'action': 'details', 'target': building},
            {'label': 'Get Directions', 'action': 'directions', 'target': building},
        ]
        
        # Add building-specific options
        building_type = self._get_building_type(building)
        if building_type == 'shop':
            options.insert(1, {'label': 'Browse Items', 'action': 'browse', 'target': building})
        elif building_type == 'house':
            options.insert(1, {'label': 'Knock on Door', 'action': 'knock', 'target': building})
        elif building_type == 'social':
            options.insert(1, {'label': 'Join Activity', 'action': 'join', 'target': building})
            
        self.context_menu.show(options, position, building)

    def show_character_context_menu(self, char_id, position):
        """Show context menu for a character."""
        character = self.characters[char_id]
        options = [
            {'label': 'Talk to Character', 'action': 'talk', 'target': character},
            {'label': 'View Details', 'action': 'details', 'target': character},
            {'label': 'Follow Character', 'action': 'follow', 'target': character},
            {'label': 'Trade with Character', 'action': 'trade', 'target': character},
        ]
        
        self.context_menu.show(options, position, character)

    def show_general_context_menu(self, position):
        """Show general context menu for empty areas."""
        options = [
            {'label': 'Move Here', 'action': 'move', 'target': position},
            {'label': 'Inspect Area', 'action': 'inspect', 'target': position},
            {'label': 'Place Marker', 'action': 'marker', 'target': position},
        ]
        
        self.context_menu.show(options, position, None)

    def execute_context_action(self, option):
        """Execute the selected context menu action."""
        action = option.get('action')
        target = option.get('target')
        
        if action == 'enter' and self._is_building_target(target):
            self.enter_building_target(target)
        elif action == 'details':
            self.show_target_details(target)
        elif action == 'directions':
            self.show_directions_to_target(target)
        elif action == 'browse':
            self.browse_building_items(target)
        elif action == 'knock':
            self.knock_on_door(target)
        elif action == 'join':
            self.join_building_activity(target)
        elif action == 'talk':
            self.talk_to_character(target)
        elif action == 'follow':
            self.follow_character(target)
        elif action == 'trade':
            self.trade_with_character(target)
        elif action == 'move':
            self.move_to_position(target)
        elif action == 'inspect':
            self.inspect_area(target)
        elif action == 'marker':
            self.place_marker(target)
        else:
            print(f"Unknown action: {action}")

    def show_target_details(self, target):
        """Show detailed information about the target."""
        if self._is_building_target(target):
            info = self.get_building_info(target)
        elif hasattr(target, 'position'):  # Character
            info = self.get_character_info(target)
        else:
            info = {'name': 'Unknown', 'type': 'Unknown'}
            
        mouse_pos = pygame.mouse.get_pos()
        self.info_panel.show(info, mouse_pos)

    def show_directions_to_target(self, target):
        """Show directions to the target location."""
        target_rect = self._get_building_rect_signature(target)
        if target_rect is not None:
            x, y, width, height = target_rect
            target_pos = (x + width // 2, y + height // 2)
            print(f"Directions to {self._get_building_name(target)}: {target_pos}")
        else:
            print("Cannot provide directions to this target")

    def browse_building_items(self, building):
        """Browse items available in a building."""
        print(f"Browsing items in {self._get_building_name(building)}")
        # This would integrate with an inventory/shop system

    def knock_on_door(self, building):
        """Knock on a building's door."""
        print(f"Knocking on the door of {self._get_building_name(building)}")
        # This would trigger character interactions

    def join_building_activity(self, building):
        """Join an activity at a building."""
        print(f"Joining activity at {self._get_building_name(building)}")
        # This would integrate with the activity system

    def talk_to_character(self, character):
        """Initiate conversation with a character."""
        name = getattr(character, 'name', 'Unknown Character')
        print(f"Starting conversation with {name}")
        # This would integrate with the dialogue system

    def follow_character(self, character):
        """Follow a character."""
        name = getattr(character, 'name', 'Unknown Character')
        print(f"Following {name}")
        # This would update pathfinding to follow the target

    def trade_with_character(self, character):
        """Initiate trade with a character."""
        name = getattr(character, 'name', 'Unknown Character')
        print(f"Initiating trade with {name}")
        # This would open a trade interface

    def move_to_position(self, position):
        """Move selected character to position."""
        if self.selected_character:
            print(f"Moving {self.selected_character.name} to {position}")
            # This would update character pathfinding
        else:
            print("No character selected to move")

    def inspect_area(self, position):
        """Inspect the area at the given position."""
        print(f"Inspecting area at {position}")
        # This would show area information

    def place_marker(self, position):
        """Place a marker at the given position."""
        print(f"Placing marker at {position}")
        # This would add a visual marker to the map

    def enter_building_target(self, building):
        """Enter a known building target directly.

        This is the preferred entry point for context-menu actions where the
        selected building object/dict is already known. Use ``enter_building()``
        when starting from a click position that still needs to be resolved to a
        building.
        """
        if not building:
            return

        if hasattr(building, 'name'):
            building_name = building.name
            print(f"Entering {building_name}")

            if hasattr(building, 'get_available_activities'):
                activities = building.get_available_activities()
                if activities:
                    print(f"Available activities: {', '.join(activities)}")

            if hasattr(building, 'get_security_level'):
                security = building.get_security_level()
                popularity = building.get_popularity_level()
                print(f"Security level: {security}, Popularity: {popularity}")
        else:
            print(f"Entering {building.get('name', 'Unknown Building')}")

    def is_building(self, position):
        # Check if a building is at the clicked position using Building objects
        buildings_at_pos = self.get_buildings_at_position(position)
        if buildings_at_pos:
            return buildings_at_pos[0]  # Return the first building found
            
        # Fall back to legacy building check
        for building in self.map_data.get("buildings", []):
            if "rect" in building and building["rect"].collidepoint(position):
                return building
        return None


    def enter_building(self, target):
        """Enter a building using either a direct building target or a clicked position."""
        building = target
        if isinstance(target, (tuple, list)) and len(target) == 2:
            building = self.is_building(target)

        if building:
            self.enter_building_target(building)
    
    def find_safe_locations(self, min_security=7):
        """Find locations with high security for characters seeking safety"""
        return self.get_building_by_location_properties(min_security=min_security)
    
    def find_popular_locations(self, min_popularity=6):
        """Find popular locations for social characters"""
        return self.get_building_by_location_properties(min_popularity=min_popularity)
    
    def find_locations_with_activity(self, activity):
        """Find locations that offer a specific activity"""
        return self.get_building_by_location_properties(required_activities=[activity])
    
    def get_location_recommendations_for_character(self, character_traits):
        """Get location recommendations based on character traits"""
        recommendations = []
        
        # Safety-seeking characters prefer secure locations
        if character_traits.get('risk_aversion', 5) > 7:
            safe_locations = self.find_safe_locations(min_security=7)
            recommendations.extend([(loc, 'safety') for loc in safe_locations])
        
        # Social characters prefer popular locations
        if character_traits.get('sociability', 5) > 7:
            popular_locations = self.find_popular_locations(min_popularity=6)
            recommendations.extend([(loc, 'social') for loc in popular_locations])
        
        # Rest-seeking characters prefer houses with rest activities
        if character_traits.get('energy_level', 5) < 3:
            rest_locations = self.find_locations_with_activity('rest')
            recommendations.extend([(loc, 'rest') for loc in rest_locations])
            
        return recommendations


class AStarPathfinder:
    def __init__(self, map_data):
        self.map_data = map_data
        self.grid = self.create_grid(map_data)

    def create_grid(self, map_data):
        # Create a grid for pathfinding based on map data
        grid = []
        for y in range(map_data["height"]):
            row = []
            for x in range(map_data["width"]):
                row.append(0)  # 0 for walkable, 1 for non-walkable
            grid.append(row)

        for building in map_data["buildings"]:
            for y in range(building["rect"].top, building["rect"].bottom):
                for x in range(building["rect"].left, building["rect"].right):
                    grid[y][x] = 1

        return grid

    def find_path(self, start, goal):
        # Implement A* algorithm to find path from start to goal
        open_set = []
        heapq.heappush(open_set, (0, start))
        open_set_hash = {start}  # Paired set for O(1) membership checks
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        while open_set:
            _, current = heapq.heappop(open_set)
            open_set_hash.discard(current)

            if current == goal:
                return self.reconstruct_path(came_from, current)

            for neighbor in self.get_neighbors(current):
                tentative_g_score = g_score[current] + 1
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = g_score[neighbor] + self.heuristic(
                        neighbor, goal
                    )
                    if neighbor not in open_set_hash:
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))
                        open_set_hash.add(neighbor)

        return []

    def heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_neighbors(self, node):
        neighbors = [
            (node[0] + 1, node[1]),
            (node[0] - 1, node[1]),
            (node[0], node[1] + 1),
            (node[0], node[1] - 1),
        ]
        return [n for n in neighbors if self.is_walkable(n)]

    def is_walkable(self, node):
        x, y = node
        return (
            0 <= x < len(self.grid[0])
            and 0 <= y < len(self.grid)
            and self.grid[y][x] == 0
        )

    def reconstruct_path(self, came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path


class EnhancedAStarPathfinder:
    def __init__(self, map_data):
        self.map_data = map_data
        self.grid = self.create_grid(map_data)
        self.dynamic_obstacles = set()
        self.movement_costs = {}  # Different terrain movement costs
        self.path_smoothing = True  # Enable path smoothing

    def create_grid(self, map_data):
        """Create a grid for pathfinding with terrain costs"""
        grid = []
        for y in range(map_data["height"]):
            row = []
            for x in range(map_data["width"]):
                # Default terrain cost (0 = walkable, higher numbers = more expensive)
                terrain_cost = map_data.get("terrain", {}).get((x, y), 1)
                row.append(terrain_cost)
            grid.append(row)

        # Mark buildings as non-walkable
        for building in map_data["buildings"]:
            for y in range(building["rect"].top, building["rect"].bottom):
                for x in range(building["rect"].left, building["rect"].right):
                    if 0 <= y < len(grid) and 0 <= x < len(grid[0]):
                        grid[y][x] = float('inf')  # Impassable

        return grid

    def add_dynamic_obstacle(self, position: Tuple[int, int]):
        """Add a dynamic obstacle"""
        self.dynamic_obstacles.add(position)

    def remove_dynamic_obstacle(self, position: Tuple[int, int]):
        """Remove a dynamic obstacle"""
        self.dynamic_obstacles.discard(position)

    def find_path(self, start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Enhanced A* algorithm with dynamic obstacles and jump point search optimization"""
        if not self.is_walkable(start) or not self.is_walkable(goal):
            logging.warning(f"Invalid start {start} or goal {goal} for pathfinding")
            return []

        # Use Jump Point Search for better performance on open areas
        if self.should_use_jps(start, goal):
            return self.jump_point_search(start, goal)
        else:
            return self.standard_astar(start, goal)

    def should_use_jps(self, start: Tuple[int, int], goal: Tuple[int, int]) -> bool:
        """Determine if Jump Point Search should be used"""
        # Use JPS for longer distances with fewer obstacles
        distance = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
        obstacle_density = len(self.dynamic_obstacles) / (self.map_data["width"] * self.map_data["height"])
        return distance > 20 and obstacle_density < 0.1

    def jump_point_search(self, start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Jump Point Search implementation for faster pathfinding"""
        open_set = []
        heapq.heappush(open_set, (0, start))
        open_set_hash = {start}  # Paired set for O(1) membership checks
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

        while open_set:
            _, current = heapq.heappop(open_set)
            open_set_hash.discard(current)

            if current == goal:
                path = self.reconstruct_path(came_from, current)
                return self.smooth_path(path) if self.path_smoothing else path

            # Find jump points in all directions
            for dx, dy in directions:
                jump_point = self.jump(current, (dx, dy), goal)
                if jump_point:
                    new_cost = g_score[current] + self.heuristic(current, jump_point)

                    if jump_point not in g_score or new_cost < g_score[jump_point]:
                        came_from[jump_point] = current
                        g_score[jump_point] = new_cost
                        f_score[jump_point] = new_cost + self.heuristic(jump_point, goal)
                        if jump_point not in open_set_hash:
                            heapq.heappush(open_set, (f_score[jump_point], jump_point))
                            open_set_hash.add(jump_point)

        return []

    def jump(self, current: Tuple[int, int], direction: Tuple[int, int], goal: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """Jump function for Jump Point Search"""
        x, y = current
        dx, dy = direction
        if not (dx or dy):
            return None

        # Saved maps can be wider than Python's recursion limit.
        while True:
            x, y = x + dx, y + dy
            point = (x, y)
            if not self.is_walkable(point):
                return None
            if point == goal or self.has_forced_neighbors(point, direction):
                return point
            # A diagonal scan can probe straight lines, which scan iteratively too.
            if dx and dy and (self.jump(point, (dx, 0), goal) or self.jump(point, (0, dy), goal)):
                return point

    def has_forced_neighbors(self, position: Tuple[int, int], direction: Tuple[int, int]) -> bool:
        """Check if a position has forced neighbors (jump point condition)"""
        x, y = position
        dx, dy = direction

        if dx == 0 or dy == 0:  # Straight movement
            if dx == 0:  # Vertical movement
                return (not self.is_walkable((x - 1, y - dy)) and self.is_walkable((x - 1, y))) or \
                       (not self.is_walkable((x + 1, y - dy)) and self.is_walkable((x + 1, y)))
            else:  # Horizontal movement
                return (not self.is_walkable((x - dx, y - 1)) and self.is_walkable((x, y - 1))) or \
                       (not self.is_walkable((x - dx, y + 1)) and self.is_walkable((x, y + 1)))
        else:  # Diagonal movement
            return (not self.is_walkable((x - dx, y)) and self.is_walkable((x - dx, y + dy))) or \
                   (not self.is_walkable((x, y - dy)) and self.is_walkable((x + dx, y - dy)))

    def standard_astar(self, start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Standard A* algorithm with terrain costs"""
        open_set = []
        heapq.heappush(open_set, (0, start))
        open_set_hash = {start}  # Paired set for O(1) membership checks
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        while open_set:
            _, current = heapq.heappop(open_set)
            open_set_hash.discard(current)

            if current == goal:
                path = self.reconstruct_path(came_from, current)
                return self.smooth_path(path) if self.path_smoothing else path

            for neighbor in self.get_neighbors(current):
                # Calculate movement cost including terrain
                movement_cost = self.get_movement_cost(current, neighbor)
                tentative_g_score = g_score[current] + movement_cost

                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = g_score[neighbor] + self.heuristic(neighbor, goal)
                    if neighbor not in open_set_hash:
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))
                        open_set_hash.add(neighbor)

        return []

    def get_movement_cost(self, from_pos: Tuple[int, int], to_pos: Tuple[int, int]) -> float:
        """Calculate movement cost between two positions"""
        base_cost = 1.0

        # Diagonal movement costs more
        if abs(from_pos[0] - to_pos[0]) + abs(from_pos[1] - to_pos[1]) == 2:
            base_cost = 1.414  # sqrt(2)

        # Add terrain cost
        x, y = to_pos
        if 0 <= y < len(self.grid) and 0 <= x < len(self.grid[0]):
            terrain_cost = self.grid[y][x]
            if terrain_cost == float('inf'):
                return float('inf')
            base_cost *= terrain_cost

        return base_cost

    def smooth_path(self, path: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Smooth the path by removing unnecessary waypoints"""
        if len(path) <= 2:
            return path

        smoothed = [path[0]]
        i = 0

        while i < len(path) - 1:
            j = len(path) - 1

            # Find the farthest visible point
            while j > i + 1:
                if self.line_of_sight(path[i], path[j]):
                    break
                j -= 1

            smoothed.append(path[j])
            i = j

        return smoothed

    def line_of_sight(self, start: Tuple[int, int], end: Tuple[int, int]) -> bool:
        """Check if there's a clear line of sight between two points"""
        x0, y0 = start
        x1, y1 = end

        # Bresenham's line algorithm
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        err = dx - dy

        while True:
            if not self.is_walkable((x0, y0)):
                return False

            if x0 == x1 and y0 == y1:
                break

            e2 = 2 * err

            if e2 > -dy:
                err -= dy
                x0 += sx

            if e2 < dx:
                err += dx
                y0 += sy

        return True

    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Improved heuristic function (octile distance for 8-directional movement)"""
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        return max(dx, dy) + (1.414 - 1) * min(dx, dy)

    def get_neighbors(self, node: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Get 8-directional neighbors"""
        x, y = node
        neighbors = []

        # 8-directional movement
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue

                new_x, new_y = x + dx, y + dy
                if self.is_walkable((new_x, new_y)):
                    # Check for corner cutting in diagonal movement
                    if dx != 0 and dy != 0:
                        if not self.is_walkable((x + dx, y)) or not self.is_walkable((x, y + dy)):
                            continue
                    neighbors.append((new_x, new_y))

        return neighbors

    def is_walkable(self, node: Tuple[int, int]) -> bool:
        """Check if a node is walkable considering dynamic obstacles"""
        x, y = node

        # Check bounds
        if not (0 <= x < len(self.grid[0]) and 0 <= y < len(self.grid)):
            return False

        # Check static obstacles
        if self.grid[y][x] == float('inf'):
            return False

        # Check dynamic obstacles
        if (x, y) in self.dynamic_obstacles:
            return False

        return True

    def reconstruct_path(self, came_from: Dict, current: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Reconstruct path from came_from dictionary"""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path


# Example usage
if __name__ == "__main__":
    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    clock = pygame.time.Clock()
    running = True

    # Initialize the Map Controller with error-safe image path
    # The MapController will handle missing images gracefully with fallback
    map_image_path = "assets/map.png"  # Preferred path
    if not os.path.exists(map_image_path):
        # Try alternative paths or use None to trigger fallback creation
        map_image_path = None
        logging.info("Using fallback map image creation")
    
    map_controller = MapController(
        map_image_path,
        map_data={
            "width": 100,
            "height": 100,
            "buildings": [
                {"name": "Town Hall", "rect": pygame.Rect(100, 150, 50, 50)},
                # Add more buildings with their positions and sizes
            ],
        },
    )

    # Main game loop
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            else:
                map_controller.handle_event(event)

        map_controller.update(clock.tick() / 1000.0)
        map_controller.render(screen)
        pygame.display.flip()

    pygame.quit()
