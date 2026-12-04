"""Observable art and interaction contracts for the stock Pygame map."""

from tests.test_graph_initialization import FreshPythonTestCase
from tests.test_tiny_gameplay_controller_event_processing import TestEventActorExecution


class TestPixelVillage(FreshPythonTestCase):
    def run_world(self, source):
        TestEventActorExecution.run_village(self, source, visual=True)

    def test_default_map_has_textured_ground_connected_to_real_buildings(self):
        self.run_world("""
import pygame
village = controller.map_controller
background = village.map_image
assert background.get_size() == controller.screen.get_size()
grass = {background.get_at((x, y))[:3] for x in range(680, 736) for y in range(65, 121)}
assert len(grass) >= 4, 'default meadow is still a flat placeholder'
hall = next(building for building in village.buildings if building.name == 'Town Hall')
footprint = village.get_building_rect(hall)
assert footprint == pygame.Rect(100, 150, 50, 50)
assert background.get_at((footprint.centerx, footprint.bottom + 12)) != background.get_at(
    (footprint.right + 22, footprint.bottom + 12)), 'the real entrance has no path'

map_frame = pygame.Surface(background.get_size())
village.render(map_frame)
roof = {map_frame.get_at((x, y))[:3] for x in range(107, 142) for y in range(153, 170)}
wall = {map_frame.get_at((x, y))[:3] for x in range(107, 142) for y in range(181, 194)}
assert len(roof) >= 3 and len(wall) >= 3 and roof != wall, 'building is a solid box'
assert village.is_building(footprint.center) is hall
""")

    def test_villager_sprite_moves_with_live_position_and_can_be_selected(self):
        self.run_world("""
import pygame
village = controller.map_controller
beta.position.update(340, 321)
beta.color = (190, 110, 80)
gamma.position.update(540, 266)
gamma.color = (105, 140, 195)
emma.position.update(720, 500)
first = pygame.Surface(village.map_image.get_size())
village.render(first)
assert tuple(beta.position) == (340, 321) and not beta.path
assert first.get_at((340, 305)) != village.map_image.get_at((340, 305)), 'no torso above foot'
assert first.get_at((340, 305)) != first.get_at((540, 250)), 'outfits look identical'
assert village.is_character((340, 321)) == beta.uuid
assert village.is_character((340, 305)) == beta.uuid, 'visible torso cannot be clicked'

beta.position.update(340, 484)
after = pygame.Surface(first.get_size())
village.render(after)
assert after.get_at((340, 305)) == village.map_image.get_at((340, 305)), 'stale sprite'
assert after.get_at((340, 468)) == first.get_at((340, 305)), 'sprite did not follow movement'
assert village.is_character((340, 484)) == beta.uuid
assert village.is_character((340, 305)) is None
pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(340, 468)))
controller.handle_events()
assert village.selected_character is beta and tuple(beta.position) == (340, 484)

# The existing Pause control takes precedence over the visible sprite.
gamma.position.update(40, 166)
assert village.is_character((40, 150)) == gamma.uuid
pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(40, 150)))
controller.handle_events()
assert controller.paused and village.selected_character is beta
""")

    def test_explicit_map_image_keeps_its_own_terrain(self):
        self.run_python("""
from pathlib import Path
import tempfile
import pygame
from tiny_map_controller import MapController
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / 'custom.png'
    image = pygame.Surface((81, 83))
    image.fill((18, 42, 70))
    pygame.image.save(image, path)
    map_controller = MapController(str(path), {'width': 81, 'height': 83, 'buildings': []})
    surface = pygame.Surface((81, 83))
    map_controller.render(surface)
    assert surface.get_at((40, 40))[:3] == (18, 42, 70)
    assert map_controller.map_image.get_size() == (81, 83)
""")

    def test_event_toast_is_drawn_on_the_same_opaque_ground_over_any_art(self):
        self.run_world("""
import pygame
panel = controller.ui_panels['event_notifications']
assert controller.add_event_notification('Gamma completed: Take Shelter', 'normal') is not False
frames = [pygame.Surface(controller.screen.get_size()) for _ in range(2)]
frames[0].fill((16, 16, 16))
frames[1].fill((234, 227, 184))
for frame in frames:
    assert panel.render(frame, controller, controller.ui_fonts) > 0
x, y = panel.position
card = pygame.Rect(x + 1, y + 1, 160, 26)
assert pygame.image.tobytes(frames[0].subsurface(card), 'RGB') == pygame.image.tobytes(
    frames[1].subsurface(card), 'RGB'), 'event feedback still floats on the terrain'
""")
