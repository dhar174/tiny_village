"""Observable art and interaction contracts for the stock Pygame map."""

from tests.test_graph_initialization import FreshPythonTestCase
from tests.test_tiny_gameplay_controller_event_processing import TestEventActorExecution


class TestPixelVillage(FreshPythonTestCase):
    def run_world(self, source):
        TestEventActorExecution.run_village(self, source, visual=True)

    def test_default_map_has_textured_ground_connected_to_real_buildings(self):
        self.run_world("""
from collections import deque
import pygame
village = controller.map_controller
background = village.map_image
assert background.get_size() == controller.screen.get_size()
grass = {background.get_at((x, y))[:3] for x in range(680, 736) for y in range(65, 121)}
assert len(grass) >= 4, 'default meadow is still a flat placeholder'
buildings = {building.name: building for building in village.buildings}
hall = buildings['Town Hall']
footprint = village.get_building_rect(hall)
assert footprint == pygame.Rect(100, 150, 50, 50)
assert village.get_building_rect(buildings['Farm']) == pygame.Rect(400, 350, 60, 40)
# Follow only the sand palette outside the lots, not two arbitrary grass shades.
sand = {(157, 136, 86), (189, 165, 108), (203, 181, 130), (179, 155, 105)}
paths = background.copy()
for building in buildings.values():
    paths.fill((0, 0, 0), village.get_building_rect(building))
hall_front, farm_front = (125, 212), (430, 398)
assert paths.get_at(hall_front)[:3] in sand, 'Town Hall door has no painted path'
assert paths.get_at(farm_front)[:3] in sand, 'Farm doorstep has no painted path'
pending, visited = deque([farm_front]), {farm_front}
bounds = paths.get_rect()
while pending and hall_front not in visited:
    x, y = pending.popleft()
    for point in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
        if (point not in visited and bounds.collidepoint(point)
                and paths.get_at(point)[:3] in sand):
            visited.add(point)
            pending.append(point)
assert hall_front in visited, 'Farm path does not reach the road outside buildings'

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

    def test_overlapping_villagers_select_the_sprite_that_paints_the_clicked_pixel(self):
        self.run_world("""
import pygame
village = controller.map_controller
emma.position.update(720, 480)
for top, behind, foot_top, foot_behind, click in (
    (beta, gamma, (340, 321), (340, 305), (340, 305)),
    (gamma, beta, (340, 320), (340, 300), (340, 294)),
):
    behind.position.update(foot_behind)
    top.position.update(600, 500)
    frame = pygame.Surface(village.map_image.get_size())
    village.render(frame)
    without_top = frame.get_at(click)
    top.position.update(foot_top)
    village.render(frame)
    assert frame.get_at(click) != without_top, 'fixture does not hit the painted sprite'
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=click))
    controller.handle_events()
    assert village.selected_character is top, 'ground radius stole the visible sprite click'
    village.hide_ui_elements()

beta.position.update(340, 321)
gamma.position.update(540, 270)
assert village.is_character((340, 327)) == beta.uuid, 'empty ground lost its foot-radius fallback'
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

    def test_long_major_event_stays_in_its_lane_and_marks_overflow(self):
        self.run_world("""
import pygame
panel = controller.ui_panels['event_notifications']
controller.render()
controller.notify_major_event('Unexpected rain',
    'A delivery reached the market. The crew will wait for the paths to dry before opening. ' * 5)

class RecordingFont:
    def __init__(self, font):
        self.font = font
        self.lines = []
    def __getattr__(self, attr):
        return getattr(self.font, attr)
    def render(self, text, *args):
        self.lines.append(text)
        return self.font.render(text, *args)

x, y = panel.position
for width, height in ((800, 600), (1024, 768), (1280, 720)):
    frame = pygame.Surface((width, height))
    frame.fill((196, 210, 180))
    frame.blit(controller.screen, (0, 0))
    left = pygame.Rect(0, 0, x, 160)
    before = pygame.image.tobytes(frame.subsurface(left), 'RGB')
    spy = RecordingFont(controller.ui_fonts['small'])
    rendered_height = panel.render(frame, controller, {'small': spy})
    assert pygame.image.tobytes(frame.subsurface(left), 'RGB') == before, 'event card covered status'
    assert len(spy.lines) == 3 and spy.lines[1].startswith('• Unexpected rain:')
    assert spy.lines[2].endswith('…'), 'clipped detail lacked a continuation marker'
    assert all(spy.size(line)[0] <= width - x - 16 for line in spy.lines)
    assert rendered_height <= 12 + 3 * (spy.get_linesize() + 2), 'card height is not bounded'
""")

    def test_event_priority_colors_contrast_with_the_drawn_backplate(self):
        self.run_world("""
import pygame
panel = controller.ui_panels['event_notifications']
frame = pygame.Surface(controller.screen.get_size())
controller.add_event_notification('Contrast check', 'normal')
panel.render(frame, controller, controller.ui_fonts)
x, y = panel.position
backing = frame.get_at((x + 1, y + 1))[:3]

def luminance(color):
    rgb = [channel / 255 for channel in color]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return sum(channel * weight for channel, weight in zip(linear, (0.2126, 0.7152, 0.0722)))

for priority in ('high', 'low', 'normal', 'medium'):
    fg, bg = sorted((luminance(panel._get_priority_color(priority)), luminance(backing)))
    ratio = (bg + 0.05) / (fg + 0.05)
    assert ratio >= 4.5, (priority, ratio)
""")
