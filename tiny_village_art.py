"""Original Meadow & Terracotta pixel art for the live Pygame map.

Adapted from the #747 review stage. Nothing here owns simulation geometry:
the caller supplies the viewport, building footprints and villager positions.
"""

from functools import lru_cache
from random import Random

import pygame


def _double(image, size=None):
    """Whole-pixel 2x scaling, cropping a final pixel for odd footprints."""
    enlarged = pygame.transform.scale(image, (image.get_width() * 2, image.get_height() * 2))
    return enlarged if size is None else enlarged.subsurface((0, 0, *size))


def _painted_door(footprint):
    """Bottom-facing facade anchor, independent of the simulation entrance."""
    return footprint.midbottom


def _road_height_at(road, x):
    for (left, start_y), (right, end_y) in zip(road, road[1:]):
        if left <= x < right:
            return round(start_y + (end_y - start_y) * (x - left) / (right - left))
    return road[-1][1]


def _door_path(footprint, road, width, height):
    x, y = (coord // 2 for coord in _painted_door(footprint))
    road_y = _road_height_at(road, x)
    if y <= road_y:
        return [(x, y), (x, road_y)]

    # Leave the doorstep toward the foreground. If the road is behind the
    # facade, go around the lot rather than hiding the connection beneath it.
    front_y = min(y + 10, height - 1)
    route = [(x, y), (x, front_y)]
    sides = [side for side in (footprint.left // 2 - 10, (footprint.right + 1) // 2 + 10)
             if 8 <= side < width - 8]
    if sides:
        side = min(sides, key=lambda point: abs(x - point))
        route.extend(((side, front_y), (side, _road_height_at(road, side))))
    return route


def meadow(size, footprints):
    """Paint the base once. Paths are art, not walkability or POI metadata."""
    width, height = ((length + 1) // 2 for length in size)
    field = pygame.Surface((width, height))
    field.fill('#6b8e50')
    rng = Random(747)  # Never draw decoration from the gameplay RNG.
    grass = ('#6f9253', '#65884c', '#698b4c', '#789656')
    for y in range(0, height, 8):
        for x in range(0, width, 8):
            if rng.randrange(4) != 0:
                pygame.draw.rect(field, rng.choice(grass), (x, y, 8, 8))
    for _ in range(width * height // 49):
        x, y = rng.randrange(width), rng.randrange(height)
        color = rng.choice(('#577746', '#789b59', '#91aa62', '#c3bd78'))
        pygame.draw.line(field, color, (x, y), (x + rng.randrange(3), y))

    road_y = height * 46 // 100
    road = [(0, road_y + 7), (width // 5, road_y),
            (3 * width // 5, road_y + 5), (width, road_y - 8)]
    routes = [road]
    for footprint in footprints:
        door_x, door_y = _painted_door(footprint)
        if 0 <= door_x < size[0] and 0 <= door_y < size[1]:
            routes.append(_door_path(footprint, road, width, height))
    for color, stroke in (('#9d8856', 16), ('#bda56c', 12), ('#cbb582', 9)):
        for route in routes:
            pygame.draw.lines(field, color, False, route, stroke)

    for _ in range(width * height // 126):
        x, y = rng.randrange(width), rng.randrange(height)
        if field.get_at((x, y))[:3] in ((203, 181, 130), (189, 165, 108)):
            pygame.draw.line(field, '#b39b69', (x, y), (x + 1, y))

    # Scattered edge trees are low contrast and never cover a configured lot.
    for fx, fy in ((.13, .14), (.37, .13), (.73, .22), (.87, .39),
                   (.12, .78), (.31, .87), (.63, .77), (.86, .79)):
        x, y = round(width * fx), round(height * fy)
        if any(rect.inflate(64, 68).collidepoint(2 * x, 2 * y) for rect in footprints):
            continue
        if abs(y - road_y) < 24:
            continue
        pygame.draw.ellipse(field, '#587445', (x - 11, y + 9, 24, 8))
        pygame.draw.rect(field, '#76513a', (x - 2, y + 1, 5, 13))
        pygame.draw.ellipse(field, '#365638', (x - 12, y - 14, 25, 24))
        pygame.draw.ellipse(field, '#4a7043', (x - 11, y - 14, 20, 19))
        pygame.draw.ellipse(field, '#638850', (x - 9, y - 14, 15, 13))
        for dx, dy in ((-5, -10), (1, -11), (-3, -6), (5, -5)):
            pygame.draw.rect(field, '#7d9a56', (x + dx, y + dy, 2, 1))
    return _double(field, size)


@lru_cache(maxsize=64)
def _facade(size, kind):
    w, h = ((length + 1) // 2 for length in size)
    stamp = pygame.Surface((w, h), pygame.SRCALPHA)
    draw = pygame.draw
    stamp.fill('#74573c')
    draw.rect(stamp, '#d9bc8f', (2, 2, w - 4, h - 5))
    draw.rect(stamp, '#a77a50', (2, h - 5, w - 4, 3))
    for x in (2, w - 4):
        draw.rect(stamp, '#916640', (x, h // 2, 2, h // 2 - 2))

    dark, tile, light = {
        'commercial': ('#774939', '#ab704c', '#ca9065'),
        'crafting': ('#504742', '#795b4a', '#a27961'),
        'agricultural': ('#795137', '#a47845', '#c29b5f'),
    }.get(kind, ('#7e4435', '#b86646', '#d08759'))
    eave = (h + 1) // 2
    for y in range(0, eave, 3):
        inset = max(0, 3 - y)
        draw.rect(stamp, dark, (inset, y, w - 2 * inset, min(3, eave - y)))
        for x in range(inset + 1 + (y // 3) % 2, w - inset - 1, 4):
            span = min(3, w - inset - x)
            draw.rect(stamp, tile, (x, y, span, min(2, eave - y)))
            draw.line(stamp, light, (x, y), (x + span - 1, y))
    draw.line(stamp, '#513d30', (0, eave), (w - 1, eave))

    # Doors and contrasting lit windows anchor the same ground footprint.
    door_x, door_y = _painted_door(pygame.Rect((0, 0), size))
    door = door_x // 2 - 2
    draw.rect(stamp, '#50382c', (door, h - 8, 5, 7))
    draw.rect(stamp, '#9d7148', (door + 1, h - 7, 3, 5))
    draw.rect(stamp, '#b4a17a', (door - 1, (door_y - 1) // 2, 7, 1))
    for x in (4, w - 7):
        draw.rect(stamp, '#674938', (x, eave + 2, 3, 4))
        draw.rect(stamp, '#e6ba76', (x + 1, eave + 3, 1, 2))
    if kind == 'commercial':
        for x in range(2, w - 2, 2):
            draw.rect(stamp, '#a55746' if x % 4 else '#e4cba0', (x, eave + 1, 2, 2))
    elif kind == 'crafting':
        draw.rect(stamp, '#b5a091', (w - 6, 0, 4, 4))
    elif kind == 'agricultural':
        draw.line(stamp, '#beb578', (door - 1, h - 4), (door + 5, h - 4))
    return _double(stamp, size)


def paint_building(surface, rect, kind):
    if not rect.colliderect(surface.get_rect()):
        return
    # Large or tiny custom footprints never allocate unbounded sprite surfaces.
    if min(rect.size) < 22 or max(rect.size) > 256:
        pygame.draw.rect(surface, '#ad8258', rect)
        pygame.draw.rect(surface, '#71513a', rect, 2)
        return
    surface.blit(_facade(rect.size, kind if isinstance(kind, str) else ''), rect)


@lru_cache(maxsize=96)
def villager_sprite(color, variant):
    """The #747 silhouette with live colors and a few reusable hair/hat shapes."""
    draw = pygame.draw
    ink = '#383335'
    skin = ('#e3ae83', '#c7926d', '#a97353')[variant]
    hair = ('#784936', '#3f3531', '#604736')[variant]
    outfit = tuple((value + shade) // 2 for value, shade in zip(color, (102, 107, 82)))
    icon = pygame.Surface((14, 23), pygame.SRCALPHA)
    draw.rect(icon, ink, (3, 2, 9, 10))
    draw.rect(icon, skin, (4, 6, 7, 5))
    draw.rect(icon, hair, (4, 3, 7, 3))
    draw.rect(icon, hair, (3, 5, 2, 4))
    if variant == 2:
        draw.rect(icon, '#d7a34e', (3, 1, 9, 3))
        draw.rect(icon, '#bd8840', (1, 4, 13, 2))
    elif variant == 0:
        draw.rect(icon, '#c9df97', (9, 5, 3, 1))
    draw.rect(icon, ink, (8, 7, 1, 1))
    draw.rect(icon, ink, (3, 11, 9, 8))
    draw.rect(icon, outfit, (4, 12, 7, 6))
    draw.rect(icon, skin, (2, 14, 2, 3))
    draw.rect(icon, skin, (11, 14, 2, 3))
    draw.line(icon, '#c5ae87', (5, 16), (10, 16))
    for x in (4, 8):
        draw.rect(icon, '#463b36', (x, 18, 3, 4))
        draw.rect(icon, '#58493c', (x, 21, 4, 1))
    return _double(icon)
