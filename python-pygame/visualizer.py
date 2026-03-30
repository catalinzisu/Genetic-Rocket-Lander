from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import pygame


SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 800
WORLD_SCALE = 2.0
FPS = 60

SKY_TOP_COLOR = (8, 12, 26)
SKY_BOTTOM_COLOR = (25, 18, 42)
NEBULA_TINTS = [(60, 90, 150), (98, 54, 132), (42, 82, 118)]

ROCKET_BODY_COLOR = (230, 236, 245)
ROCKET_ACCENT_COLOR = (248, 88, 74)
ROCKET_SHADOW_COLOR = (120, 135, 160)

MOON_SURFACE_COLOR = (78, 74, 68)
MOON_RIM_COLOR = (138, 132, 122)
CRATER_DARK_COLOR = (58, 54, 50)
CRATER_LIGHT_COLOR = (120, 114, 104)
MOON_LAYER_COLORS = [(86, 82, 74), (74, 70, 64), (64, 61, 57)]

TARGET_COLOR = (80, 220, 120)
HUD_COLOR = (225, 235, 245)
HUD_PANEL_COLOR = (0, 0, 0, 130)
TRAIL_COLOR = (125, 206, 255, 140)
TRAIL_FULL_COLOR = (96, 180, 255, 75)

EARTH_BASE_COLOR = (42, 90, 170)
EARTH_OCEAN_DEEP = (28, 62, 122)
EARTH_CLOUD_COLOR = (230, 240, 255)

LIDAR_RELATIVE_ANGLES = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]

GROUND_WORLD_Y = 0.0
LANDING_TARGET_WORLD_X = 0.0
EARTH_MOON_DISTANCE_KM = 384400.0

CAMERA_TOP_MARGIN = 64
CAMERA_BOTTOM_MARGIN = 88
CAMERA_MIN_SCALE = 0.01
CAMERA_MAX_SCALE = 4.6
CAMERA_FLOOR_WORLD_Y = -20.0
START_ALTITUDE_HINT = 500.0
LUNAR_SURFACE_HALF_WIDTH = 9600.0
LUNAR_SURFACE_DEPTH = 840.0


@dataclass(frozen=True)
class Star:
    x: int
    y: int
    radius: float
    twinkle_phase: float
    twinkle_speed: float


@dataclass(frozen=True)
class Nebula:
    x: int
    y: int
    radius: int
    color: tuple[int, int, int]
    alpha: int


@dataclass(frozen=True)
class Crater:
    x: int
    y: int
    radius: int
    depth: int


@dataclass(frozen=True)
class AsteroidStyle:
    radial_multipliers: tuple[float, ...]
    ridge_pairs: tuple[tuple[int, int], ...]
    base_color: tuple[int, int, int]
    shadow_color: tuple[int, int, int]
    highlight_color: tuple[int, int, int]


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    color: tuple[int, int, int]


@dataclass
class CameraState:
    scale: float
    origin_x: float
    origin_y: float
    initialized: bool = False


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(start: tuple[int, int, int], end: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return (
        int(round(lerp(start[0], end[0], t))),
        int(round(lerp(start[1], end[1], t))),
        int(round(lerp(start[2], end[2], t))),
    )


def normalize_thrust(raw_thrust: float) -> float:
    if raw_thrust <= 1.0:
        return clamp(raw_thrust, 0.0, 1.0)
    return clamp(raw_thrust / 100.0, 0.0, 1.0)


def normalize_signed_angle_rad(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def world_to_screen(x: float, y: float, camera: CameraState) -> tuple[int, int]:
    sx = camera.origin_x + x * camera.scale
    sy = camera.origin_y - y * camera.scale
    return int(round(sx)), int(round(sy))


def resolve_telemetry_path() -> Path:
    base_dir = Path(__file__).resolve().parent
    parent_dir = base_dir.parent
    candidates = [
        parent_dir / "best_flight.json",
        parent_dir / "best_flights" / "best_flight.json",
        parent_dir / "cpp-physics" / "best_flight.json",
        parent_dir / "cpp-physics" / "best_flights" / "best_flight.json",
        base_dir / "best_flight.json",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Return preferred path in parent so the error message indicates where output is expected.
    return candidates[0]


def load_frames(telemetry_path: Path) -> list[dict[str, Any]]:
    if not telemetry_path.exists():
        base_dir = Path(__file__).resolve().parent
        parent_dir = base_dir.parent
        searched = [
            parent_dir / "best_flight.json",
            parent_dir / "best_flights" / "best_flight.json",
            parent_dir / "cpp-physics" / "best_flight.json",
            parent_dir / "cpp-physics" / "best_flights" / "best_flight.json",
            base_dir / "best_flight.json",
        ]
        searched_text = ", ".join(str(path) for path in searched)
        raise FileNotFoundError(
            f"Telemetry file not found: {telemetry_path}. "
            f"Searched: {searched_text}."
        )

    try:
        raw_data = json.loads(telemetry_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in telemetry file: {telemetry_path}") from exc

    if not isinstance(raw_data, list) or not raw_data:
        raise ValueError("Telemetry must be a non-empty JSON list of frames.")

    return raw_data


def build_trail_points(frames: list[dict[str, Any]]) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for frame in frames:
        rocket = frame.get("rocket", {})
        points.append((float(rocket.get("x", 0.0)), float(rocket.get("y", 0.0))))
    return points


def update_camera(camera: CameraState, rocket_x: float, rocket_y: float) -> None:
    desired_top_world = max(START_ALTITUDE_HINT + 20.0, rocket_y + 90.0)
    desired_bottom_world = CAMERA_FLOOR_WORLD_Y
    visible_height = desired_top_world - desired_bottom_world

    usable_screen_height = SCREEN_HEIGHT - CAMERA_TOP_MARGIN - CAMERA_BOTTOM_MARGIN
    target_scale = clamp(usable_screen_height / max(1.0, visible_height), CAMERA_MIN_SCALE, CAMERA_MAX_SCALE)

    descent_progress = clamp(1.0 - rocket_y / max(1.0, START_ALTITUDE_HINT), 0.0, 1.0)
    x_follow = 0.15 + 0.55 * descent_progress
    target_center_x_world = lerp(LANDING_TARGET_WORLD_X, rocket_x, x_follow)

    target_origin_x = (SCREEN_WIDTH / 2.0) - target_center_x_world * target_scale
    target_origin_y = (SCREEN_HEIGHT - CAMERA_BOTTOM_MARGIN) + desired_bottom_world * target_scale

    if not camera.initialized:
        camera.scale = target_scale
        camera.origin_x = target_origin_x
        camera.origin_y = target_origin_y
        camera.initialized = True
        return

    smoothing = 0.12
    camera.scale = lerp(camera.scale, target_scale, smoothing)
    camera.origin_x = lerp(camera.origin_x, target_origin_x, smoothing)
    camera.origin_y = lerp(camera.origin_y, target_origin_y, smoothing)


def build_stars(count: int, rng: random.Random) -> list[Star]:
    stars: list[Star] = []
    max_star_y = SCREEN_HEIGHT - 120
    for _ in range(count):
        stars.append(
            Star(
                x=rng.randint(0, SCREEN_WIDTH - 1),
                y=rng.randint(0, max_star_y),
                radius=rng.uniform(0.8, 2.1),
                twinkle_phase=rng.uniform(0.0, math.tau),
                twinkle_speed=rng.uniform(0.8, 2.6),
            )
        )
    return stars


def build_nebulae(count: int, rng: random.Random) -> list[Nebula]:
    nebulae: list[Nebula] = []
    for _ in range(count):
        nebulae.append(
            Nebula(
                x=rng.randint(40, SCREEN_WIDTH - 40),
                y=rng.randint(30, SCREEN_HEIGHT - 220),
                radius=rng.randint(90, 180),
                color=rng.choice(NEBULA_TINTS),
                alpha=rng.randint(18, 36),
            )
        )
    return nebulae


def draw_background(surface: pygame.Surface, stars: list[Star], nebulae: list[Nebula], time_sec: float) -> None:
    for y in range(SCREEN_HEIGHT):
        t = y / max(1, SCREEN_HEIGHT - 1)
        pygame.draw.line(surface, lerp_color(SKY_TOP_COLOR, SKY_BOTTOM_COLOR, t), (0, y), (SCREEN_WIDTH, y))

    for nebula in nebulae:
        size = nebula.radius * 2
        layer = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(layer, (*nebula.color, nebula.alpha), (nebula.radius, nebula.radius), nebula.radius)
        surface.blit(layer, (nebula.x - nebula.radius, nebula.y - nebula.radius))

    for star in stars:
        twinkle = 0.55 + 0.45 * math.sin(time_sec * star.twinkle_speed + star.twinkle_phase)
        intensity = int(round(165 + 90 * twinkle))
        blue_shift = int(round(8 + 22 * twinkle))
        radius = max(1, int(round(star.radius * (0.75 + 0.7 * twinkle))))
        pygame.draw.circle(
            surface,
            (intensity, intensity, min(255, intensity + blue_shift)),
            (star.x, star.y),
            radius,
        )


def draw_earth_background(surface: pygame.Surface, time_sec: float) -> None:
    center = (170, 150)
    radius = 108

    glow_layer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    for ring in range(4):
        alpha = 22 - ring * 4
        pygame.draw.circle(glow_layer, (110, 180, 255, alpha), center, radius + 24 + ring * 12)
    surface.blit(glow_layer, (0, 0))

    planet_layer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    pygame.draw.circle(planet_layer, EARTH_OCEAN_DEEP, center, radius)

    for band in range(9):
        t = band / 8
        shade = lerp_color(EARTH_OCEAN_DEEP, EARTH_BASE_COLOR, t)
        band_radius = int(round(radius * (1.0 - t * 0.1)))
        pygame.draw.circle(planet_layer, shade, (center[0] - int(12 * t), center[1] - int(8 * t)), band_radius)

    continents = [
        [(-48, -18), (-22, -34), (6, -20), (-10, 6), (-38, 2)],
        [(-8, 20), (26, 8), (40, 32), (18, 50), (-12, 44)],
        [(30, -46), (55, -32), (70, -5), (40, -6), (22, -28)],
    ]
    continent_colors = [(62, 144, 98), (78, 164, 112), (54, 130, 90)]
    for points, color in zip(continents, continent_colors):
        pygame.draw.polygon(
            planet_layer,
            color,
            [(center[0] + px, center[1] + py) for px, py in points],
        )

    cloud_layer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    drift = math.sin(time_sec * 0.25) * 5.0
    cloud_specs = [
        (center[0] - 38 + int(drift), center[1] - 46, 56, 16),
        (center[0] + 24 + int(drift * 0.7), center[1] + 8, 60, 18),
        (center[0] - 8 + int(drift * 1.2), center[1] + 42, 52, 14),
    ]
    for cx, cy, w, h in cloud_specs:
        pygame.draw.ellipse(cloud_layer, (*EARTH_CLOUD_COLOR, 95), pygame.Rect(cx - w // 2, cy - h // 2, w, h))

    shadow_rect = pygame.Rect(center[0] - radius - 2, center[1] - radius - 2, radius * 2 + 4, radius * 2 + 4)
    pygame.draw.arc(planet_layer, (210, 235, 255), shadow_rect, math.pi * 1.12, math.pi * 1.85, 3)
    pygame.draw.circle(planet_layer, (180, 218, 255), center, radius, 2)

    surface.blit(planet_layer, (0, 0))
    surface.blit(cloud_layer, (0, 0))


def draw_earth_moon_scale(
    surface: pygame.Surface,
    font: pygame.font.Font,
    altitude_m: float,
    mission_max_altitude_m: float,
) -> None:
    x = 46
    top = 44
    bottom = SCREEN_HEIGHT - 120
    height = bottom - top

    panel = pygame.Surface((90, height + 42), pygame.SRCALPHA)
    panel.fill((8, 12, 18, 120))
    surface.blit(panel, (x - 24, top - 20))

    pygame.draw.line(surface, (168, 206, 255), (x, top), (x, bottom), 2)
    tick_values_km = [384400, 300000, 200000, 100000, 50000, 0]
    for km in tick_values_km:
        t = clamp(km / EARTH_MOON_DISTANCE_KM, 0.0, 1.0)
        y = top + int(round((1.0 - t) * height))
        pygame.draw.line(surface, (168, 206, 255), (x - 6, y), (x + 10, y), 2)
        label = font.render(f"{km:,} km", True, (210, 232, 255))
        surface.blit(label, (x + 14, y - 8))

    km_per_meter = EARTH_MOON_DISTANCE_KM / max(1.0, mission_max_altitude_m)
    virtual_km = clamp(altitude_m, 0.0, mission_max_altitude_m) * km_per_meter
    alt_t = clamp(virtual_km / EARTH_MOON_DISTANCE_KM, 0.0, 1.0)
    marker_y = top + int(round((1.0 - alt_t) * height))
    pygame.draw.circle(surface, (250, 200, 90), (x, marker_y), 6)

    earth_label = font.render("Earth", True, (178, 214, 255))
    moon_label = font.render("Moon", True, (218, 220, 200))
    dist_label = font.render("Earth-Moon", True, (198, 220, 255))
    km_label = font.render(f"Now: {virtual_km:,.0f} km", True, (250, 226, 164))

    surface.blit(earth_label, (x - 16, top - 26))
    surface.blit(moon_label, (x - 14, bottom + 8))
    surface.blit(dist_label, (x + 16, top - 42))
    surface.blit(km_label, (x + 16, bottom + 30))


def sample_surface_y(surface_points: list[tuple[float, float]], x: float) -> float:
    for index in range(len(surface_points) - 1):
        x0, y0 = surface_points[index]
        x1, y1 = surface_points[index + 1]
        if x0 <= x <= x1 and x1 > x0:
            t = (x - x0) / (x1 - x0)
            return lerp(y0, y1, t)
    return GROUND_WORLD_Y - 15.0


def build_surface_profile(
    rng: random.Random,
    left_world: float = -LUNAR_SURFACE_HALF_WIDTH,
    right_world: float = LUNAR_SURFACE_HALF_WIDTH,
    samples: int = 480,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for index in range(samples + 1):
        x = lerp(left_world, right_world, index / samples)
        distance = abs(x - LANDING_TARGET_WORLD_X)
        flat_factor = clamp(distance / 240.0, 0.0, 1.0)
        offset = rng.uniform(-16.0, 16.0) * flat_factor
        y = GROUND_WORLD_Y - 14.0 + offset
        points.append((x, y))

    for index, (x, _) in enumerate(points):
        if abs(x - LANDING_TARGET_WORLD_X) < 100.0:
            points[index] = (x, GROUND_WORLD_Y - 8.0)

    points[0] = (left_world, points[0][1] - 8.0)
    points[-1] = (right_world, points[-1][1] - 8.0)
    return points


def build_craters(rng: random.Random, surface_points: list[tuple[float, float]], count: int) -> list[Crater]:
    craters: list[Crater] = []
    left_world = int(surface_points[0][0])
    right_world = int(surface_points[-1][0])
    for _ in range(count):
        x = rng.randint(left_world + 30, right_world - 30)
        surface_y = sample_surface_y(surface_points, x)
        y = int(round(surface_y - rng.uniform(12.0, 26.0)))
        radius = rng.randint(9, 26)
        depth = rng.randint(2, 7)
        craters.append(Crater(x=x, y=y, radius=radius, depth=depth))
    return craters


def draw_lunar_surface(
    surface: pygame.Surface,
    camera: CameraState,
    surface_points: list[tuple[float, float]],
    craters: list[Crater],
) -> None:
    polygon_points = [world_to_screen(surface_points[0][0], CAMERA_FLOOR_WORLD_Y - LUNAR_SURFACE_DEPTH, camera)]
    polygon_points.extend(world_to_screen(x, y, camera) for x, y in surface_points)
    polygon_points.append(world_to_screen(surface_points[-1][0], CAMERA_FLOOR_WORLD_Y - LUNAR_SURFACE_DEPTH, camera))

    pygame.draw.polygon(surface, MOON_SURFACE_COLOR, polygon_points)

    # Layered gray bands to create a textured regolith look without a hard y=0 line.
    for layer_index, color in enumerate(MOON_LAYER_COLORS):
        layer_depth = 30.0 + layer_index * 18.0
        layer_points = [world_to_screen(surface_points[0][0], CAMERA_FLOOR_WORLD_Y - layer_depth, camera)]
        layer_points.extend(world_to_screen(x, y - 2.0 - layer_index * 2.0, camera) for x, y in surface_points)
        layer_points.append(world_to_screen(surface_points[-1][0], CAMERA_FLOOR_WORLD_Y - layer_depth, camera))
        pygame.draw.polygon(surface, color, layer_points)

    pygame.draw.lines(surface, MOON_RIM_COLOR, False, [world_to_screen(x, y, camera) for x, y in surface_points], 3)

    crater_layer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    for crater in craters:
        cx, cy = world_to_screen(float(crater.x), float(crater.y), camera)
        radius_px = max(3, int(round(crater.radius * camera.scale * 0.5)))

        base_rect = pygame.Rect(cx - radius_px - 2, cy - radius_px // 2 - 1, radius_px * 2 + 4, max(6, radius_px + 1))
        pygame.draw.ellipse(crater_layer, (*CRATER_LIGHT_COLOR, 55), base_rect)

        shadow_rect = pygame.Rect(cx - radius_px, cy - radius_px // 2, radius_px * 2, max(5, radius_px))
        pygame.draw.ellipse(crater_layer, (*CRATER_DARK_COLOR, 120), shadow_rect)

        inner_rect = shadow_rect.inflate(-crater.depth * 2, -crater.depth)
        pygame.draw.ellipse(crater_layer, (*CRATER_LIGHT_COLOR, 90), inner_rect, 1)
        highlight_rect = shadow_rect.inflate(-crater.depth * 4, -crater.depth * 2)
        pygame.draw.arc(crater_layer, (*CRATER_LIGHT_COLOR, 140), highlight_rect, math.pi, math.tau, 1)

        dark_core = shadow_rect.inflate(-crater.depth * 5, -crater.depth * 2)
        pygame.draw.ellipse(crater_layer, (*CRATER_DARK_COLOR, 150), dark_core)

    surface.blit(crater_layer, (0, 0))


def draw_target(surface: pygame.Surface, camera: CameraState) -> None:
    center = world_to_screen(LANDING_TARGET_WORLD_X, GROUND_WORLD_Y, camera)
    scale_factor = clamp(camera.scale / 2.0, 0.65, 1.8)

    cross_w = int(round(34 * scale_factor))
    cross_h = int(round(24 * scale_factor))
    bar_w = int(round(104 * scale_factor))
    bar_h = max(2, int(round(8 * scale_factor)))

    pygame.draw.line(surface, TARGET_COLOR, (center[0] - cross_w, center[1]), (center[0] + cross_w, center[1]), 2)
    pygame.draw.line(surface, TARGET_COLOR, (center[0], center[1] - cross_h), (center[0], center[1] + cross_h // 2), 2)
    pygame.draw.rect(
        surface,
        TARGET_COLOR,
        pygame.Rect(center[0] - bar_w // 2, center[1] + int(round(10 * scale_factor)), bar_w, bar_h),
        1,
    )


def draw_flight_trail(
    surface: pygame.Surface,
    camera: CameraState,
    trail_points: list[tuple[float, float]],
    frame_index: int,
) -> None:
    if len(trail_points) < 2:
        return

    full_screen_points = [world_to_screen(x, y, camera) for x, y in trail_points]
    if len(full_screen_points) < 2:
        return

    upto = min(frame_index + 1, len(trail_points))
    seen_screen_points = [world_to_screen(x, y, camera) for x, y in trail_points[:upto]]

    layer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    pygame.draw.lines(layer, TRAIL_FULL_COLOR, False, full_screen_points, 1)
    if len(seen_screen_points) >= 2:
        pygame.draw.lines(layer, TRAIL_COLOR, False, seen_screen_points, 2)
    surface.blit(layer, (0, 0))


def create_asteroid_style(seed: int) -> AsteroidStyle:
    rng = random.Random(seed)
    vertex_count = rng.randint(8, 13)
    radial_multipliers = tuple(rng.uniform(0.72, 1.2) for _ in range(vertex_count))

    ridge_pairs: list[tuple[int, int]] = []
    for _ in range(4):
        first = rng.randrange(vertex_count)
        second = rng.randrange(vertex_count)
        ridge_pairs.append((first, second))

    tone = rng.randint(98, 150)
    base = (tone, max(58, tone - 12), max(52, tone - 18))
    shadow = (max(36, tone - 50), max(30, tone - 56), max(24, tone - 58))
    highlight = (min(215, tone + 48), min(210, tone + 38), min(206, tone + 30))

    return AsteroidStyle(
        radial_multipliers=radial_multipliers,
        ridge_pairs=tuple(ridge_pairs),
        base_color=base,
        shadow_color=shadow,
        highlight_color=highlight,
    )


def parse_color_triplet(value: Any) -> tuple[int, int, int] | None:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            return (
                int(clamp(float(value[0]), 0.0, 255.0)),
                int(clamp(float(value[1]), 0.0, 255.0)),
                int(clamp(float(value[2]), 0.0, 255.0)),
            )
        except (TypeError, ValueError):
            return None
    return None


def asteroid_style_key(asteroid: dict[str, Any], index: int) -> str:
    for key in ("id", "asteroid_id", "uid", "name"):
        if key in asteroid:
            return f"{key}:{asteroid[key]}"
    if "seed" in asteroid:
        return f"seed:{asteroid['seed']}"
    return f"index:{index}"


def asteroid_seed_from_data(asteroid: dict[str, Any], style_key: str) -> int:
    raw_seed = asteroid.get("seed", asteroid.get("style_seed"))
    if isinstance(raw_seed, (int, float)):
        return int(raw_seed)

    digest = hashlib.blake2s(style_key.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def get_asteroid_style(style_key: str, asteroid: dict[str, Any], styles: dict[str, AsteroidStyle]) -> AsteroidStyle:
    style = styles.get(style_key)
    if style is None:
        style = create_asteroid_style(asteroid_seed_from_data(asteroid, style_key))

        radial_multipliers = asteroid.get("radial_multipliers")
        if isinstance(radial_multipliers, list) and len(radial_multipliers) >= 3:
            parsed_multipliers: list[float] = []
            for multiplier in radial_multipliers:
                try:
                    parsed_multipliers.append(clamp(float(multiplier), 0.45, 1.6))
                except (TypeError, ValueError):
                    parsed_multipliers = []
                    break
            if parsed_multipliers:
                style = AsteroidStyle(
                    radial_multipliers=tuple(parsed_multipliers),
                    ridge_pairs=style.ridge_pairs,
                    base_color=style.base_color,
                    shadow_color=style.shadow_color,
                    highlight_color=style.highlight_color,
                )

        base_color = parse_color_triplet(asteroid.get("base_color"))
        shadow_color = parse_color_triplet(asteroid.get("shadow_color"))
        highlight_color = parse_color_triplet(asteroid.get("highlight_color"))
        shared_color = parse_color_triplet(asteroid.get("color"))

        style = AsteroidStyle(
            radial_multipliers=style.radial_multipliers,
            ridge_pairs=style.ridge_pairs,
            base_color=base_color or shared_color or style.base_color,
            shadow_color=shadow_color or style.shadow_color,
            highlight_color=highlight_color or style.highlight_color,
        )

        styles[style_key] = style
    return style


def draw_asteroids(
    surface: pygame.Surface,
    camera: CameraState,
    asteroids: list[dict[str, Any]],
    styles: dict[str, AsteroidStyle],
    time_sec: float,
) -> None:
    for index, asteroid in enumerate(asteroids):
        x = float(asteroid.get("x", 0.0))
        y = float(asteroid.get("y", 0.0))
        radius_world = float(asteroid.get("radius", 0.0))
        if radius_world <= 0.0:
            continue

        style_key = asteroid_style_key(asteroid, index)
        style = get_asteroid_style(style_key, asteroid, styles)
        radius_px = max(2, int(round(radius_world * camera.scale)))
        center_x, center_y = world_to_screen(x, y, camera)

        points: list[tuple[int, int]] = []
        spin = time_sec * (0.12 + 0.04 * (index % 5))
        vertex_count = len(style.radial_multipliers)
        for vertex_index, multiplier in enumerate(style.radial_multipliers):
            angle = (math.tau * vertex_index / vertex_count) + spin
            px = int(round(center_x + math.cos(angle) * radius_px * multiplier))
            py = int(round(center_y + math.sin(angle) * radius_px * multiplier))
            points.append((px, py))

        shadow_points = [(px + 2, py + 2) for px, py in points]
        pygame.draw.polygon(surface, style.shadow_color, shadow_points)
        pygame.draw.polygon(surface, style.base_color, points)
        pygame.draw.polygon(surface, style.highlight_color, points, 2)

        for first, second in style.ridge_pairs:
            if first != second:
                pygame.draw.line(surface, style.highlight_color, points[first], points[second], 1)


def rocket_vectors(angle: float) -> tuple[tuple[float, float], tuple[float, float]]:
    # Forward is aligned with angle=0 pointing upward in world coordinates.
    forward_x = math.sin(angle)
    forward_y = math.cos(angle)
    right_x = forward_y
    right_y = -forward_x
    return (forward_x, forward_y), (right_x, right_y)


def rocket_point(
    x: float,
    y: float,
    forward: tuple[float, float],
    right: tuple[float, float],
    along: float,
    side: float,
) -> tuple[float, float]:
    return (
        x + forward[0] * along + right[0] * side,
        y + forward[1] * along + right[1] * side,
    )


def draw_lidar(
    surface: pygame.Surface,
    camera: CameraState,
    rocket_x: float,
    rocket_y: float,
    rocket_angle: float,
    lidar_distances: list[float],
) -> None:
    for ray_index, relative_angle in enumerate(LIDAR_RELATIVE_ANGLES):
        distance = lidar_distances[ray_index] if ray_index < len(lidar_distances) else 110.0
        distance = max(0.0, float(distance))

        ray_angle = rocket_angle + float(relative_angle)
        ray_dx = math.sin(ray_angle)
        ray_dy = math.cos(ray_angle)

        end_x = rocket_x + ray_dx * distance
        end_y = rocket_y + ray_dy * distance

        ray_blend = ray_index / max(1, len(LIDAR_RELATIVE_ANGLES) - 1)
        ray_color = (
            int(round(lerp(245, 145, ray_blend))),
            int(round(lerp(58, 38, ray_blend))),
            int(round(lerp(58, 94, ray_blend))),
        )

        start_pos = world_to_screen(rocket_x, rocket_y, camera)
        end_pos = world_to_screen(end_x, end_y, camera)
        pygame.draw.line(surface, ray_color, start_pos, end_pos, 1)
        pygame.draw.circle(surface, ray_color, end_pos, 2)


def draw_rocket(
    surface: pygame.Surface,
    camera: CameraState,
    rocket: dict[str, Any],
    time_sec: float,
) -> tuple[float, float, float, float, tuple[float, float], tuple[float, float], tuple[float, float]]:
    x = float(rocket.get("x", 0.0))
    y = float(rocket.get("y", 0.0))
    angle = float(rocket.get("angle", 0.0))
    thrust = float(rocket.get("thrust", 0.0))

    (forward_x, forward_y), (right_x, right_y) = rocket_vectors(angle)
    forward = (forward_x, forward_y)
    right = (right_x, right_y)

    body_outline_world = [
        rocket_point(x, y, forward, right, 12.2, 0.0),
        rocket_point(x, y, forward, right, 7.0, -3.8),
        rocket_point(x, y, forward, right, -8.5, -3.2),
        rocket_point(x, y, forward, right, -12.6, -2.0),
        rocket_point(x, y, forward, right, -12.6, 2.0),
        rocket_point(x, y, forward, right, -8.5, 3.2),
        rocket_point(x, y, forward, right, 7.0, 3.8),
    ]
    body_points = [world_to_screen(px, py, camera) for px, py in body_outline_world]

    shadow_points = [
        world_to_screen(
            px + right_x * 0.45 - forward_x * 0.32,
            py + right_y * 0.45 - forward_y * 0.32,
            camera,
        )
        for px, py in body_outline_world
    ]

    pygame.draw.polygon(surface, ROCKET_SHADOW_COLOR, shadow_points)
    pygame.draw.polygon(surface, ROCKET_BODY_COLOR, body_points)
    pygame.draw.polygon(surface, (36, 42, 54), body_points, 2)

    fin_left = [
        rocket_point(x, y, forward, right, -7.8, -3.4),
        rocket_point(x, y, forward, right, -10.6, -8.4),
        rocket_point(x, y, forward, right, -11.8, -2.8),
    ]
    fin_right = [
        rocket_point(x, y, forward, right, -7.8, 3.4),
        rocket_point(x, y, forward, right, -10.6, 8.4),
        rocket_point(x, y, forward, right, -11.8, 2.8),
    ]
    pygame.draw.polygon(surface, (198, 206, 218), [world_to_screen(*point, camera) for point in fin_left])
    pygame.draw.polygon(surface, (198, 206, 218), [world_to_screen(*point, camera) for point in fin_right])

    window_center = rocket_point(x, y, forward, right, 1.8, 0.0)
    pygame.draw.circle(surface, (70, 128, 170), world_to_screen(*window_center, camera), 5)
    pygame.draw.circle(surface, (198, 232, 255), world_to_screen(*window_center, camera), 5, 1)

    left_leg = [
        rocket_point(x, y, forward, right, -8.4, -2.3),
        rocket_point(x, y, forward, right, -11.5, -6.4),
        rocket_point(x, y, forward, right, -12.6, -7.2),
    ]
    right_leg = [
        rocket_point(x, y, forward, right, -8.4, 2.3),
        rocket_point(x, y, forward, right, -11.5, 6.4),
        rocket_point(x, y, forward, right, -12.6, 7.2),
    ]
    pygame.draw.lines(surface, (208, 212, 220), False, [world_to_screen(*point, camera) for point in left_leg], 2)
    pygame.draw.lines(surface, (208, 212, 220), False, [world_to_screen(*point, camera) for point in right_leg], 2)

    engine_left = rocket_point(x, y, forward, right, -12.9, -1.4)
    engine_right = rocket_point(x, y, forward, right, -12.9, 1.4)
    engine_back_left = rocket_point(x, y, forward, right, -14.1, -0.9)
    engine_back_right = rocket_point(x, y, forward, right, -14.1, 0.9)
    engine_polygon = [
        world_to_screen(*engine_left, camera),
        world_to_screen(*engine_right, camera),
        world_to_screen(*engine_back_right, camera),
        world_to_screen(*engine_back_left, camera),
    ]
    pygame.draw.polygon(surface, (58, 64, 72), engine_polygon)

    tip = rocket_point(x, y, forward, right, 12.8, 0.0)
    pygame.draw.circle(surface, ROCKET_ACCENT_COLOR, world_to_screen(*tip, camera), 4)

    thrust_pct = normalize_thrust(thrust)
    exhaust_origin = rocket_point(x, y, forward, right, -14.2, 0.0)
    if thrust_pct > 0.0:
        flicker = 0.82 + 0.2 * math.sin(time_sec * 28.0 + x * 0.15 + y * 0.11)
        flame_len = (7.5 + 26.0 * thrust_pct) * flicker

        outer_tip = rocket_point(x, y, forward, right, -14.2 - flame_len, 0.0)
        outer_left = rocket_point(x, y, forward, right, -14.1, -1.25)
        outer_right = rocket_point(x, y, forward, right, -14.1, 1.25)
        outer = [world_to_screen(*outer_left, camera), world_to_screen(*outer_right, camera), world_to_screen(*outer_tip, camera)]
        pygame.draw.polygon(surface, (255, 134, 26), outer)

        inner_tip = rocket_point(x, y, forward, right, -14.2 - flame_len * 0.62, 0.0)
        inner_left = rocket_point(x, y, forward, right, -14.0, -0.74)
        inner_right = rocket_point(x, y, forward, right, -14.0, 0.74)
        inner = [world_to_screen(*inner_left, camera), world_to_screen(*inner_right, camera), world_to_screen(*inner_tip, camera)]
        pygame.draw.polygon(surface, (255, 228, 98), inner)

    return x, y, angle, thrust_pct, forward, right, exhaust_origin


def spawn_exhaust_particles(
    particles: list[Particle],
    rng: random.Random,
    origin: tuple[float, float],
    forward: tuple[float, float],
    right: tuple[float, float],
    thrust_pct: float,
) -> None:
    if thrust_pct <= 0.0:
        return

    spawn_count = 2 + int(round(10.0 * thrust_pct))
    palette = [(255, 210, 110), (255, 170, 70), (255, 120, 42), (210, 80, 34)]
    for _ in range(spawn_count):
        spread = rng.uniform(-1.4, 1.4)
        speed = rng.uniform(10.0, 26.0) * (0.25 + thrust_pct)
        vx = (-forward[0] * speed) + (right[0] * spread * 2.2) + rng.uniform(-1.1, 1.1)
        vy = (-forward[1] * speed) + (right[1] * spread * 2.2) + rng.uniform(-1.1, 1.1)
        life = rng.uniform(0.22, 0.58)
        particles.append(
            Particle(
                x=origin[0] + right[0] * spread * 0.25,
                y=origin[1] + right[1] * spread * 0.25,
                vx=vx,
                vy=vy,
                life=life,
                max_life=life,
                size=rng.uniform(1.2, 3.8),
                color=rng.choice(palette),
            )
        )

    if len(particles) > 1400:
        del particles[: len(particles) - 1400]


def update_particles(particles: list[Particle], dt: float) -> None:
    index = 0
    while index < len(particles):
        particle = particles[index]
        particle.life -= dt
        if particle.life <= 0.0:
            particles.pop(index)
            continue

        particle.x += particle.vx * dt
        particle.y += particle.vy * dt
        particle.vx *= 0.985
        particle.vy = (particle.vy * 0.982) - (1.6 * dt)
        index += 1


def draw_particles(surface: pygame.Surface, camera: CameraState, particles: list[Particle]) -> None:
    if not particles:
        return

    particle_layer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    for particle in particles:
        ratio = clamp(particle.life / max(0.0001, particle.max_life), 0.0, 1.0)
        alpha = int(round(255 * ratio))
        radius = max(1, int(round(particle.size * (0.45 + 0.65 * ratio))))
        pygame.draw.circle(
            particle_layer,
            (*particle.color, alpha),
            world_to_screen(particle.x, particle.y, camera),
            radius,
        )

    surface.blit(particle_layer, (0, 0))


def calculate_final_impact_stats(frames: list[dict[str, Any]]) -> tuple[float, float]:
    final_rocket = frames[-1].get("rocket", {})
    vx = float(final_rocket.get("vx", 0.0))
    vy = float(final_rocket.get("vy", 0.0))
    angle = float(final_rocket.get("angle", 0.0))

    impact_speed = math.hypot(vx, vy)
    impact_angle_deg = abs(math.degrees(normalize_signed_angle_rad(angle)))
    return impact_speed, impact_angle_deg


def draw_hud(
    surface: pygame.Surface,
    font: pygame.font.Font,
    rocket: dict[str, Any],
    thrust_pct: float,
    frame_index: int,
    total_frames: int,
    paused: bool,
    playback_speed: float,
) -> None:
    vx = float(rocket.get("vx", 0.0))
    vy = float(rocket.get("vy", 0.0))
    altitude = float(rocket.get("y", 0.0))
    speed = math.hypot(vx, vy)
    fuel = float(rocket.get("fuel", 0.0))
    angle = float(rocket.get("angle", 0.0))

    lines = [
        f"Altitude : {altitude:8.2f}",
        f"Velocity : {speed:8.2f}",
        f"Horiz V  : {vx:8.2f}",
        f"Vert V   : {vy:8.2f}",
        f"Angle    : {math.degrees(angle):8.2f} deg",
        f"Fuel     : {fuel:8.2f}",
        f"Thrust   : {thrust_pct * 100.0:7.2f}%",
        f"Playback : {playback_speed:7.2f}x",
        f"Frame    : {frame_index + 1:5d}/{total_frames}",
        f"State    : {'PAUSED' if paused else 'PLAY'}",
        "Controls : Space, R, Left/Right, Up/Down",
    ]

    panel = pygame.Surface((354, 286), pygame.SRCALPHA)
    panel.fill(HUD_PANEL_COLOR)
    surface.blit(panel, (14, 14))

    y_offset = 22
    for line in lines:
        text_surface = font.render(line, True, HUD_COLOR)
        surface.blit(text_surface, (24, y_offset))
        y_offset += 25


def draw_final_stats_overlay(
    surface: pygame.Surface,
    title_font: pygame.font.Font,
    body_font: pygame.font.Font,
    impact_speed: float,
    impact_angle_deg: float,
) -> None:
    panel_w = 420
    panel_h = 170
    panel_x = (SCREEN_WIDTH - panel_w) // 2
    panel_y = 28

    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    panel.fill((8, 12, 18, 190))
    surface.blit(panel, (panel_x, panel_y))

    pygame.draw.rect(surface, (126, 196, 255), pygame.Rect(panel_x, panel_y, panel_w, panel_h), 2)

    title = title_font.render("Simulation Ended", True, (240, 246, 252))
    impact_line = body_font.render(f"Final Impact Velocity : {impact_speed:7.2f} m/s", True, (255, 228, 180))
    angle_line = body_font.render(f"Landing Angle         : {impact_angle_deg:7.2f} deg", True, (220, 240, 255))

    surface.blit(title, (panel_x + 20, panel_y + 18))
    surface.blit(impact_line, (panel_x + 20, panel_y + 72))
    surface.blit(angle_line, (panel_x + 20, panel_y + 106))


def main() -> int:
    telemetry_path = resolve_telemetry_path()

    try:
        frames = load_frames(telemetry_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[visualizer] {exc}", file=sys.stderr)
        return 1

    pygame.init()
    pygame.display.set_caption("Genetic Rocket Lander - Replay")
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("bahnschrift", 19)
    scale_font = pygame.font.SysFont("bahnschrift", 15)
    title_font = pygame.font.SysFont("bahnschrift", 30, bold=True)
    body_font = pygame.font.SysFont("bahnschrift", 24)

    visual_rng = random.Random(20260329)
    stars = build_stars(230, visual_rng)
    nebulae = build_nebulae(7, visual_rng)
    surface_profile = build_surface_profile(random.Random(404))
    craters = build_craters(random.Random(2026), surface_profile, 144)
    asteroid_styles: dict[str, AsteroidStyle] = {}
    particles: list[Particle] = []
    camera = CameraState(scale=WORLD_SCALE, origin_x=SCREEN_WIDTH / 2.0, origin_y=SCREEN_HEIGHT - CAMERA_BOTTOM_MARGIN)
    mission_max_altitude = max(float(frame.get("rocket", {}).get("y", 0.0)) for frame in frames)

    trail_points = build_trail_points(frames)
    impact_speed, impact_angle_deg = calculate_final_impact_stats(frames)

    frame_index = 0
    paused = False
    running = True
    playback_speed = 1.0
    frame_accumulator = 0.0
    simulation_ended = False

    while running:
        dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    frame_index = 0
                    frame_accumulator = 0.0
                    simulation_ended = False
                    paused = False
                    particles.clear()
                elif event.key == pygame.K_RIGHT and paused:
                    frame_index = min(frame_index + 1, len(frames) - 1)
                    simulation_ended = frame_index == len(frames) - 1
                elif event.key == pygame.K_LEFT and paused:
                    frame_index = max(frame_index - 1, 0)
                    simulation_ended = False
                elif event.key == pygame.K_UP:
                    playback_speed = min(4.0, playback_speed + 0.25)
                elif event.key == pygame.K_DOWN:
                    playback_speed = max(0.25, playback_speed - 0.25)

        frame = frames[frame_index]
        rocket = frame.get("rocket", {})
        asteroids = frame.get("asteroids", [])
        lidar = frame.get("lidar", [])
        rocket_x = float(rocket.get("x", 0.0))
        rocket_y = float(rocket.get("y", 0.0))
        time_sec = pygame.time.get_ticks() / 1000.0

        update_camera(camera, rocket_x, rocket_y)

        draw_background(screen, stars, nebulae, time_sec)
        draw_earth_background(screen, time_sec)
        draw_earth_moon_scale(screen, scale_font, rocket_y, mission_max_altitude)
        draw_lunar_surface(screen, camera, surface_profile, craters)
        draw_target(screen, camera)
        draw_flight_trail(screen, camera, trail_points, frame_index)
        draw_asteroids(screen, camera, asteroids, asteroid_styles, time_sec)

        x, y, angle, thrust_pct, forward, right, exhaust_origin = draw_rocket(screen, camera, rocket, time_sec)
        spawn_exhaust_particles(particles, visual_rng, exhaust_origin, forward, right, thrust_pct)
        update_particles(particles, dt)
        draw_particles(screen, camera, particles)
        draw_lidar(screen, camera, x, y, angle, [float(v) for v in lidar[:7]])

        draw_hud(screen, font, rocket, thrust_pct, frame_index, len(frames), paused, playback_speed)
        if simulation_ended:
            draw_final_stats_overlay(screen, title_font, body_font, impact_speed, impact_angle_deg)

        pygame.display.flip()

        if not paused and not simulation_ended:
            frame_accumulator += dt * FPS * playback_speed
            while frame_accumulator >= 1.0:
                if frame_index < len(frames) - 1:
                    frame_index += 1
                else:
                    frame_index = len(frames) - 1
                    simulation_ended = True
                    paused = True
                    frame_accumulator = 0.0
                    break
                frame_accumulator -= 1.0

    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
