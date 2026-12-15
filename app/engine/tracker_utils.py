"""Helper utilities for tracking colors, trails, displacement, and compass directions."""

from __future__ import annotations

import colorsys
import math
from typing import Iterable, Sequence, Tuple

from app.config import DIRECTION_WINDOW_POINTS, STATIONARY_DISPLACEMENT_THRESHOLD_PX

COMPASS_DIRECTIONS = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")


def get_id_color(track_id: int) -> Tuple[int, int, int]:
    """Return a consistent, visually distinct BGR color for a given track ID."""
    # Golden ratio conjugate spacing distributes hues evenly across IDs.
    hue = (track_id * 0.618033988749895) % 1.0
    saturation = 0.85
    value = 0.95
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    return int(b * 255), int(g * 255), int(r * 255)


def compute_displacement_and_vector(
    p1: Sequence[float], p2: Sequence[float]
) -> Tuple[float, float, float]:
    """Return (dx, dy, euclidean_distance_px) from point p1 to point p2."""
    dx = float(p2[0]) - float(p1[0])
    dy = float(p2[1]) - float(p1[1])
    dist = math.hypot(dx, dy)
    return dx, dy, dist


def vector_to_compass(
    dx: float,
    dy: float,
    threshold_px: float = STATIONARY_DISPLACEMENT_THRESHOLD_PX,
) -> str:
    """Convert an image-space vector (dx, dy) to one of 8 compass directions or 'Stationary'.

    In image coordinates, +x is East (right) and -y is North (up).
    """
    magnitude = math.hypot(dx, dy)
    if magnitude < threshold_px:
        return "Stationary"

    # Negate dy so upward movement (-y) corresponds to +90 degrees (North).
    angle_deg = math.degrees(math.atan2(-dy, dx))
    sector = int(((angle_deg + 22.5) % 360.0) // 45.0)
    return COMPASS_DIRECTIONS[sector]


def compute_recent_direction(
    trail: Sequence[Tuple[int, int]],
    window: int = DIRECTION_WINDOW_POINTS,
    threshold_px: float = STATIONARY_DISPLACEMENT_THRESHOLD_PX,
) -> Tuple[str, Tuple[float, float]]:
    """Compute instantaneous direction label and normalized unit vector from recent trail points."""
    if len(trail) < 2:
        return "Stationary", (0.0, 0.0)

    start_idx = max(0, len(trail) - window)
    dx, dy, dist = compute_displacement_and_vector(trail[start_idx], trail[-1])
    label = vector_to_compass(dx, dy, threshold_px=threshold_px)
    if label == "Stationary" or dist == 0.0:
        return "Stationary", (0.0, 0.0)

    return label, (dx / dist, dy / dist)


def compute_path_length(points: Iterable[Sequence[float]]) -> float:
    """Compute cumulative Euclidean path length in pixels across an ordered sequence of points."""
    iterator = iter(points)
    try:
        prev = next(iterator)
    except StopIteration:
        return 0.0

    total = 0.0
    for curr in iterator:
        _, _, step_dist = compute_displacement_and_vector(prev, curr)
        total += step_dist
        prev = curr
    return total
