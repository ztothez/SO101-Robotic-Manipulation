"""Extra-mile Cartesian shapes and multi-stroke letter trajectories (Grade 5 target).

All shapes lie in the verified safe YZ workspace plane at x = center[0] (default 0.20 m),
centered around center = [0.20, 0.0, 0.10] m.

Units: meters.
"""
from __future__ import annotations

import numpy as np

# Default safe drawing plane (same center as the Phase 2 circle gate).
DEFAULT_CENTER = np.array([0.20, 0.0, 0.10])


def figure8_points(center=DEFAULT_CENTER, width: float = 0.08, height: float = 0.06, n: int = 60) -> np.ndarray:
    """Return an (n, 3) closed Lissajous figure-8 curve in the YZ plane at x = center[0].
    """
    t = np.linspace(0, 2 * np.pi, n)
    y = center[1] + (width / 2) * np.sin(t)
    z = center[2] + (height / 2) * np.sin(2 * t)
    x = np.full_like(y, center[0])
    return np.column_stack((x, y, z))


def star_points(center=DEFAULT_CENTER, outer_r: float = 0.045, inner_r: float = 0.02, num_tips: int = 5) -> np.ndarray:
    """Return a (2*num_tips + 1, 3) closed star polygon in the YZ plane at x = center[0].
    """
    angles = np.linspace(0, 2 * np.pi, 2 * num_tips, endpoint=False)
    radii = np.empty(2 * num_tips)
    radii[::2] = outer_r
    radii[1::2] = inner_r
    y = center[1] + radii * np.sin(angles)
    z = center[2] + radii * np.cos(angles)
    x = np.full_like(y, center[0])
    pts = np.column_stack((x, y, z))
    return np.vstack((pts, pts[0]))


# Normalized 2D letter strokes in [0, 1] x [0, 1] (u = left-to-right, v = bottom-to-top).
# Note: in base frame {0}, +y is left and -y is right, so u maps to -y for readable facing view.
LETTER_STROKES_2D: dict[str, list[list[tuple[float, float]]]] = {
    "U": [[(0.0, 1.0), (0.0, 0.15), (0.25, 0.0), (0.75, 0.0), (1.0, 0.15), (1.0, 1.0)]],
    "T": [[(0.0, 1.0), (1.0, 1.0)], [(0.5, 1.0), (0.5, 0.0)]],
    "S": [[(1.0, 1.0), (0.0, 1.0), (0.0, 0.5), (1.0, 0.5), (1.0, 0.0), (0.0, 0.0)]],
    "O": [[(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]],
}


def letter_strokes(
    word: str = "UTU",
    center=DEFAULT_CENTER,
    letter_width: float = 0.025,
    letter_height: float = 0.04,
    spacing: float = 0.01,
) -> list[np.ndarray]:
    """Convert a short uppercase word (e.g. 'UTU') into a list of 3D strokes [(k_i, 3), ...].
    """
    total_width = len(word) * letter_width + (len(word) - 1) * spacing
    x_offset = center[0]
    y_offset = center[1] - total_width / 2
    z_offset = center[2] - letter_height / 2

    strokes = []
    for char in word.upper():
        if char in LETTER_STROKES_2D:
            for stroke in LETTER_STROKES_2D[char]:
                points = []
                for u, v in stroke:
                    x = x_offset
                    y = y_offset + u * letter_width
                    z = z_offset + v * letter_height
                    points.append((x, y, z))
                strokes.append(np.array(points))
        y_offset += letter_width + spacing

    return strokes


def strokes_to_mission(
    strokes: list[np.ndarray],
    home_tip: np.ndarray,
    retract_x: float = 0.025,
    approach_n: int = 60,
    retract_n: int = 15,
    segment_n: int = 15,
) -> list[tuple]:
    """Convert multi-stroke 3D polylines into safe CartesianController mission steps.

    Between strokes, the TCP retracts by `retract_x` toward the base (-x) so it lifts
    cleanly off the drawing plane before moving to the next stroke start.
    """
    steps = []
    for i, stroke in enumerate(strokes):
        # First approach from home is long (approach_n); transfers between strokes are short (retract_n)
        transfer_n = approach_n if i == 0 else retract_n
        steps.append(("move", stroke[0] - [retract_x, 0, 0], transfer_n))
        steps.append(("move", stroke[0], retract_n))
        for j in range(1, len(stroke)):
            steps.append(("move", stroke[j], segment_n))
        steps.append(("move", stroke[-1] - [retract_x, 0, 0], retract_n))
    steps.append(("move", home_tip, approach_n))
    return steps