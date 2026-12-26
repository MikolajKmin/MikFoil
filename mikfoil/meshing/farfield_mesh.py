import numpy as np


def build_farfield_curve(x_te: float, x_center: float, radius: float, num_upper: int, num_lower: int) -> np.ndarray:
    """Places equally spaced points on the outer boundary: a line above, a semicircle in front, a line below."""
    line_length = x_te - x_center
    arc_length = np.pi * radius
    half_length = line_length + 0.5 * arc_length

    # Distance along the boundary, starting above the trailing edge.
    s_upper = np.linspace(0.0, half_length, num_upper)
    s_lower = np.linspace(half_length, 2.0 * half_length, num_lower)[1:]
    s = np.concatenate([s_upper, s_lower])

    upper_line = s <= line_length
    lower_line = s > line_length + arc_length
    angle = np.pi / 2 + (s - line_length) / radius

    x = x_center + radius * np.cos(angle)
    y = radius * np.sin(angle)
    x[upper_line] = x_te - s[upper_line]
    y[upper_line] = radius
    x[lower_line] = x_center + s[lower_line] - line_length - arc_length
    y[lower_line] = -radius
    return np.column_stack([x, y])
