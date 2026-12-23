import math

import numpy as np


def solve_growth_rate(first_cell: float, total_length: float, num_intervals: int) -> float:
    """Solves for the geometric growth rate r from L = h_1 * (r^N - 1) / (r - 1)."""
    low = 1.000001
    high = 2.0

    for _ in range(50):
        mid = (low + high) / 2.0
        current_length = first_cell * (mid**num_intervals - 1.0) / (mid - 1.0)
        if current_length > total_length:
            high = mid
        else:
            low = mid

    return (low + high) / 2.0


def geometric_spacing(h_start: float, total_length: float, growth_rate: float) -> np.ndarray:
    """Calculates normalized [0, 1] spacing points for continuous geometric stretching."""
    if growth_rate <= 1.0:
        raise ValueError(f"growth_rate must exceed 1.0, got {growth_rate}")

    exact_intervals = np.log(1.0 + total_length * (growth_rate - 1.0) / h_start) / np.log(growth_rate)
    num_intervals = max(2, int(np.ceil(exact_intervals)))

    actual_growth_rate = solve_growth_rate(h_start, total_length, num_intervals)
    cell_sizes = h_start * (actual_growth_rate ** np.arange(num_intervals))

    points = np.zeros(num_intervals + 1)
    points[1:] = np.cumsum(cell_sizes)
    return points / total_length


def first_layer_from_yplus(reynolds: float, y_plus: float, chord: float) -> float:
    """Estimates wall spacing y using Schlichting skin friction: C_f = (2*log10(Re) - 0.65)^-2.3."""
    skin_friction = math.pow(2.0 * math.log10(reynolds) - 0.65, -2.3)
    friction_velocity = math.sqrt(skin_friction / 2.0)
    return y_plus / (reynolds * friction_velocity) * chord
