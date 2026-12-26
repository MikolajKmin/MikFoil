import math

import numpy as np


def first_layer_from_yplus(reynolds: float, y_plus: float, chord: float) -> float:
    """Estimates the first layer height with the Schlichting friction coefficient of a flat plate."""
    skin_friction = (2.0 * math.log10(reynolds) - 0.65) ** -2.3
    return y_plus * chord / (reynolds * math.sqrt(skin_friction / 2.0))


def geometric_spacing(first_cell: float, total_length: float, growth_rate: float) -> np.ndarray:
    """Points from 0 to 1 whose distances grow geometrically. The first distance is first_cell / total_length."""
    if growth_rate <= 1.0:
        raise ValueError(f"growth_rate must be above 1.0, got {growth_rate}")

    # The number of cells has to be whole, so it is rounded up and the growth rate is lowered to match the length.
    exact_cells = math.log(1.0 + total_length * (growth_rate - 1.0) / first_cell) / math.log(growth_rate)
    num_cells = max(2, math.ceil(exact_cells))
    growth_rate = solve_growth_rate(first_cell, total_length, num_cells)

    cells = first_cell * growth_rate ** np.arange(num_cells)
    return np.concatenate(([0.0], np.cumsum(cells))) / total_length


def solve_growth_rate(first_cell: float, total_length: float, num_cells: int) -> float:
    """Solves L = h (r^N - 1) / (r - 1) for the growth rate r by bisection."""
    low = 1.000001
    high = 2.0
    for _ in range(50):
        middle = (low + high) / 2.0
        length = first_cell * (middle**num_cells - 1.0) / (middle - 1.0)
        if length > total_length:
            high = middle
        else:
            low = middle
    return (low + high) / 2.0
