import numpy as np


def calculate_wake_x_positions(wake_length: float, first_cell: float, growth_rate: float) -> np.ndarray:
    """Distances from the trailing edge, growing geometrically until the wake length is reached."""
    positions = [0.0]
    cell_length = first_cell
    while positions[-1] < wake_length:
        positions.append(positions[-1] + cell_length)
        cell_length *= growth_rate
    return np.array(positions)


def extrude_wake_mesh(trailing_edge_line: np.ndarray, wake_x: np.ndarray) -> np.ndarray:
    """Copies the vertical line of points at the trailing edge to every wake position."""
    wake_mesh = np.repeat(trailing_edge_line[None, :, :], len(wake_x), axis=0)
    wake_mesh[:, :, 0] += wake_x[:, None]
    return wake_mesh
