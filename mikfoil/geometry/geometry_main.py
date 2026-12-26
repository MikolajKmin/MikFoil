from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from mikfoil.case import MeshConfig
from mikfoil.geometry.geometry_types import AirfoilGeometry
from mikfoil.geometry.naca import compute_naca_surfaces
from mikfoil.geometry.selig_format import read_airfoil_file


def create_airfoil(airfoil: str | Path, config: MeshConfig | None = None) -> AirfoilGeometry:
    """Creates an airfoil from a NACA 4- or 5-digit name, or from a file with coordinates."""
    config = config or MeshConfig()

    if is_file_airfoil(airfoil):
        upper_surface, lower_surface = read_airfoil_file(Path(airfoil), config.chord)
        upper_surface, lower_surface = close_trailing_edge(upper_surface, lower_surface, config.chord)
    else:
        upper_surface, lower_surface = compute_naca_surfaces(str(airfoil), config.chord)

    return AirfoilGeometry(
        upper_surface=distribute_points(upper_surface, config),
        lower_surface=distribute_points(lower_surface, config),
        chord=config.chord,
    )


def is_file_airfoil(airfoil: str | Path) -> bool:
    return isinstance(airfoil, Path) or airfoil.lower().endswith((".dat", ".txt")) or Path(airfoil).is_file()


def close_trailing_edge(
    upper_surface: np.ndarray, lower_surface: np.ndarray, chord: float
) -> tuple[np.ndarray, np.ndarray]:
    """Moves both surfaces to a common trailing edge point, because the wake mesh starts from one point."""
    gap = np.abs(upper_surface[-1] - lower_surface[-1])
    if np.all(gap <= 1e-6):
        return upper_surface, lower_surface

    # The shift grows linearly from zero at the leading edge.
    trailing_edge = 0.5 * (upper_surface[-1] + lower_surface[-1])
    upper_weight = np.clip(upper_surface[:, 0] / chord, 0.0, 1.0)
    lower_weight = np.clip(lower_surface[:, 0] / chord, 0.0, 1.0)
    upper_closed = upper_surface + np.outer(upper_weight, trailing_edge - upper_surface[-1])
    lower_closed = lower_surface + np.outer(lower_weight, trailing_edge - lower_surface[-1])
    return upper_closed, lower_closed


def distribute_points(surface: np.ndarray, config: MeshConfig) -> np.ndarray:
    """Places new points along a surface with the spacings s_le, s_mid and s_te, all divided by fineness."""
    segment_lengths = np.linalg.norm(np.diff(surface, axis=0), axis=1)
    surface = surface[np.concatenate(([True], segment_lengths > 1e-12))]  # drop repeated points
    segment_lengths = np.linalg.norm(np.diff(surface, axis=0), axis=1)
    arc_length = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total_length = arc_length[-1]
    if total_length == 0.0:
        raise ValueError("All points of the airfoil surface are the same.")

    # Spacing changes linearly over the first and the last 20% of the surface and is constant between them.
    s = np.linspace(0.0, total_length, 2000)
    s_le = config.chord * config.s_le / config.fineness
    s_mid = config.chord * config.s_mid / config.fineness
    s_te = config.chord * config.s_te / config.fineness
    spacing = np.interp(s / total_length, [0.0, 0.2, 0.8, 1.0], [s_le, s_mid, s_mid, s_te])

    # The integral of 1/spacing counts the points passed so far, so equal steps of it give the wanted spacing.
    point_count = np.cumsum(1.0 / spacing) * (s[1] - s[0])
    point_count -= point_count[0]
    num_points = max(int(np.round(point_count[-1])), 2)
    new_arc_length = np.interp(np.linspace(0.0, point_count[-1], num_points), point_count, s)

    return CubicSpline(arc_length, surface)(new_arc_length)
