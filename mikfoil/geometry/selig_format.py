from pathlib import Path

import numpy as np

from mikfoil.geometry.geometry_types import AirfoilGeometry


def read_airfoil_file(filepath: Path, chord: float) -> tuple[np.ndarray, np.ndarray]:
    """Reads a Selig or Lednicer file and returns the upper and lower surface, from leading to trailing edge."""
    lines = [line for line in filepath.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = np.array([[float(value) for value in line.split()[:2]] for line in lines[1:]])  # first line is the name

    # The second line of a Lednicer file is the number of points on each surface. In a Selig file it is a coordinate.
    if rows[0, 0] > 1.5:
        num_upper, num_lower = rows[0].astype(int)
        upper = rows[1 : 1 + num_upper]
        lower = rows[1 + num_upper : 1 + num_upper + num_lower]
    else:
        leading_edge = np.argmin(rows[:, 0])
        upper = rows[leading_edge::-1]
        lower = rows[leading_edge:]
        if upper[:, 1].mean() < lower[:, 1].mean():
            upper, lower = lower, upper

    return upper * chord, lower * chord


def export_selig_dat(geometry: AirfoilGeometry, name: str, filepath: Path) -> None:
    np.savetxt(filepath, geometry.points / geometry.chord, fmt="%.6f %.6f", header=name, comments="")
