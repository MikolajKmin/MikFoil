import numpy as np
from scipy.interpolate import CubicHermiteSpline


def linear_splines(airfoil_points: np.ndarray, farfield_points: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Connects the airfoil and the outer boundary with straight lines."""
    t = spacing[None, :, None]
    return (1.0 - t) * airfoil_points[:, None, :] + t * farfield_points[:, None, :]


def orthogonal_splines(
    airfoil_points: np.ndarray,
    farfield_points: np.ndarray,
    normals: np.ndarray,
    spacing: np.ndarray,
    tangent_length: float,
) -> np.ndarray:
    """Connects the airfoil and the outer boundary with cubic splines that leave the airfoil along the normals."""
    spline = CubicHermiteSpline(
        x=[0, 1],
        y=np.stack([airfoil_points, farfield_points]),
        dydx=np.stack([normals * tangent_length, farfield_points - airfoil_points]),
    )
    return spline(spacing).transpose(1, 0, 2)
