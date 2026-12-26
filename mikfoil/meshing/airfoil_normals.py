import numpy as np

SMOOTHING_ITERATIONS = 15


def get_airfoil_normals(airfoil_points: np.ndarray, chord: float, te_angle: float = 90.0) -> np.ndarray:
    """Growth vectors: normal to the surface at the leading edge, at te_angle to the wake at the trailing edge."""
    normals = calculate_surface_normals(airfoil_points)
    normals = smooth_normals(normals)
    return blend_with_te_direction(normals, airfoil_points[:, 0], chord, te_angle)


def calculate_surface_normals(points: np.ndarray) -> np.ndarray:
    dx = np.gradient(points[:, 0])
    dy = np.gradient(points[:, 1])
    return _normalize(np.column_stack((dy, -dx)))


def smooth_normals(normals: np.ndarray) -> np.ndarray:
    """Averages every vector with its neighbours, so a rough airfoil file doesn't give crossing lines."""
    smoothed = normals.copy()
    for _ in range(SMOOTHING_ITERATIONS):
        smoothed[1:-1] = 0.25 * smoothed[:-2] + 0.5 * smoothed[1:-1] + 0.25 * smoothed[2:]
        smoothed = _normalize(smoothed)
    return smoothed


def blend_with_te_direction(normals: np.ndarray, x: np.ndarray, chord: float, te_angle: float) -> np.ndarray:
    """The wake is extruded from the lines at the trailing edge, so they need the same direction on both sides of it.

    Vertical lines (90 degrees) are best for a sharp trailing edge. On a round back they would run along the surface,
    so there they have to lean towards the wake.
    """
    side = np.where(normals[:, 1] >= 0.0, 1.0, -1.0)
    angle = np.radians(te_angle)
    te_direction = np.column_stack([np.full(len(normals), np.cos(angle)), side * np.sin(angle)])

    weight = np.clip((x - x.min()) / chord, 0.0, 1.0)[:, None] ** 2
    return _normalize((1.0 - weight) * normals + weight * te_direction)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
