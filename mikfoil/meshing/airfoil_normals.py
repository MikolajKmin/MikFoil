import numpy as np

SMOOTHING_ITERATIONS = 15


def get_airfoil_normals(airfoil_points: np.ndarray, chord: float) -> np.ndarray:
    """Growth vectors: normal to the surface at the leading edge, vertical at the trailing edge."""
    normals = calculate_surface_normals(airfoil_points)
    normals = smooth_normals(normals)
    return compute_blended_normals(normals, airfoil_points[:, 0], chord)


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


def compute_blended_normals(normals: np.ndarray, x: np.ndarray, chord: float) -> np.ndarray:
    """The wake is extruded from the lines at the trailing edge, so they have to be vertical there."""
    vertical = np.zeros_like(normals)
    vertical[:, 1] = np.where(normals[:, 1] >= 0.0, 1.0, -1.0)

    weight = np.clip((x - x.min()) / chord, 0.0, 1.0)[:, None] ** 2
    return _normalize((1.0 - weight) * normals + weight * vertical)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
