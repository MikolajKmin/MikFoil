import numpy as np

from mikfoil.case import MeshConfig
from mikfoil.geometry.geometry_types import AirfoilGeometry
from mikfoil.meshing.airfoil_normals import get_airfoil_normals
from mikfoil.meshing.farfield_mesh import build_farfield_curve
from mikfoil.meshing.interpolation import linear_splines, orthogonal_splines
from mikfoil.meshing.mesh_math import geometric_spacing
from mikfoil.meshing.mesh_types import Mesh
from mikfoil.meshing.wake import calculate_wake_x_positions, extrude_wake_mesh

# With longer tangents, the lines from the trailing edge of a cambered airfoil can cross close to the outer boundary.
MAX_TANGENT_LENGTH = 20.0  # [chords]


def generate_mesh(airfoil: AirfoilGeometry, config: MeshConfig) -> Mesh:
    """Builds a structured C-grid: lines from the airfoil to the outer boundary, and a wake behind the airfoil."""
    airfoil_points = airfoil.points
    front_mesh = build_front_mesh(airfoil_points, config)

    # The first wake cell is as long as the last cell on the airfoil.
    trailing_edge_spacing = np.linalg.norm(airfoil_points[0] - airfoil_points[1])
    wake_growth = scale_growth_rate(config.wake_growth_rate, config.fineness)
    wake_x = calculate_wake_x_positions(config.wake_length * config.chord, trailing_edge_spacing, wake_growth)
    upper_wake = extrude_wake_mesh(front_mesh[0], wake_x)
    lower_wake = extrude_wake_mesh(front_mesh[-1], wake_x)

    # Point order follows the C: outlet, upper wake, airfoil, lower wake, outlet.
    points = np.concatenate([upper_wake[:0:-1], front_mesh, lower_wake[1:]])
    return Mesh(points=points, num_wake_pts=len(wake_x), num_airfoil_pts=len(airfoil_points))


def build_front_mesh(airfoil_points: np.ndarray, config: MeshConfig) -> np.ndarray:
    """Connects every point on the airfoil with one on the outer boundary. Shape: (airfoil point, layer, xy)."""
    chord = config.chord
    x_le = airfoil_points[:, 0].min()
    x_te = airfoil_points[:, 0].max()
    leading_edge = np.argmin(airfoil_points[:, 0])

    farfield_points = build_farfield_curve(
        x_te=x_te,
        x_center=x_le + 0.25 * chord,
        radius=config.domain_radius * chord,
        num_upper=leading_edge + 1,
        num_lower=len(airfoil_points) - leading_edge,
    )
    mean_distance = np.linalg.norm(farfield_points - airfoil_points, axis=1).mean()
    radial_growth = scale_growth_rate(config.radial_growth_rate, config.fineness)

    if not config.use_normals:
        spacing = geometric_spacing(config.first_layer_height, mean_distance, radial_growth)
        return linear_splines(airfoil_points, farfield_points, spacing)

    # Close to the airfoil, a step dt along the spline is a distance of dt * tangent_length. Using the same length
    # for the spacing keeps the first layer height exact.
    tangent_length = min(mean_distance, MAX_TANGENT_LENGTH * chord)
    spacing = geometric_spacing(config.first_layer_height, tangent_length, radial_growth)
    normals = get_airfoil_normals(airfoil_points, chord, config.te_angle)
    return orthogonal_splines(airfoil_points, farfield_points, normals, spacing, tangent_length)


def scale_growth_rate(growth_rate: float, fineness: float) -> float:
    return 1.0 + (growth_rate - 1.0) / fineness
