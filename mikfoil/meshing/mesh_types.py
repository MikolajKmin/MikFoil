from dataclasses import dataclass

import numpy as np
import pyvista as pv


@dataclass
class Mesh:
    """Structured C-grid. The first index goes around the airfoil, the second away from it."""
    points: np.ndarray  # shape (num_points, num_layers, 2) [m]
    num_wake_pts: int  # on each side of the wake, with the trailing edge
    num_airfoil_pts: int

    @property
    def num_points(self) -> int:
        return self.points.shape[0]

    @property
    def num_layers(self) -> int:
        return self.points.shape[1]

    def to_pyvista(self) -> pv.StructuredGrid:
        x = self.points[:, :, 0]
        y = self.points[:, :, 1]
        return pv.StructuredGrid(x, y, np.zeros_like(x))
