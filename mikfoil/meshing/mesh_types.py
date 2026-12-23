from dataclasses import dataclass

import numpy as np
import pyvista as pv


@dataclass
class Mesh:
    points: np.ndarray
    num_wake_pts: int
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
