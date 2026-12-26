from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AirfoilGeometry:
    """Both surfaces run from the leading edge to the trailing edge."""
    upper_surface: np.ndarray  # [m]
    lower_surface: np.ndarray  # [m]
    chord: float  # [m]

    @property
    def points(self) -> np.ndarray:
        """One curve: trailing edge, upper surface, leading edge, lower surface, trailing edge."""
        return np.vstack([self.upper_surface[::-1], self.lower_surface[1:]])
