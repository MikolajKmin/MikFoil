"""
Finds separation, reattachment and transition from the skin friction cf along one surface.

- Where cf is negative the flow goes backwards, so the boundary layer is separated.
- The transition model gives no position of transition. Its intermittency can't be read at the wall either, because
  it stays close to zero there. Transition is taken as the point where cf rises fastest: inside the separation bubble,
  or behind the lowest cf of the laminar part if there is no bubble.
"""

import numpy as np
import pandas as pd

X_RANGE = (0.05, 0.98)  # without the stagnation point and the trailing edge
MAX_X_LAMINAR = 0.85  # lowest laminar cf is searched in front of this point
MAX_X_TRANSITION = 0.90
MIN_CF_RISE = 0.001  # a smaller rise without a bubble is not counted as transition


def calculate_transition_and_separation(surface_data: pd.DataFrame, surface: str) -> dict[str, float | None]:
    """Returns the positions x/c of transition, separation and reattachment, or None where there is none."""
    data = surface_data[(surface_data["source"] == "SU2") & (surface_data["surface"] == surface)]
    data = data[(data["x"] > X_RANGE[0]) & (data["x"] < X_RANGE[1])].sort_values("x")
    x = data["x"].to_numpy()
    cf = data["cf"].to_numpy()
    has_transition_model = "LM_gamma" in data.columns
    positions = {"transition": None, "separation": None, "reattachment": None}

    separated = np.flatnonzero(cf <= 0.0)
    if len(separated) > 0:
        separation = separated[0]
        lowest = separation + np.argmin(cf[separation:])
        attached_again = lowest + np.flatnonzero(cf[lowest:] > 0.0)
        end = len(x) - 1
        positions["separation"] = float(x[separation])
        if len(attached_again) > 0:
            end = attached_again[0]
            positions["reattachment"] = float(x[end])
        if has_transition_model:
            positions["transition"] = _steepest_rise(x[lowest : end + 1], cf[lowest : end + 1])

    elif has_transition_model:
        lowest = np.argmin(cf[x < MAX_X_LAMINAR])
        end = np.flatnonzero(x < MAX_X_TRANSITION)[-1]
        if cf[lowest : end + 1].max() - cf[lowest] > MIN_CF_RISE:
            positions["transition"] = _steepest_rise(x[lowest : end + 1], cf[lowest : end + 1])

    return positions


def _steepest_rise(x: np.ndarray, cf: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    slope = np.diff(cf) / np.diff(x)
    steepest = np.argmax(slope)
    if slope[steepest] <= 0.0:
        return None
    return float(0.5 * (x[steepest] + x[steepest + 1]))
