"""
Flow Separation, Reattachment, and Transition Metrics

Physics Context:
- Tangential skin friction C_f <= 0 aft of stagnation (0.05 < x/c < 0.98) indicates boundary-layer separation.
- In SU2 Langtry-Menter, wall LM_gamma obeys a zero-flux BC and stays near 0 at y = 0 even after shear-layer transition.
- Transition onset is therefore identified from C_f(x): steepest positive dC_f/dx inside a separation bubble
  or aft of a genuine forward laminar trough (x/c < 0.85 with > 0.001 turbulent C_f recovery).
"""

from typing import Optional

import numpy as np
import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import read_surface_data


def calculate_transition_and_separation(case: Case) -> Optional[dict[str, Optional[float]]]:
    file_path = case.dir / "surface_data.csv"
    if not file_path.exists():
        return None

    surface_df = read_surface_data(case)
    return {
        **_analyze_surface("upper", surface_df),
        **_analyze_surface("lower", surface_df),
    }


def _analyze_surface(surface: str, surface_df: pd.DataFrame) -> dict[str, Optional[float]]:
    su2_df = surface_df[(surface_df["source"] == "SU2") & (surface_df["surface"] == surface)].sort_values("x")
    aft_df = su2_df[(su2_df["x"] > 0.05) & (su2_df["x"] < 0.98)]
    if len(aft_df) < 3:
        return {
            f"transition_{surface}_x": None,
            f"separation_{surface}_x": None,
            f"reattachment_{surface}_x": None,
        }

    has_transition_model = "LM_gamma" in su2_df.columns
    x = aft_df["x"].to_numpy()
    cf = aft_df["cf"].to_numpy()
    sep_indices = np.where(cf <= 0.0)[0]

    if len(sep_indices) > 0:
        sep_idx = int(sep_indices[0])
        separation_x = float(x[sep_idx])
        min_idx = int(sep_idx + np.argmin(cf[sep_idx:]))
        reat_indices = np.where(cf[min_idx:] > 0.0)[0]
        reattachment_x = float(x[min_idx + reat_indices[0]]) if len(reat_indices) > 0 else None
        end_idx = int(min_idx + reat_indices[0]) if len(reat_indices) > 0 else len(x) - 1
        transition_x = _steepest_cf_rise_x(x, cf, min_idx, end_idx) if has_transition_model else None
    else:
        separation_x = None
        reattachment_x = None
        transition_x = _natural_transition_x(x, cf) if has_transition_model else None

    return {
        f"transition_{surface}_x": transition_x,
        f"separation_{surface}_x": separation_x,
        f"reattachment_{surface}_x": reattachment_x,
    }


def _steepest_cf_rise_x(x: np.ndarray, cf: np.ndarray, start_idx: int, end_idx: int) -> Optional[float]:
    if end_idx <= start_idx:
        return None
    dx = np.diff(x[start_idx : end_idx + 1])
    dcf = np.diff(cf[start_idx : end_idx + 1])
    valid = dx > 1e-9
    if not np.any(valid):
        return None
    slopes = np.where(valid, dcf / np.where(valid, dx, 1.0), -np.inf)
    peak = int(np.argmax(slopes))
    if slopes[peak] <= 0.0:
        return None
    return float(0.5 * (x[start_idx + peak] + x[start_idx + peak + 1]))


def _natural_transition_x(x: np.ndarray, cf: np.ndarray) -> Optional[float]:
    fwd = np.where(x < 0.85)[0]
    if len(fwd) < 3:
        return None
    trough_idx = int(fwd[np.argmin(cf[fwd])])
    post_mask = np.where((np.arange(len(x)) >= trough_idx) & (x < 0.90))[0]
    if len(post_mask) < 2:
        return None
    end_idx = int(post_mask[-1])
    # Require a physical laminar-to-turbulent Cf recovery (> 10 counts) to avoid false hits on monotonic turbulent SST.
    if float(np.max(cf[trough_idx : end_idx + 1]) - cf[trough_idx]) <= 0.001:
        return None
    return _steepest_cf_rise_x(x, cf, trough_idx, end_idx)
