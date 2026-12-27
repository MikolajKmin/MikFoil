import numpy as np
import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import read_surface_data, split_surface_by_leading_edge

# Close to the leading edge the pressure changes so fast that a small error in the position of a measured point gives a
# large difference. One such point would decide the whole result.
COMPARED_RANGE = (0.05, 0.95)  # [x/c]


def read_experimental_surface_data(case: Case) -> pd.DataFrame:
    """Reads x and cp from the first two columns. Rows without a number, such as '--', are left out."""
    data = pd.read_csv(case.experimental_data_file, names=["x", "cp"], skiprows=1, usecols=[0, 1])
    data = data.apply(pd.to_numeric, errors="coerce").dropna()
    data["source"] = "EXPERIMENT"
    return split_surface_by_leading_edge(data)


def compute_experimental_cp_rmse(case: Case, source: str) -> float | None:
    """Root mean square difference of cp between SU2 or XFOIL and the measured points, from 5% to 95% of the chord."""
    surface_data = read_surface_data(case).dropna(subset=["x", "cp"])

    squared_errors = []
    for surface in ("upper", "lower"):
        on_surface = surface_data[surface_data["surface"] == surface]
        measured = on_surface[on_surface["source"] == "EXPERIMENT"]
        calculated = on_surface[on_surface["source"] == source].groupby("x")["cp"].mean()
        if measured.empty or calculated.empty:
            continue

        measured = measured[measured["x"].between(*COMPARED_RANGE)]
        cp = np.interp(measured["x"], calculated.index, calculated)
        squared_errors.extend((cp - measured["cp"]) ** 2)

    if not squared_errors:
        return None
    return float(np.sqrt(np.mean(squared_errors)))
