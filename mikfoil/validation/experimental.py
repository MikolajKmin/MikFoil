from pathlib import Path

import numpy as np
import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import read_surface_data, split_surface_by_leading_edge


def read_experimental_surface_data(case: Case) -> pd.DataFrame:
    experimental_data = pd.read_csv(
        Path(case.experimental_data_file),
        names=["x", "cp"],
        skiprows=1,
        usecols=[0, 1],
    )
    experimental_data["x"] = pd.to_numeric(experimental_data["x"], errors="coerce")
    experimental_data["cp"] = pd.to_numeric(experimental_data["cp"], errors="coerce")
    experimental_data = experimental_data.dropna(subset=["x", "cp"]).reset_index(drop=True)
    experimental_data["source"] = "EXPERIMENT"
    return split_surface_by_leading_edge(experimental_data)


def compute_experimental_cp_rmse(case: Case) -> tuple[float | None, float | None]:
    """Computes surface-split interpolated Cp RMSE against EXPERIMENT for SU2 and XFOIL."""
    surface_file = case.dir / "surface_data.csv"
    if not surface_file.exists():
        return None, None

    df = read_surface_data(case)
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["cp"] = pd.to_numeric(df["cp"], errors="coerce")
    df = df.dropna(subset=["x", "cp"])
    exp_df = df[df["source"] == "EXPERIMENT"]
    if exp_df.empty:
        return None, None

    def _rmse_for_source(source_name: str) -> float | None:
        src_df = df[df["source"] == source_name]
        if src_df.empty:
            return None

        sq_errs = []
        for surface in ("upper", "lower"):
            es = exp_df[exp_df["surface"] == surface]
            ms = src_df[src_df["surface"] == surface]
            if es.empty or ms.empty:
                continue

            ms_sorted = ms.groupby("x", as_index=False)["cp"].mean().sort_values("x")
            in_span = (es["x"] >= ms_sorted["x"].iloc[0]) & (es["x"] <= ms_sorted["x"].iloc[-1])
            es_in = es[in_span]
            if es_in.empty:
                continue

            cp_interp = np.interp(es_in["x"], ms_sorted["x"], ms_sorted["cp"])
            sq_errs.append((cp_interp - es_in["cp"].to_numpy()) ** 2)

        if not sq_errs:
            return None
        return float(np.sqrt(np.mean(np.concatenate(sq_errs))))

    return _rmse_for_source("SU2"), _rmse_for_source("xfoil")
