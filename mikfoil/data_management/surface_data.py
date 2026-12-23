import numpy as np
import pandas as pd
import pyvista as pv

from mikfoil.case import Case


def save_surface_data(case: Case, surface_df: pd.DataFrame) -> None:
    file_path = case.dir / "surface_data.csv"
    surface_df.to_csv(file_path, index=False)


def read_surface_data(case: Case) -> pd.DataFrame:
    return pd.read_csv(case.dir / "surface_data.csv")


def add_surface_data(case: Case, surface_df: pd.DataFrame) -> None:
    file_path = case.dir / "surface_data.csv"
    if not file_path.exists():
        surface_df.to_csv(file_path, index=False)
        return

    existing_df = pd.read_csv(file_path)
    sources_to_add = surface_df["source"].unique()
    existing_df = existing_df[~existing_df["source"].isin(sources_to_add)]
    combined_df = pd.concat([existing_df, surface_df], ignore_index=True)
    combined_df.to_csv(file_path, index=False)


def load_surface_data(case: Case, source: str, surface: str, variable: str) -> np.ndarray:
    """Extracts a 1D contiguous array of a specific aerodynamic variable."""
    surface_data = read_surface_data(case)
    filtered = surface_data[(surface_data["source"] == source) & (surface_data["surface"] == surface)]
    return filtered[variable].to_numpy()


def read_SU2_surface_data(case: Case) -> pd.DataFrame:
    """Parses SU2 surface VTU output into normalized surface parameters."""
    surface_data = pv.read(str(case.su2_dir / "surface.vtu"))
    chord = case.mesh_config.chord
    pts = surface_data.points[:, :2]
    le_idx = int(np.argmin(pts[:, 0]))
    tx = np.gradient(pts[:, 0])
    ty = np.gradient(pts[:, 1])
    # Surface VTU follows contour order (TE -> LE -> TE); flip before LE so t points LE -> TE everywhere.
    direction = np.where(np.arange(len(pts)) <= le_idx, -1.0, 1.0)
    cf_vec = surface_data.point_data["Skin_Friction_Coefficient"][:, :2]
    cf_tangent = direction * (cf_vec[:, 0] * tx + cf_vec[:, 1] * ty) / np.hypot(tx, ty)

    su2_surface_data = pd.DataFrame(
        {
            "x": pts[:, 0] / chord,
            "y": pts[:, 1] / chord,
            "cp": surface_data.point_data["Pressure_Coefficient"],
            "yplus": surface_data.point_data["Y_Plus"],
            "cf": cf_tangent,
        }
    )
    for col in ("LM_gamma", "LM_gamma_sep", "LM_gamma_eff", "LM_Re_t"):
        if col in surface_data.point_data:
            su2_surface_data[col] = surface_data.point_data[col]

    su2_surface_data["source"] = "SU2"
    return split_surface_by_leading_edge(su2_surface_data, max_x=0.995)


def split_surface_by_leading_edge(surface_df: pd.DataFrame, max_x: float | None = None) -> pd.DataFrame:
    """Splits an ordered airfoil curve at the minimum-x leading edge into upper and lower surfaces."""
    tagged = surface_df.reset_index(drop=True).copy()
    le_idx = int(tagged["x"].idxmin())

    first_is_upper = True
    if "y" in tagged.columns and le_idx < len(tagged) - 1:
        first_is_upper = tagged.loc[:le_idx, "y"].mean() >= tagged.loc[le_idx + 1 :, "y"].mean()

    upper_mask = tagged.index <= le_idx if first_is_upper else tagged.index >= le_idx
    tagged["surface"] = np.where(upper_mask, "upper", "lower")

    if max_x is not None:
        tagged = tagged[tagged["x"] <= max_x]

    return tagged.sort_values(by="x").reset_index(drop=True)
