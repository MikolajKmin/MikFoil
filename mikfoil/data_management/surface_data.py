import numpy as np
import pandas as pd
import pyvista as pv

from mikfoil.case import Case

MAX_X = 0.995  # the last points before the trailing edge are left out, because cp and cf jump there
TRANSITION_VARIABLES = ["LM_gamma", "LM_gamma_sep", "LM_gamma_eff", "LM_Re_t"]


def save_surface_data(case: Case, surface_data: pd.DataFrame) -> None:
    surface_data.to_csv(case.dir / "surface_data.csv", index=False)


def read_surface_data(case: Case) -> pd.DataFrame:
    """One table for SU2, XFOIL and the experiment, told apart by the columns source and surface."""
    return pd.read_csv(case.dir / "surface_data.csv")


def read_SU2_surface_data(case: Case) -> pd.DataFrame:
    """Reads pressure, friction and y+ on the airfoil. Friction is positive when the flow goes downstream."""
    surface = pv.read(case.su2_dir / "surface.vtu")
    points = surface.points[:, :2]
    chord = case.mesh_config.chord

    # The points go from the trailing edge over the upper surface and back below, so on the upper surface
    # the direction is turned to point from the leading to the trailing edge.
    tangent = np.gradient(points, axis=0)
    leading_edge = np.argmin(points[:, 0])
    tangent[: leading_edge + 1] *= -1.0
    friction = surface.point_data["Skin_Friction_Coefficient"][:, :2]
    cf = np.sum(friction * tangent, axis=1) / np.linalg.norm(tangent, axis=1)

    surface_data = pd.DataFrame(
        {
            "x": points[:, 0] / chord,
            "y": points[:, 1] / chord,
            "cp": surface.point_data["Pressure_Coefficient"],
            "yplus": surface.point_data["Y_Plus"],
            "cf": cf,
        }
    )
    for name in TRANSITION_VARIABLES:
        if name in surface.point_data:
            surface_data[name] = surface.point_data[name]
    surface_data["source"] = "SU2"

    surface_data = split_surface_by_leading_edge(surface_data)
    return surface_data[surface_data["x"] <= MAX_X]


def split_surface_by_leading_edge(curve: pd.DataFrame) -> pd.DataFrame:
    """Adds the column surface to a curve that goes around the airfoil, and sorts it by x."""
    curve = curve.reset_index(drop=True)
    leading_edge = curve["x"].idxmin()

    # Without y, as in most experiments, the upper surface is expected first.
    upper_first = True
    if "y" in curve.columns:
        upper_first = curve["y"][: leading_edge + 1].mean() >= curve["y"][leading_edge + 1 :].mean()

    if upper_first:
        is_upper = curve.index <= leading_edge
    else:
        is_upper = curve.index >= leading_edge
    curve["surface"] = np.where(is_upper, "upper", "lower")
    return curve.sort_values("x", kind="stable", ignore_index=True)
