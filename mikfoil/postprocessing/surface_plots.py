import matplotlib.pyplot as plt

from mikfoil.case import Case
from mikfoil.data_management.surface_data import read_surface_data
from mikfoil.postprocessing.plotting import COLORS, style_axis


def _plot_surface_pair(
    case: Case,
    variable: str,
    ylabel: str,
    filename: str,
    invert_y: bool = False,
    zero_line: bool = False,
) -> None:
    df = read_surface_data(case)
    su2_df = df[df["source"] == "SU2"]
    upper = su2_df[su2_df["surface"] == "upper"]
    lower = su2_df[su2_df["surface"] == "lower"]

    fig, ax = plt.subplots(figsize=(5.4, 3.6), layout="constrained")
    ax.plot(upper["x"], upper[variable], label="Upper Surface", color=COLORS[0], linestyle="-", linewidth=1.7)
    ax.plot(lower["x"], lower[variable], label="Lower Surface", color=COLORS[1], linestyle="--", linewidth=1.7)
    if invert_y:
        ax.invert_yaxis()
    if zero_line:
        ax.axhline(0.0, color="#252525", linestyle="--", linewidth=0.9)
    style_axis(ax, "x/c [-]", ylabel, legend=True)

    fig.savefig(case.plots_dir / filename, dpi=300)
    plt.close(fig)


def plot_cp(case: Case) -> None:
    _plot_surface_pair(case, "cp", "Pressure Coefficient [-]", "cp.png", invert_y=True)


def plot_cf(case: Case) -> None:
    _plot_surface_pair(case, "cf", "Skin Friction Coefficient [-]", "cf.png", zero_line=True)


def plot_yplus(case: Case) -> None:
    _plot_surface_pair(case, "yplus", "y+ [-]", "yplus.png")


def plot_lm_gamma(case: Case) -> None:
    file_path = case.dir / "surface_data.csv"
    if not file_path.exists():
        return
    if "LM_gamma" not in read_surface_data(case).columns:
        return

    _plot_surface_pair(case, "LM_gamma", "Intermittency [-]", "lm_gamma.png")
