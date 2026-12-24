import pandas as pd

from mikfoil.case import Case


def read_history_data(case: Case) -> pd.DataFrame:
    file_path = case.su2_dir / "history.csv"
    history_df = pd.read_csv(file_path)
    history_df.columns = history_df.columns.str.strip(' "')

    return history_df


def extract_aero_coefficients(case: Case) -> tuple[float, float, float]:
    history_df = read_history_data(case)
    last_iteration = history_df.iloc[-1]

    lift = float(last_iteration["CL"])
    drag = float(last_iteration["CD"])
    # SU2 reports CMz about +z, which is nose-down; flip it to the usual nose-up convention used by XFOIL.
    moment = -float(last_iteration["CMz"])

    return lift, drag, moment


def extract_force_stationarity(case: Case, window: int = 100) -> tuple[float, float]:
    """Computes trailing standard deviation of CL and CD over the last window iterations."""
    history_df = read_history_data(case)
    cl_std = float(history_df["CL"].tail(window).std())
    cd_std = float(history_df["CD"].tail(window).std())
    return cl_std, cd_std


def extract_convergence_telemetry(case: Case) -> tuple[bool, int, float]:
    """Reads iteration count, worst primary flow RMS residual, and SU2 convergence status."""
    history_df = read_history_data(case)
    last_iteration = history_df.iloc[-1]

    iterations = int(last_iteration["Inner_Iter"]) + 1 if "Inner_Iter" in history_df.columns else len(history_df)
    flow_cols = [
        col for col in ("rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]", "rms[P]", "rms[U]", "rms[V]")
        if col in history_df.columns
    ]
    if flow_cols:
        final_rms = float(last_iteration[flow_cols].max())
    else:
        rms_cols = [col for col in history_df.columns if col.startswith("rms[")]
        final_rms = float(last_iteration[rms_cols[0]])

    log_path = case.su2_dir / "su2_log.txt"
    if log_path.exists():
        converged = "All convergence criteria satisfied." in log_path.read_text(encoding="utf-8", errors="ignore")
    else:
        converged = final_rms <= -8.0

    return converged, iterations, final_rms
