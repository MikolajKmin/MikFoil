import pandas as pd

from mikfoil.case import Case

FLOW_RESIDUALS = ["rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]", "rms[P]", "rms[U]", "rms[V]"]


def read_history_data(case: Case) -> pd.DataFrame:
    """Reads the forces and residuals of every SU2 iteration."""
    history = pd.read_csv(case.su2_dir / "history.csv")
    history.columns = history.columns.str.strip(' "')
    return history


def read_su2_results(case: Case) -> None:
    """Fills the forces and the convergence of a finished SU2 run into case.results."""
    history = read_history_data(case)
    last = history.iloc[-1]
    results = case.results

    results.cl = float(last["CL"])
    results.cd = float(last["CD"])
    results.cm = -float(last["CMz"])  # around +z a positive moment in SU2 is nose-down, in XFOIL it is nose-up
    results.cl_std100 = float(history["CL"].tail(100).std())
    results.cd_std100 = float(history["CD"].tail(100).std())

    residuals = [name for name in FLOW_RESIDUALS if name in history.columns]
    results.final_rms = float(last[residuals].max())
    results.iterations = int(last["Inner_Iter"]) + 1
    log = (case.su2_dir / "su2_log.txt").read_text(encoding="utf-8", errors="ignore")
    results.converged = "All convergence criteria satisfied." in log
