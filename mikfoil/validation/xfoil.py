import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import split_surface_by_leading_edge
from mikfoil.su2.config_generation import render_config_template


def run_xfoil(case: Case) -> None:
    if case.mach >= 0.75:
        print(f"Note: M={case.mach:.2f} >= 0.75 is transonic; XFOIL panel/Karman-Tsien results are advisory only.")

    xfoil_executable = os.environ.get("XFOIL_PATH") or shutil.which("xfoil")
    if not xfoil_executable:
        print("XFOIL executable not found; skipping XFOIL comparison (set XFOIL_PATH or add xfoil to PATH).")
        case.results.xfoil_converged = False
        return

    case.setup()
    for stale in ("xfoil_polar.txt", "xfoil_cp.txt", "xfoil_dump.txt"):
        stale_path = case.validation_dir / stale
        if stale_path.exists():
            stale_path.unlink()

    commands = _generate_xfoil_commands(case)
    xfoil_log_file = case.validation_dir / "xfoil_log.txt"
    with open(xfoil_log_file, "w", encoding="utf-8") as log_file:
        try:
            subprocess.run(
                [xfoil_executable],
                input=commands.encode("utf-8"),
                cwd=case.validation_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            print(f"Note: XFOIL timed out after 30 s for '{case.name}'; marking xfoil_converged=False.")
            case.results.xfoil_converged = False
            return

    check_xfoil_convergence(case)


def _generate_xfoil_commands(case: Case) -> str:
    dat_file = case.dir / f"{case.airfoil_name}.dat"
    local_dat = case.validation_dir / f"{case.airfoil_name}.dat"
    if dat_file.exists():
        shutil.copy2(dat_file, local_dat)

    return render_config_template(
        config_ref=case.xfoil_config,
        core_dir=Path(__file__).resolve().parent / "core_configs",
        extension="xfoil",
        project_dir=case.project_dir,
        case=case,
    )


def _read_xfoil_columns(path: Path) -> np.ndarray:
    """Reads the numeric rows, skipping the header, whose length depends on the XFOIL build."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append([float(value) for value in re.sub(r"(?<=\d)-", " -", line).split()])
        except ValueError:
            continue
    rows = [row for row in rows if row]
    width = len(rows[0])
    return np.array([row for row in rows if len(row) == width])


def read_XFOIL_surface_data(case: Case) -> pd.DataFrame:
    # Some builds write x, y, Cp and others only x, Cp, so y comes from the dump file.
    cp_table = _read_xfoil_columns(case.validation_dir / "xfoil_cp.txt")
    dump = _read_xfoil_columns(case.validation_dir / "xfoil_dump.txt")[: len(cp_table)]

    surface_data = pd.DataFrame(
        {
            "x": cp_table[:, 0],
            "y": dump[:, 2],
            "cp": cp_table[:, -1],
            "yplus": np.nan,
            "cf": dump[:, 6],
            "source": "xfoil",
        }
    )
    return split_surface_by_leading_edge(surface_data, max_x=0.995)


def _parse_polar_row(polar_path: Path) -> list[float] | None:
    if not polar_path.exists():
        return None

    lines = [line.strip() for line in polar_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sep_indices = [idx for idx, line in enumerate(lines) if line.startswith("---")]
    if not sep_indices or sep_indices[-1] >= len(lines) - 1:
        return None

    tokens = lines[-1].split()
    if len(tokens) < 7:
        return None

    return [float(token) for token in tokens[:7]]


def check_xfoil_convergence(case: Case) -> None:
    polar_path = case.validation_dir / "xfoil_polar.txt"
    case.results.xfoil_converged = _parse_polar_row(polar_path) is not None


def read_xfoil_coefficients(case: Case) -> dict[str, float]:
    values = _parse_polar_row(case.validation_dir / "xfoil_polar.txt")
    if values is None:
        raise ValueError(f"XFOIL polar did not converge for case '{case.name}'.")

    return {
        "xfoil_CL": values[1],
        "xfoil_CD": values[2],
        "xfoil_CM": values[4],
        "xfoil_top_Xtr": values[5],
        "xfoil_bot_Xtr": values[6],
    }
