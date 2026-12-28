import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import MAX_X, split_surface_by_leading_edge
from mikfoil.su2.config_generation import find_config

XFOIL_CONFIGS = Path(__file__).parent / "core_configs"
OUTPUT_FILES = ["xfoil_polar.txt", "xfoil_cp.txt", "xfoil_dump.txt"]
TIME_LIMIT = 30  # [s]


def run_xfoil(case: Case) -> None:
    """Runs XFOIL for the same conditions. The commands, the log and the output stay in the validation folder."""
    case.results.xfoil_converged = False

    # XFOIL adds to old files instead of replacing them.
    for name in OUTPUT_FILES:
        (case.validation_dir / name).unlink(missing_ok=True)
    shutil.copy2(case.dir / f"{case.airfoil_name}.dat", case.validation_dir)
    commands = generate_xfoil_commands(case)
    (case.validation_dir / "xfoil_commands.txt").write_text(commands, encoding="utf-8")

    xfoil_path = os.getenv("XFOIL_PATH") or shutil.which("xfoil")
    if not xfoil_path:
        print("XFOIL not found, so there is no comparison with it. Set XFOIL_PATH or add xfoil to PATH.")
        return

    with open(case.validation_dir / "xfoil_log.txt", "w", encoding="utf-8") as log_file:
        try:
            subprocess.run(
                [xfoil_path],
                input=commands.encode("utf-8"),
                cwd=case.validation_dir,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=TIME_LIMIT,
            )
        except subprocess.TimeoutExpired:
            print(f"XFOIL did not finish '{case.name}' in {TIME_LIMIT} s.")
            return

    read_xfoil_coefficients(case)


def generate_xfoil_commands(case: Case) -> str:
    """Fills in {airfoil}, {reynolds}, {mach} and {aoa}. The rest of the file is what you would type in XFOIL."""
    commands = find_config(case.xfoil_config, XFOIL_CONFIGS, ".xfoil", case).read_text(encoding="utf-8")
    return commands.format(airfoil=case.airfoil_name, reynolds=case.reynolds, mach=case.mach, aoa=case.aoa)


def read_xfoil_coefficients(case: Case) -> None:
    """Fills the forces into case.results. XFOIL writes a row to the polar only if it converged."""
    polar_file = case.validation_dir / "xfoil_polar.txt"
    if not polar_file.exists():
        return

    lines = [line for line in polar_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines or lines[-1].strip().startswith("---"):
        return

    # Columns: alpha, CL, CD, CDp, CM, Top_Xtr, Bot_Xtr
    values = [float(value) for value in lines[-1].split()]
    results = case.results
    results.xfoil_converged = True
    results.xfoil_cl, results.xfoil_cd = values[1:3]
    results.xfoil_cm, results.xfoil_top_xtr, results.xfoil_bot_xtr = values[4:7]


def read_XFOIL_surface_data(case: Case) -> pd.DataFrame:
    # Some builds write x, y, Cp and others only x, Cp, so y comes from the dump file.
    cp_table = _read_columns(case.validation_dir / "xfoil_cp.txt")
    dump = _read_columns(case.validation_dir / "xfoil_dump.txt")[: len(cp_table)]  # the rest is the wake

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
    surface_data = split_surface_by_leading_edge(surface_data)
    return surface_data[surface_data["x"] <= MAX_X]


def _read_columns(path: Path) -> np.ndarray:
    """Reads the rows of numbers and skips the header, whose length depends on the XFOIL build."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = re.sub(r"(?<=\d)-", " -", line)  # long negative numbers touch the column before them
        try:
            rows.append([float(value) for value in line.split()])
        except ValueError:
            continue
    rows = [row for row in rows if row]
    return np.array([row for row in rows if len(row) == len(rows[0])])
