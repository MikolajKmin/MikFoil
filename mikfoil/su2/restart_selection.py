import re
from pathlib import Path

import yaml

from mikfoil.case import Case

MAX_AOA_DIFFERENCE = 5.0  # [deg]
CASE_NAME_PATTERN = re.compile(r"_AoA_([0-9.\-]+)_M_([0-9.]+)_Re_([0-9.e\-]+)")


def get_best_restart_file(case: Case) -> Path | None:
    """Finds the finished case of the same project that is closest in angle, Mach and Reynolds number."""
    best_file = None
    smallest_distance = float("inf")

    for other_dir in case.cases_dir.iterdir():
        restart_file = other_dir / "su2" / "restart.dat"
        if other_dir == case.dir or not restart_file.exists() or not _is_compatible(case, other_dir):
            continue

        aoa, mach, reynolds = (float(value) for value in CASE_NAME_PATTERN.search(other_dir.name).groups())
        aoa_difference = abs(case.aoa - aoa)
        if aoa_difference > MAX_AOA_DIFFERENCE:
            continue

        # One degree counts as much as 10% of the Mach number, or as 100% of the Reynolds number.
        distance = aoa_difference + 10 * abs(1 - mach / case.mach) + abs(1 - reynolds / case.reynolds)
        if distance < smallest_distance:
            smallest_distance = distance
            best_file = restart_file

    return best_file


def _is_compatible(case: Case, other_dir: Path) -> bool:
    """A flowfield can only be used on the same mesh size and with the same SU2 config."""
    data_file = other_dir / "case_data.yaml"
    if not other_dir.name.startswith(f"{case.airfoil_name}_AoA_") or not data_file.exists():
        return False

    other = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    return (
        other.get("success") is True
        and other.get("mesh_number_of_cells") == case.results.mesh_number_of_cells
        and other.get("su2_config") == str(case.su2_config)
    )
