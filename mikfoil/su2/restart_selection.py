import re
from pathlib import Path

import yaml

from mikfoil.case import Case

MAX_AOA_DIFF = 5.0
CASE_NAME_PATTERN = re.compile(r"_AoA_([0-9\.\-]+)_M_([0-9\.\-]+)_Re_([0-9\.\-eE]+)")


def _calculate_penalty(target_case: Case, file_aoa: float, file_mach: float, file_re: float) -> float | None:
    aoa_diff = abs(target_case.aoa - file_aoa)
    if aoa_diff > MAX_AOA_DIFF:
        return None

    aoa_penalty = aoa_diff * 100.0
    mach_penalty = abs(target_case.mach - file_mach) / target_case.mach * 1000.0 if target_case.mach > 0 else 0.0
    re_penalty = abs(target_case.reynolds - file_re) / target_case.reynolds * 100.0 if target_case.reynolds > 0 else 0.0
    return aoa_penalty + mach_penalty + re_penalty


def _is_compatible_donor(case: Case, donor_dir: Path) -> bool:
    if donor_dir == case.dir or not donor_dir.name.startswith(f"{case.airfoil_name}_AoA_"):
        return False

    case_data_path = donor_dir / "case_data.yaml"
    if not case_data_path.exists():
        return False

    donor_data = yaml.safe_load(case_data_path.read_text(encoding="utf-8")) or {}
    if donor_data.get("success") is not True:
        return False

    donor_cells = donor_data.get("mesh_number_of_cells")
    if case.results.mesh_number_of_cells is not None and donor_cells is not None:
        if donor_cells != case.results.mesh_number_of_cells:
            return False

    donor_config = donor_data.get("su2_config")
    if donor_config is not None and donor_config != str(case.su2_config):
        return False

    return True


def get_best_restart_file(case: Case) -> Path | None:
    if not case.restart:
        return None

    cases_dir = case.cases_dir
    if not cases_dir.exists():
        return None

    best_file = None
    min_penalty = float("inf")

    for case_dir in cases_dir.iterdir():
        if not case_dir.is_dir() or not _is_compatible_donor(case, case_dir):
            continue

        match = CASE_NAME_PATTERN.search(case_dir.name)
        if not match:
            continue

        file_path = case_dir / "su2" / "restart.dat"
        if not file_path.exists():
            continue

        penalty = _calculate_penalty(
            case,
            float(match.group(1)),
            float(match.group(2)),
            float(match.group(3)),
        )
        if penalty is not None and penalty < min_penalty:
            min_penalty = penalty
            best_file = file_path

    return best_file

