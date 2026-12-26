import subprocess
from pathlib import Path

import pandas as pd
import pytest

from mikfoil import Case, create_validation_cases
from mikfoil.data_management.surface_data import save_surface_data
from mikfoil.main import prepare_geometry
from mikfoil.validation.experimental import compute_experimental_cp_rmse, read_experimental_surface_data
from mikfoil.validation.xfoil import (
    generate_xfoil_commands,
    read_xfoil_coefficients,
    read_XFOIL_surface_data,
    run_xfoil,
)


def test_xfoil_transition_follows_the_su2_config() -> None:
    assert "XTR 0.05 0.05" in generate_xfoil_commands(Case("NACA0012", 4.0, 0.15, 3e6))
    assert "N 4.3" in generate_xfoil_commands(Case("NACA0012", 4.0, 0.1, 3e5, su2_config="transition"))
    tripped = Case("NACA4412", 13.87, 0.09, 1.52e6, xfoil_config="tripped_naca4412")
    assert "XTR 0.025 0.103" in generate_xfoil_commands(tripped)


def test_xfoil_goes_to_high_angles_in_steps() -> None:
    assert "ASEQ 0 8.00 2" in generate_xfoil_commands(Case("NACA0012", 10.0, 0.15, 3e6))
    assert "ASEQ" not in generate_xfoil_commands(Case("NACA0012", 2.0, 0.15, 3e6))


def test_xfoil_commands_stay_in_the_case_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def time_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="xfoil", timeout=30)

    monkeypatch.setenv("XFOIL_PATH", "xfoil")
    monkeypatch.setattr("mikfoil.validation.xfoil.subprocess.run", time_out)
    case = Case("NACA0012", 15.0, 0.15, 6e6, project_dir=tmp_path)
    case.results.xfoil_converged = True
    prepare_geometry(case)
    run_xfoil(case)
    assert case.results.xfoil_converged is False
    commands = (case.validation_dir / "xfoil_commands.txt").read_text(encoding="utf-8")
    assert commands == generate_xfoil_commands(case)


def test_xfoil_polar_without_a_row_is_not_converged(tmp_path: Path) -> None:
    case = Case("NACA0012", 2.0, 0.1, 3e6, project_dir=tmp_path)
    case.setup()
    header = "  alpha    CL    CD    CDp    CM    Top_Xtr  Bot_Xtr\n ------ ------\n"
    polar = case.validation_dir / "xfoil_polar.txt"

    polar.write_text(header, encoding="utf-8")
    read_xfoil_coefficients(case)
    assert case.results.xfoil_converged is False

    polar.write_text(header + "   2.000   0.2200   0.00700   0.00100  -0.0010   0.0500   0.0600\n", encoding="utf-8")
    read_xfoil_coefficients(case)
    results = case.results
    assert results.xfoil_converged is True
    assert (results.xfoil_cl, results.xfoil_cd, results.xfoil_cm) == (0.22, 0.007, -0.001)
    assert (results.xfoil_top_xtr, results.xfoil_bot_xtr) == (0.05, 0.06)


@pytest.mark.parametrize(
    "cp_text",
    [
        "NACA 0012\n alfa = 2.0\n#  x  y  Cp\n 1.0 0.00 0.2\n 0.0 0.00 1.0\n 1.0 -0.00 0.1\n",
        "#  x  Cp\n 1.0 0.2\n 0.0 1.0\n 1.0 0.1\n",
    ],
)
def test_reads_cp_files_of_different_xfoil_builds(tmp_path: Path, cp_text: str) -> None:
    case = Case("NACA0012", 2.0, 0.1, 3e6, project_dir=tmp_path)
    case.setup()
    (case.validation_dir / "xfoil_cp.txt").write_text(cp_text, encoding="utf-8")
    (case.validation_dir / "xfoil_dump.txt").write_text(
        "# s x y Ue Dstar Theta Cf H\n"
        "0 1.0 0.00 0.9 0 0 0.002 2\n1 0.0 0.00 0.0 0 0 0.000 2\n2 1.0 -0.00 0.9 0 0 0.003 2\n",
        encoding="utf-8",
    )
    assert read_XFOIL_surface_data(case)["cp"].tolist() == [1.0]


def test_conditions_are_read_from_the_file_name(tmp_path: Path) -> None:
    for name in ("NACA 0012_Am2.5_M0.3_Re3e6_A_TM100526.csv", "NACA 0012_coordinates.csv"):
        (tmp_path / name).touch()
    (case,) = create_validation_cases(tmp_path)
    assert (case.airfoil, case.aoa, case.mach, case.reynolds) == ("NACA_0012", -2.5, 0.3, 3e6)


def test_missing_measurements_are_left_out(tmp_path: Path) -> None:
    file = tmp_path / "measurement.csv"
    file.write_text(",0.703\n0.8,0.1\n0.0,-0.5\n0.32,--\n0.6,0.2\n", encoding="utf-8")
    data = read_experimental_surface_data(Case("NACA0012", 0.0, 0.7, 3e6, experimental_data_file=file))
    assert data["x"].tolist() == [0.0, 0.6, 0.8]
    assert data["surface"].tolist() == ["upper", "lower", "upper"]


def test_cp_difference_from_the_experiment(tmp_path: Path) -> None:
    case = Case("NACA0012", 10.0, 0.16, 2.88e6, project_dir=tmp_path)
    case.setup()
    rows = [
        ("SU2", "upper", 0.0, 1.0),
        ("SU2", "upper", 0.5, -1.0),
        ("SU2", "upper", 1.0, 0.0),
        ("SU2", "lower", 0.0, 1.0),
        ("SU2", "lower", 1.0, 0.0),
        ("xfoil", "upper", 0.0, 1.0),
        ("xfoil", "upper", 1.0, 0.0),
    ]
    measured = [("EXPERIMENT", "upper", 0.5, -0.8), ("EXPERIMENT", "lower", 0.5, 0.3)]
    columns = ["source", "surface", "x", "cp"]

    save_surface_data(case, pd.DataFrame(rows, columns=columns))
    assert compute_experimental_cp_rmse(case, "SU2") is None

    save_surface_data(case, pd.DataFrame(rows + measured, columns=columns))
    assert compute_experimental_cp_rmse(case, "SU2") == pytest.approx(0.2)  # 0.2 on both surfaces
    assert compute_experimental_cp_rmse(case, "xfoil") == pytest.approx(1.3)  # only the upper surface
