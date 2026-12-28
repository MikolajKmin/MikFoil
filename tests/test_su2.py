import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mikfoil import Case, MeshConfig
from mikfoil.data_management.history_data import read_su2_results
from mikfoil.postprocessing.transition_metrics import calculate_transition_and_separation
from mikfoil.su2.config_generation import SU2_CONFIGS, generate_su2_config
from mikfoil.su2.restart_selection import get_best_restart_file


@pytest.mark.parametrize("name", ["default", "separated", "incompressible", "transition"])
def test_every_config_gets_the_values_of_the_case(name: str) -> None:
    case = Case("NACA0012", 2.0, 0.1, 1e6, su2_config=name, mesh_config=MeshConfig(chord=2.0))
    config = generate_su2_config(case, restart=True).splitlines()
    assert {"REF_LENGTH= 2.0", "REF_AREA= 2.0", "REF_ORIGIN_MOMENT_X= 0.5", "RESTART_SOL= YES"} <= set(config)
    if name in ("default", "separated"):
        assert {"MACH_NUMBER= 0.1", "AOA= 2.0", "REYNOLDS_NUMBER= 1000000.0", "REYNOLDS_LENGTH= 2.0"} <= set(config)
    else:
        u = 0.1 * 340.29 * math.cos(math.radians(2.0))
        v = 0.1 * 340.29 * math.sin(math.radians(2.0))
        assert f"INC_VELOCITY_INIT= ( {u:.6f}, {v:.6f}, 0.00 )" in config
        assert f"MU_CONSTANT= {1.225 * 34.029 * 2.0 / 1e6:.6e}" in config


def test_only_the_lines_of_the_case_change() -> None:
    original = (SU2_CONFIGS / "default.cfg").read_text(encoding="utf-8").splitlines()
    config = generate_su2_config(Case("NACA0012", 2.0, 0.1, 1e6)).splitlines()
    changed = [old.split("=")[0] for old, new in zip(original, config, strict=True) if old != new]
    assert changed == ["MACH_NUMBER", "AOA", "REYNOLDS_NUMBER"]


def test_config_without_an_angle_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "mine.cfg").write_text("SOLVER= EULER\nMACH_NUMBER= 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="AOA"):
        generate_su2_config(Case("NACA0012", 2.0, 0.1, 1e6, su2_config=tmp_path / "mine.cfg"))


def test_config_can_be_a_path_or_a_file_in_the_project(tmp_path: Path) -> None:
    shutil.copy(SU2_CONFIGS / "default.cfg", tmp_path / "mine.cfg")
    by_path = Case("NACA0012", 4.0, 0.15, 3e6, su2_config=tmp_path / "mine.cfg")
    in_project = Case("NACA0012", 4.0, 0.15, 3e6, su2_config="mine.cfg", project_dir=tmp_path)
    assert generate_su2_config(by_path) == generate_su2_config(in_project)

    with pytest.raises(FileNotFoundError, match="missing"):
        generate_su2_config(Case("NACA0012", 4.0, 0.15, 3e6, su2_config="missing"))


def test_forces_and_convergence_from_su2_files(tmp_path: Path) -> None:
    case = Case("NACA4412", 0.0, 0.1, 3e6, project_dir=tmp_path)
    case.setup()
    pd.DataFrame(
        {
            "Inner_Iter": [0, 1, 2],
            ' "rms[Rho]" ': [-5.0, -7.0, -10.0],
            ' "rms[RhoU]" ': [-4.0, -6.0, -8.5],
            ' "CL" ': [0.40, 0.44, 0.44],
            ' "CD" ': [0.012, 0.009, 0.009],
            ' "CMz" ': [0.0, 0.1, 0.1],
        }
    ).to_csv(case.su2_dir / "history.csv", index=False)

    log = case.su2_dir / "su2_log.txt"
    log.write_text("All convergence criteria satisfied.\n", encoding="utf-8")
    read_su2_results(case)
    assert case.results.converged is True
    assert case.results.iterations == 3
    assert case.results.final_rms == -8.5  # the worst one
    assert (case.results.cl, case.results.cd) == (0.44, 0.009)
    assert case.results.cm == -0.1  # positive is nose-up

    log.write_text("Maximum number of iterations reached (ITER = 5000).\n", encoding="utf-8")
    read_su2_results(case)
    assert case.results.converged is False


def test_restart_takes_the_nearest_finished_case(tmp_path: Path) -> None:
    def finished_case(aoa: float, su2_config: str = "default", cells: int = 100, success: bool = True) -> Case:
        case = Case("NACA0012", aoa, 0.15, 3e6, project_dir=tmp_path, su2_config=su2_config, suffix=su2_config)
        case.setup()
        (case.su2_dir / "restart.dat").touch()
        case.results.success = success
        case.results.su2_config = su2_config
        case.results.mesh_number_of_cells = cells
        case.results.save_to_yaml(case.dir)
        return case

    nearest = finished_case(2.0)
    finished_case(-1.0)
    finished_case(3.0, cells=200)
    finished_case(3.5, success=False)
    finished_case(4.0, su2_config="transition")

    new_case = Case("NACA0012", 4.0, 0.15, 3e6, project_dir=tmp_path)
    new_case.results.mesh_number_of_cells = 100
    assert get_best_restart_file(new_case) == nearest.su2_dir / "restart.dat"

    new_case.aoa = 12.0
    assert get_best_restart_file(new_case) is None


def test_separation_bubble_and_transition() -> None:
    x = np.linspace(0.0, 1.0, 101)
    cf = np.where((x >= 0.25) & (x <= 0.40), -0.001, 0.004 * (1.0 - 0.3 * x))
    surface_data = pd.DataFrame({"x": x, "cf": cf, "source": "SU2", "surface": "upper"})

    turbulent = calculate_transition_and_separation(surface_data, "upper")
    assert turbulent["separation"] == pytest.approx(0.25)
    assert turbulent["reattachment"] == pytest.approx(0.41)
    assert turbulent["transition"] is None  # the config had no transition model

    with_model = calculate_transition_and_separation(surface_data.assign(LM_gamma=0.5), "upper")
    assert with_model["transition"] == pytest.approx(0.405)


def test_transition_without_separation() -> None:
    x = np.linspace(0.0, 1.0, 101)
    cf = np.where(x < 0.5, 0.004 - 0.006 * x, 0.004)
    surface_data = pd.DataFrame({"x": x, "cf": cf, "source": "SU2", "surface": "upper", "LM_gamma": 0.5})
    positions = calculate_transition_and_separation(surface_data, "upper")
    assert positions["transition"] == pytest.approx(0.495)
    assert positions["separation"] is None

    turbulent = surface_data.assign(cf=0.004 - 0.002 * x)
    assert calculate_transition_and_separation(turbulent, "upper")["transition"] is None
