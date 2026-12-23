from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mikfoil import Case, MeshConfig, cases_from_yaml
from mikfoil.data_management.history_data import extract_aero_coefficients
from mikfoil.validation.xfoil import read_XFOIL_surface_data
from mikfoil.geometry.naca5 import NACA5_PARAMS, compute_naca5_camber


@pytest.mark.parametrize("key", NACA5_PARAMS)
def test_naca5_max_camber_sits_where_the_designation_says(key: tuple[int, int]) -> None:
    x = np.linspace(0.0, 1.0, 20001)
    r, k1, k2_k1 = NACA5_PARAMS[key]
    camber, _ = compute_naca5_camber(r, k1, k2_k1, key[1], 1.0, x)

    assert x[np.argmax(camber)] == pytest.approx(0.05 * key[0], abs=0.002)
    assert camber[-1] == pytest.approx(0.0, abs=1e-9)


def test_close_reynolds_numbers_get_separate_folders() -> None:
    names = {Case("NACA0012", 4.0, 0.1, re).name for re in (3.02e5, 3.04e5)}
    assert names == {"NACA0012_AoA_4_M_0.1_Re_3.02e05", "NACA0012_AoA_4_M_0.1_Re_3.04e05"}
    assert Case("NACA0012", 4.0, 0.1, 3e6).name.endswith("_Re_3e06")


def test_changed_settings_do_not_reuse_an_old_folder(tmp_path: Path) -> None:
    def case(**kwargs) -> Case:
        new_case = Case("NACA0012", 4.0, 0.15, 3e6, project_dir=tmp_path, **kwargs)
        new_case.setup()
        return new_case

    case().record_inputs()
    case().record_inputs()
    with pytest.raises(ValueError, match="mesh_config"):
        case(mesh_config=MeshConfig(fineness=2.0)).record_inputs()
    case(mesh_config=MeshConfig(fineness=2.0), suffix="fine").record_inputs()


def test_yaml_accepts_exponents_without_a_decimal_point(tmp_path: Path) -> None:
    batch = tmp_path / "batch.yaml"
    batch.write_text(
        "mesh_config:\n  first_layer_height: 1e-5\n"
        "cases:\n  - {airfoil: NACA0012, aoa: 2, mach: 0.15, reynolds: 3e6}\n",
        encoding="utf-8",
    )
    case = cases_from_yaml(batch)[0]
    assert case.reynolds == 3e6
    assert case.mesh_config.first_layer_height == 1e-5


def test_moment_uses_the_nose_up_convention(tmp_path: Path) -> None:
    case = Case("NACA4412", 0.0, 0.1, 3e6, project_dir=tmp_path)
    case.setup()
    pd.DataFrame({"CL": [0.4], "CD": [0.01], "CMz": [0.1]}).to_csv(case.su2_dir / "history.csv", index=False)
    assert extract_aero_coefficients(case)[2] == pytest.approx(-0.1)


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
