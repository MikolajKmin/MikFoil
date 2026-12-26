from pathlib import Path

import pytest
import yaml

from mikfoil import Case, MeshConfig, cases_from_yaml, cases_to_yaml


def test_close_reynolds_numbers_get_separate_folders() -> None:
    names = [Case("NACA0012", 4.0, 0.1, reynolds).name for reynolds in (3.02e5, 3.04e5, 3e6)]
    assert names == [
        "NACA0012_AoA_4_M_0.1_Re_3.02e05",
        "NACA0012_AoA_4_M_0.1_Re_3.04e05",
        "NACA0012_AoA_4_M_0.1_Re_3e06",
    ]


def test_changed_settings_do_not_reuse_an_old_folder(tmp_path: Path) -> None:
    def record(**settings) -> None:
        case = Case("NACA0012", 4.0, 0.15, 3e6, project_dir=tmp_path, **settings)
        case.setup()
        case.record_inputs()

    record()
    record()
    with pytest.raises(ValueError, match="mesh_config"):
        record(mesh_config=MeshConfig(fineness=2.0))
    record(mesh_config=MeshConfig(fineness=2.0), suffix="fine")


def test_results_are_the_same_after_saving(tmp_path: Path) -> None:
    case = Case("NACA0012", 0.0, 0.15, 3e6, project_dir=tmp_path)
    case.setup()
    case.results.converged = True
    case.results.cl = 0.42
    case.results.save_to_yaml(case.dir)

    same_case = Case("NACA0012", 0.0, 0.15, 3e6, project_dir=tmp_path)
    same_case.results.load_from_yaml(same_case.dir)
    assert same_case.results == case.results


def test_batch_is_the_same_after_saving(tmp_path: Path) -> None:
    cases = [
        Case("NACA0012", 0.0, 0.15, 3e6, project_dir=tmp_path, mesh_config=MeshConfig(fineness=2.0)),
        Case("NACA0012", 4.0, 0.15, 3e6, project_dir=tmp_path, su2_config="separated", save_contours=False),
    ]
    cases_to_yaml(cases, tmp_path / "batch.yaml")
    assert cases_from_yaml(tmp_path / "batch.yaml") == cases


def test_batch_settings_can_be_changed_for_one_case(tmp_path: Path) -> None:
    file = tmp_path / "batch.yaml"
    file.write_text(
        "su2_config: incompressible\n"
        "mesh_config: {fineness: 2.0, first_layer_height: 1e-5}\n"
        "cases:\n"
        "  - {airfoil: NACA0012, aoa: 2, mach: 0.15, reynolds: 3e6}\n"
        "  - {airfoil: NACA0012, aoa: 4, mach: 0.15, reynolds: 3e6,"
        " su2_config: default, mesh_config: {fineness: 1.0}}\n",
        encoding="utf-8",
    )
    first, second = cases_from_yaml(file)
    assert (first.su2_config, first.mesh_config.fineness, first.reynolds) == ("incompressible", 2.0, 3e6)
    assert (second.su2_config, second.mesh_config.fineness) == ("default", 1.0)
    assert second.mesh_config.first_layer_height == 1e-5


def test_folder_from_before_a_setting_was_added_still_works(tmp_path: Path) -> None:
    case = Case("NACA0012", 4.0, 0.15, 3e6, project_dir=tmp_path)
    case.setup()
    case.record_inputs()

    file = case.dir / "case_inputs.yaml"
    inputs = yaml.safe_load(file.read_text(encoding="utf-8"))
    del inputs["mesh_config"]["te_angle"]
    file.write_text(yaml.dump(inputs), encoding="utf-8")
    case.record_inputs()

    case.mesh_config.te_angle = 45.0
    with pytest.raises(ValueError, match="mesh_config"):
        case.record_inputs()
