from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pytest

import mikfoil
from mikfoil import (
    Case,
    MeshConfig,
    cases_from_yaml,
    cases_to_yaml,
    create_airfoil,
    export_su2_mesh,
    export_vtk_mesh,
    first_layer_from_yplus,
    generate_mesh,
)
from mikfoil.data_management.history_data import extract_convergence_telemetry
from mikfoil.geometry.geometry_main import _close_trailing_edge
from mikfoil.meshing.farfield_mesh import build_farfield_curve
from mikfoil.meshing.mesh_math import geometric_spacing
from mikfoil.meshing.mesh_metrics import compute_mesh_metrics
from mikfoil.postprocessing.transition_metrics import calculate_transition_and_separation
from mikfoil.su2.config_generation import generate_su2_config
from mikfoil.validation.xfoil import _generate_xfoil_commands, run_xfoil

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_top_level_standalone_exports() -> None:
    expected = {
        "Case",
        "MeshConfig",
        "create_airfoil",
        "generate_mesh",
        "export_su2_mesh",
        "export_vtk_mesh",
        "first_layer_from_yplus",
    }
    assert expected.issubset(set(mikfoil.__all__))


def test_naca_parsing_variants_and_errors() -> None:
    cfg = MeshConfig(fineness=0.5)
    g1 = create_airfoil("NACA0012", cfg)
    g2 = create_airfoil("naca 0012", cfg)
    g3 = create_airfoil("NACA-0012", cfg)
    assert np.allclose(g1.upper_surface, g2.upper_surface)
    assert np.allclose(g1.upper_surface, g3.upper_surface)
    assert np.allclose(g1.upper_surface[:, 1], -g1.lower_surface[:, 1], atol=1e-10)

    g5 = create_airfoil("NACA 23012", cfg)
    assert len(g5.upper_surface) > 10

    with pytest.raises(ValueError, match="Unsupported NACA"):
        create_airfoil("NACA00", cfg)
    with pytest.raises(ValueError, match="Unsupported NACA 5-digit"):
        create_airfoil("NACA99912", cfg)


def test_trailing_edge_closure_and_selig_orientation(tmp_path: Path) -> None:
    selig_file = REPO_ROOT / "data/airfoil_data/NACA_23015_Selig.txt"
    geom = create_airfoil(selig_file, MeshConfig(fineness=0.5))
    assert np.allclose(geom.upper_surface[-1], geom.lower_surface[-1], atol=1e-8)

    closed_u, closed_l = _close_trailing_edge(
        np.array([[0.0, 0.0], [1.0, 0.002]]),
        np.array([[0.0, 0.0], [1.0, -0.002]]),
        chord=1.0,
    )
    assert np.allclose(closed_u[-1], [1.0, 0.0])
    assert np.allclose(closed_l[-1], [1.0, 0.0])

    bottom_first = tmp_path / "reversed_selig.dat"
    bottom_first.write_text(
        "SYM\n"
        "1.0 -0.01\n0.5 -0.05\n0.0 0.0\n0.5 0.05\n1.0 0.01\n",
        encoding="utf-8",
    )
    oriented = create_airfoil(bottom_first, MeshConfig(fineness=0.5))
    assert np.mean(oriented.upper_surface[:, 1]) > np.mean(oriented.lower_surface[:, 1])


def test_mesh_math_and_standalone_cgrid_export(tmp_path: Path) -> None:
    pts = geometric_spacing(h_start=0.01, total_length=5.0, growth_rate=1.2)
    assert pts[0] == 0.0
    assert pts[-1] == pytest.approx(1.0)
    assert np.all(np.diff(pts) > 0)

    with pytest.raises(ValueError, match="growth_rate"):
        geometric_spacing(0.01, 5.0, 1.0)

    y_low_re = first_layer_from_yplus(1e5, 1.0, 1.0)
    y_high_re = first_layer_from_yplus(1e7, 1.0, 1.0)
    assert 0.0 < y_high_re < y_low_re

    ff = build_farfield_curve(x_te=1.0, x_center=0.25, radius=10.0, num_upper=15, num_lower=9)
    assert ff.shape == (23, 2)
    assert ff[14, 0] == pytest.approx(0.25 - 10.0)
    assert ff[14, 1] == pytest.approx(0.0, abs=1e-12)

    cfg = MeshConfig(fineness=0.5, first_layer_height=first_layer_from_yplus(3e6, 1.0, 1.0))
    geom = create_airfoil("NACA0012", cfg)
    mesh = generate_mesh(geom, cfg)
    metrics = compute_mesh_metrics(mesh)
    assert metrics["total_cells"] > 100
    assert metrics["min_angle"] > 10.0
    assert metrics["max_skewness"] < 0.9

    su2_out = tmp_path / "mesh.su2"
    vtk_out = tmp_path / "mesh.vts"
    export_su2_mesh(mesh, su2_out)
    export_vtk_mesh(mesh, vtk_out)
    assert "MARKER_TAG= airfoil" in su2_out.read_text(encoding="utf-8")
    assert vtk_out.is_file()


def test_su2_and_xfoil_template_rendering(tmp_path: Path) -> None:
    low_m_sst = Case("NACA0012", aoa=4.0, mach=0.15, reynolds=3e6, su2_config="default", project_dir=tmp_path)
    cfg_low = generate_su2_config(low_m_sst)
    assert "SOLVER= RANS" in cfg_low
    assert "SLOPE_LIMITER_FLOW= NONE" in cfg_low
    assert "LOW_MACH_CORR= NO" in cfg_low
    assert "REF_AREA= 1.0" in cfg_low

    sep_cfg = generate_su2_config(
        Case("NACA4412", aoa=13.87, mach=0.09, reynolds=1.52e6, su2_config="separated", project_dir=tmp_path)
    )
    assert "SLOPE_LIMITER_FLOW= VAN_ALBADA_EDGE" in sep_cfg
    assert "ENTROPY_FIX_COEFF= 1E-5" in sep_cfg

    inc_cfg = generate_su2_config(
        Case("NACA0012", aoa=4.0, mach=0.15, reynolds=3e6, su2_config="incompressible", project_dir=tmp_path)
    )
    assert "SOLVER= INC_RANS" in inc_cfg
    assert "CONV_NUM_METHOD_FLOW= FDS" in inc_cfg
    assert "SLOPE_LIMITER_FLOW= VAN_ALBADA_EDGE" in inc_cfg

    low_m_tr = Case("NACA0012", aoa=4.0, mach=0.1, reynolds=3e5, su2_config="transition", project_dir=tmp_path)
    cfg_tr = generate_su2_config(low_m_tr)
    assert "SOLVER= INC_RANS" in cfg_tr
    assert "CONV_NUM_METHOD_FLOW= FDS" in cfg_tr
    assert "KIND_TRANS_MODEL= LM" in cfg_tr
    assert "MUSCL_TURB= YES" in cfg_tr

    xf_high_aoa = Case("NACA0012", aoa=10.0, mach=0.15, reynolds=3e6, su2_config="default", project_dir=tmp_path)
    xf_cmd_trip = _generate_xfoil_commands(xf_high_aoa)
    assert "XTR 0.05 0.05" in xf_cmd_trip
    assert "ASEQ 0 8.00 2" in xf_cmd_trip
    assert xf_cmd_trip.strip().endswith("QUIT")

    xf_cmd_lm = _generate_xfoil_commands(low_m_tr)
    assert "N 4.3" in xf_cmd_lm


def test_convergence_telemetry_and_transition_metrics(tmp_path: Path) -> None:
    case = Case("NACA0012", aoa=4.0, mach=0.1, reynolds=3e5, project_dir=tmp_path, save_contours=False)
    case.setup()

    pd.DataFrame(
        {
            "Inner_Iter": [0, 1, 2],
            "rms[P]": [-3.0, -6.2, -9.4],
            "CL": [0.1, 0.4, 0.5],
            "CD": [0.05, 0.01, 0.009],
            "CMz": [0.0, 0.01, 0.01],
        }
    ).to_csv(case.su2_dir / "history.csv", index=False)
    (case.su2_dir / "su2_log.txt").write_text("All convergence criteria satisfied.\n", encoding="utf-8")

    converged, iterations, final_rms = extract_convergence_telemetry(case)
    assert converged is True
    assert iterations == 3
    assert final_rms == pytest.approx(-9.4)

    (case.su2_dir / "su2_log.txt").write_text("Maximum number of iterations reached (ITER = 5000).\n", encoding="utf-8")
    converged2, _, _ = extract_convergence_telemetry(case)
    assert converged2 is False

    x = np.linspace(0.0, 1.0, 101)
    cf = np.where((x >= 0.25) & (x <= 0.40), -0.001, 0.004 * (1.0 - 0.3 * x))
    df_upper_sst = pd.DataFrame({"x": x, "y": 0.05, "cp": -0.5, "yplus": 0.5, "cf": cf, "source": "SU2", "surface": "upper"})
    df_lower = pd.DataFrame({"x": x, "y": -0.05, "cp": 0.2, "yplus": 0.5, "cf": 0.003, "source": "SU2", "surface": "lower"})
    pd.concat([df_upper_sst, df_lower], ignore_index=True).to_csv(case.dir / "surface_data.csv", index=False)

    tr_sst = calculate_transition_and_separation(case)
    assert tr_sst is not None
    assert tr_sst["separation_upper_x"] == pytest.approx(0.25)
    assert tr_sst["transition_upper_x"] is None

    df_upper_lm = df_upper_sst.assign(LM_gamma=0.5)
    pd.concat([df_upper_lm, df_lower], ignore_index=True).to_csv(case.dir / "surface_data.csv", index=False)

    tr = calculate_transition_and_separation(case)
    assert tr is not None
    assert tr["separation_upper_x"] == pytest.approx(0.25)
    assert tr["transition_upper_x"] == pytest.approx(0.405)
    assert tr["reattachment_upper_x"] == pytest.approx(0.41)
    assert tr["transition_lower_x"] is None


def test_yaml_batch_and_results_round_trip(tmp_path: Path) -> None:
    cases = [
        Case("NACA0012", aoa=4.0, mach=0.15, reynolds=3e6, project_dir=tmp_path, save_contours=False),
        Case("NACA0012", aoa=0.0, mach=0.15, reynolds=3e6, project_dir=tmp_path, save_contours=False),
    ]
    yaml_path = tmp_path / "batch.yaml"
    cases_to_yaml(cases, yaml_path)
    loaded = cases_from_yaml(yaml_path)
    assert [c.aoa for c in loaded] == [0.0, 4.0]
    assert loaded[0].save_contours is False

    c0 = loaded[0]
    c0.setup()
    c0.results.success = True
    c0.results.converged = True
    c0.results.iterations = 420
    c0.results.final_rms = -9.1
    c0.results.save_to_yaml(c0.dir)

    reloaded = Case("NACA0012", aoa=0.0, mach=0.15, reynolds=3e6, project_dir=tmp_path)
    reloaded.results.load_from_yaml(reloaded.dir)
    assert reloaded.results.converged is True
    assert reloaded.results.iterations == 420
    assert reloaded.results.final_rms == pytest.approx(-9.1)


def test_xfoil_timeout_marks_unconverged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case = Case("NACA0012", aoa=15.0, mach=0.15, reynolds=6e6, project_dir=tmp_path)
    case.results.xfoil_converged = True

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="xfoil", timeout=30)

    monkeypatch.setattr("mikfoil.validation.xfoil.shutil.which", lambda _: "xfoil")
    monkeypatch.setattr("mikfoil.validation.xfoil.subprocess.run", raise_timeout)
    run_xfoil(case)
    assert case.results.xfoil_converged is False


def test_cambered_100c_mesh_quality() -> None:
    specs = [
        ("NACA0012", 6.0e6, 2.0, 0.015),
        ("NACA4412", 1.52e6, 2.0, 0.015),
        ("NACA6412", 3.0e6, 2.0, 0.015),
        (REPO_ROOT / "data/airfoil_data/sd7003.dat", 3.028e5, 1.0, 0.005),
    ]
    for airfoil, re, fine, smid in specs:
        cfg = MeshConfig(
            fineness=fine,
            s_mid=smid,
            domain_radius=100.0,
            wake_length=100.0,
            first_layer_height=first_layer_from_yplus(re, 0.5, 1.0),
        )
        geom = create_airfoil(airfoil, cfg)
        mesh = generate_mesh(geom, cfg)
        metrics = compute_mesh_metrics(mesh)
        assert metrics["min_angle"] >= 45.0, f"{airfoil} min_angle too low: {metrics['min_angle']}"
        assert metrics["max_skewness"] < 0.70, f"{airfoil} max_skewness too high: {metrics['max_skewness']}"
