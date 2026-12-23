import math

import pandas as pd
import pytest

from mikfoil.case import Case
from mikfoil.data_management.history_data import (
    extract_convergence_telemetry,
    extract_force_stationarity,
)
from mikfoil.validation.experimental import (
    compute_experimental_cp_rmse,
    read_experimental_surface_data,
)


def test_history_telemetry_worst_residual_and_stationarity(tmp_path):
    case = Case(airfoil="NACA0012", aoa=4.0, mach=0.15, reynolds=3e6, project_dir=tmp_path)
    case.setup()
    pd.DataFrame(
        {
            "Inner_Iter": [0, 1, 2, 3],
            "rms[Rho]": [-5.0, -7.0, -9.0, -10.0],
            "rms[RhoU]": [-4.0, -6.0, -8.0, -8.5],
            "CL": [0.40, 0.42, 0.44, 0.44],
            "CD": [0.012, 0.010, 0.009, 0.009],
        }
    ).to_csv(case.su2_dir / "history.csv", index=False)
    (case.su2_dir / "su2_log.txt").write_text("All convergence criteria satisfied.\n", encoding="utf-8")

    converged, iters, final_rms = extract_convergence_telemetry(case)
    assert converged is True
    assert iters == 4
    assert final_rms == pytest.approx(-8.5)

    cl_std, cd_std = extract_force_stationarity(case, window=2)
    assert cl_std == pytest.approx(0.0)
    assert cd_std == pytest.approx(0.0)


def test_force_stationarity_single_row_is_nan(tmp_path):
    case = Case(airfoil="NACA0012", aoa=0.0, mach=0.15, reynolds=1e6, project_dir=tmp_path)
    case.setup()
    pd.DataFrame({"Inner_Iter": [0], "rms[Rho]": [-9.0], "CL": [0.0], "CD": [0.008]}).to_csv(
        case.su2_dir / "history.csv", index=False
    )

    cl_std, cd_std = extract_force_stationarity(case)
    assert math.isnan(cl_std)
    assert math.isnan(cd_std)


def test_compute_experimental_cp_rmse_upper_only_and_closed_loop(tmp_path):
    case = Case(airfoil="NACA0012", aoa=10.0, mach=0.16, reynolds=2.88e6, project_dir=tmp_path)
    case.setup()
    assert compute_experimental_cp_rmse(case) == (None, None)

    rows = [
        {"x": 0.0, "y": 0.0, "cp": 1.0, "cf": 0.0, "yplus": 1.0, "surface": "upper", "source": "SU2"},
        {"x": 0.5, "y": 0.05, "cp": -1.0, "cf": 0.003, "yplus": 1.1, "surface": "upper", "source": "SU2"},
        {"x": 1.0, "y": 0.0, "cp": 0.0, "cf": 0.001, "yplus": 0.9, "surface": "upper", "source": "SU2"},
        {"x": 0.0, "y": 0.0, "cp": 1.0, "cf": 0.0, "yplus": 1.0, "surface": "lower", "source": "SU2"},
        {"x": 1.0, "y": 0.0, "cp": 0.0, "cf": 0.001, "yplus": 0.9, "surface": "lower", "source": "SU2"},
        {"x": 0.0, "y": 0.0, "cp": 1.0, "cf": 0.0, "yplus": None, "surface": "upper", "source": "xfoil"},
        {"x": 1.0, "y": 0.0, "cp": 0.0, "cf": 0.001, "yplus": None, "surface": "upper", "source": "xfoil"},
        {"x": 0.5, "y": None, "cp": -0.8, "cf": None, "yplus": None, "surface": "upper", "source": "EXPERIMENT"},
        {"x": 0.5, "y": None, "cp": 0.3, "cf": None, "yplus": None, "surface": "lower", "source": "EXPERIMENT"},
    ]
    pd.DataFrame(rows).to_csv(case.dir / "surface_data.csv", index=False)

    rmse_su2, rmse_xf = compute_experimental_cp_rmse(case)
    # SU2 upper at x=0.5 is -1.0 vs -0.8 (err=0.2); lower linear interp at x=0.5 is 0.5 vs 0.3 (err=0.2).
    assert rmse_su2 == pytest.approx(0.2)
    # xfoil only has upper surface: linear interp at x=0.5 is 0.5 vs -0.8 (err=1.3).
    assert rmse_xf == pytest.approx(1.3)


def test_read_experimental_drops_missing_dash_markers(tmp_path):
    csv_path = tmp_path / "exp.csv"
    csv_path.write_text(",0.703\n0.8,0.1\n0.0,-0.5\n0.32,--\n0.6,0.2\n", encoding="utf-8")
    case = Case(
        airfoil="NACA0012",
        aoa=0.0,
        mach=0.703,
        reynolds=3.79e6,
        experimental_data_file=csv_path,
        project_dir=tmp_path,
    )
    df = read_experimental_surface_data(case)
    assert len(df) == 3
    assert df["cp"].dtype.kind == "f"


def test_default_xfoil_trips_non_transition_configs(tmp_path):
    from mikfoil.validation.xfoil import _generate_xfoil_commands

    for cfg_ref in ("default", "separated", str(tmp_path / "custom_sst.cfg")):
        c = Case("NACA0012", aoa=4.0, mach=0.15, reynolds=3e6, su2_config=cfg_ref, project_dir=tmp_path)
        assert "XTR 0.05 0.05" in _generate_xfoil_commands(c)

    c_tr = Case("NACA0012", aoa=4.0, mach=0.1, reynolds=3e5, su2_config="transition", project_dir=tmp_path)
    assert "N 4.3" in _generate_xfoil_commands(c_tr)

    c_4412 = Case(
        "NACA4412",
        aoa=13.87,
        mach=0.09,
        reynolds=1.52e6,
        xfoil_config="tripped_naca4412",
        project_dir=tmp_path,
    )
    assert "XTR 0.025 0.103" in _generate_xfoil_commands(c_4412)
