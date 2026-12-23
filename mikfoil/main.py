from dataclasses import replace
from pathlib import Path
import shutil

from mikfoil.case import Case, MeshConfig
from mikfoil.data_management.history_data import (
    extract_aero_coefficients,
    extract_convergence_telemetry,
    extract_force_stationarity,
)
from mikfoil.data_management.surface_data import read_SU2_surface_data, read_surface_data, save_surface_data
from mikfoil.geometry.geometry_main import create_airfoil, is_file_airfoil
from mikfoil.geometry.geometry_types import AirfoilGeometry
from mikfoil.geometry.selig_format import export_selig_dat
from mikfoil.meshing.mesh_math import first_layer_from_yplus
from mikfoil.meshing.mesh_metrics import compute_mesh_metrics
from mikfoil.meshing.mesh_types import Mesh
from mikfoil.meshing.mesh_visualisation import export_mesh_plot_far, export_mesh_plot_near
from mikfoil.meshing.meshing_main import generate_mesh
from mikfoil.meshing.su2_format import export_su2_mesh
from mikfoil.postprocessing.comparison_plots import plot_cf_comparison, plot_cp_comparison
from mikfoil.postprocessing.contour_plots import create_contours
from mikfoil.postprocessing.history_plots import plot_convergence
from mikfoil.postprocessing.surface_plots import plot_cf, plot_cp, plot_lm_gamma, plot_yplus
from mikfoil.postprocessing.transition_metrics import calculate_transition_and_separation
from mikfoil.su2.su2_main import run_cfd
from mikfoil.validation.experimental import compute_experimental_cp_rmse
from mikfoil.validation.validation_main import perform_validation
from mikfoil.validation.xfoil import read_xfoil_coefficients


def prepare_geometry(case: Case) -> AirfoilGeometry:
    """Generates normalized airfoil coordinates and exports the XFOIL .dat file."""
    case.setup()
    geometry = create_airfoil(case.airfoil, case.mesh_config)
    dat_target = case.dir / f"{case.airfoil_name}.dat"

    if is_file_airfoil(case.airfoil):
        shutil.copy2(Path(case.airfoil), dat_target)
    else:
        # Keep exported XFOIL coordinate count well below XFOIL's 495-panel node cap regardless of s_mid.
        xfoil_config = MeshConfig(chord=case.mesh_config.chord, fineness=1.0)
        xfoil_geom = create_airfoil(case.airfoil, xfoil_config)
        export_selig_dat(xfoil_geom, case.airfoil_name, dat_target)

    return geometry


def prepare_mesh(case: Case, geometry: AirfoilGeometry | None = None) -> Mesh:
    """Generates the C-grid mesh, exports SU2 geometry/plots, and records mesh quality metrics."""
    case.setup()
    if geometry is None:
        geometry = prepare_geometry(case)

    mesh_config = case.mesh_config
    if case.target_y_plus is not None:
        mesh_config = replace(
            mesh_config,
            first_layer_height=first_layer_from_yplus(case.reynolds, case.target_y_plus, mesh_config.chord),
        )

    mesh = generate_mesh(geometry, mesh_config)
    export_su2_mesh(mesh, str(case.mesh_path))
    export_mesh_plot_near(mesh, case.contours_dir / "mesh_near.png")
    export_mesh_plot_far(mesh, case.contours_dir / "mesh_far.png")

    metrics = compute_mesh_metrics(mesh)
    case.results.mesh_number_of_cells = metrics["total_cells"]
    case.results.mesh_min_angle = metrics["min_angle"]
    case.results.mesh_max_skewness = metrics["max_skewness"]
    case.results.save_to_yaml(case.dir)
    return mesh


def create_plots(case: Case) -> None:
    plot_cp(case)
    plot_cf(case)
    plot_yplus(case)
    plot_lm_gamma(case)
    plot_convergence(case)
    plot_cp_comparison(case)
    plot_cf_comparison(case)


def compile_case_data(case: Case) -> None:
    lift, drag, moment = extract_aero_coefficients(case)
    converged, iterations, final_rms = extract_convergence_telemetry(case)
    cl_std100, cd_std100 = extract_force_stationarity(case)
    case.results.su2_config = str(case.su2_config)
    case.results.converged = converged
    case.results.iterations = iterations
    case.results.final_rms = final_rms
    case.results.cl = lift
    case.results.cd = drag
    case.results.cm = moment
    case.results.cl_std100 = cl_std100
    case.results.cd_std100 = cd_std100

    if (case.dir / "surface_data.csv").exists():
        surface_df = read_surface_data(case)
        su2_yp = surface_df.loc[surface_df["source"] == "SU2", "yplus"].dropna()
        if not su2_yp.empty:
            case.results.y_plus_mean = float(su2_yp.mean())
            case.results.y_plus_max = float(su2_yp.max())
        cp_rmse_su2, cp_rmse_xfoil = compute_experimental_cp_rmse(case)
        case.results.cp_rmse_su2 = cp_rmse_su2
        case.results.cp_rmse_xfoil = cp_rmse_xfoil

    if case.results.xfoil_converged:
        xfoil_results = read_xfoil_coefficients(case)
        case.results.xfoil_cl = xfoil_results["xfoil_CL"]
        case.results.xfoil_cd = xfoil_results["xfoil_CD"]
        case.results.xfoil_cm = xfoil_results["xfoil_CM"]
        case.results.xfoil_top_xtr = xfoil_results["xfoil_top_Xtr"]
        case.results.xfoil_bot_xtr = xfoil_results["xfoil_bot_Xtr"]

    transition_data = calculate_transition_and_separation(case)
    if transition_data:
        case.results.upper_transition_x = transition_data["transition_upper_x"]
        case.results.upper_separation_x = transition_data["separation_upper_x"]
        case.results.upper_reattachment_x = transition_data["reattachment_upper_x"]

    case.results.save_to_yaml(case.dir)


def postprocess_case(case: Case) -> None:
    """Extracts CFD surface data, runs validation, generates plots/contours, and saves metrics."""
    save_surface_data(case, read_SU2_surface_data(case))
    perform_validation(case)
    create_plots(case)
    if case.save_contours:
        create_contours(case)
    compile_case_data(case)


def execute_case(case: Case) -> None:
    case.setup()
    case.results.load_from_yaml(case.dir)

    if not case.mesh_path.exists():
        prepare_mesh(case)

    run_cfd(case)
    if not case.results.success:
        return

    postprocess_case(case)
