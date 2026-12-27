import shutil
from dataclasses import replace

from mikfoil.case import Case, MeshConfig
from mikfoil.data_management.surface_data import read_SU2_surface_data, save_surface_data
from mikfoil.geometry.geometry_main import create_airfoil, is_file_airfoil
from mikfoil.geometry.geometry_types import AirfoilGeometry
from mikfoil.geometry.selig_format import export_selig_dat
from mikfoil.meshing.mesh_export import export_su2_mesh
from mikfoil.meshing.mesh_math import first_layer_from_yplus
from mikfoil.meshing.mesh_metrics import compute_mesh_metrics
from mikfoil.meshing.mesh_types import Mesh
from mikfoil.meshing.mesh_visualisation import plot_mesh
from mikfoil.meshing.meshing_main import generate_mesh
from mikfoil.postprocessing.contour_plots import create_contours
from mikfoil.postprocessing.history_plots import plot_convergence
from mikfoil.postprocessing.surface_plots import create_comparison_plots, create_surface_plots
from mikfoil.postprocessing.transition_metrics import calculate_transition_and_separation
from mikfoil.su2.su2_main import run_cfd
from mikfoil.validation.experimental import compute_experimental_cp_rmse
from mikfoil.validation.validation_main import perform_validation


def execute_case(case: Case) -> None:
    """Runs a case from the airfoil to the plots. A mesh or SU2 result already in the folder is used again."""
    case.setup()
    case.record_inputs()
    case.results.load_from_yaml(case.dir)

    if not case.mesh_path.exists():
        prepare_mesh(case)
    if not case.results.success:
        run_cfd(case)
    postprocess_case(case)


def prepare_geometry(case: Case) -> AirfoilGeometry:
    """Creates the airfoil for the mesh and writes the .dat file for XFOIL."""
    case.setup()
    dat_file = case.dir / f"{case.airfoil_name}.dat"
    if is_file_airfoil(case.airfoil):
        shutil.copy2(case.airfoil, dat_file)
    else:
        # XFOIL has a limit of 495 points, so it always gets the default spacing.
        xfoil_geometry = create_airfoil(case.airfoil, MeshConfig(chord=case.mesh_config.chord))
        export_selig_dat(xfoil_geometry, case.airfoil_name, dat_file)

    return create_airfoil(case.airfoil, case.mesh_config)


def prepare_mesh(case: Case) -> Mesh:
    """Creates the mesh, its pictures and its quality metrics."""
    mesh_config = case.mesh_config
    if case.target_y_plus is not None:
        first_layer_height = first_layer_from_yplus(case.reynolds, case.target_y_plus, mesh_config.chord)
        mesh_config = replace(mesh_config, first_layer_height=first_layer_height)

    mesh = generate_mesh(prepare_geometry(case), mesh_config)
    export_su2_mesh(mesh, case.mesh_path)
    chord = mesh_config.chord
    near = {"xlim": (-0.5 * chord, 1.5 * chord), "ylim": (-0.5 * chord, 0.5 * chord)}
    plot_mesh(mesh, **near, filepath=case.contours_dir / "mesh_near.png")
    plot_mesh(mesh, filepath=case.contours_dir / "mesh_far.png")

    metrics = compute_mesh_metrics(mesh)
    case.results.mesh_number_of_cells = metrics["total_cells"]
    case.results.mesh_min_angle = metrics["min_angle"]
    case.results.mesh_max_skewness = metrics["max_skewness"]
    case.results.save_to_yaml(case.dir)
    return mesh


def postprocess_case(case: Case) -> None:
    """Reads the SU2 surface, runs XFOIL, adds the experiment, and saves the plots and results."""
    surface_data = read_SU2_surface_data(case)
    save_surface_data(case, surface_data)
    case.results.y_plus_mean = float(surface_data["yplus"].mean())
    case.results.y_plus_max = float(surface_data["yplus"].max())
    transition = calculate_transition_and_separation(surface_data, "upper")
    case.results.upper_transition_x = transition["transition"]
    case.results.upper_separation_x = transition["separation"]
    case.results.upper_reattachment_x = transition["reattachment"]

    perform_validation(case)
    case.results.cp_rmse_su2 = compute_experimental_cp_rmse(case, "SU2")
    case.results.cp_rmse_xfoil = compute_experimental_cp_rmse(case, "xfoil")
    case.results.save_to_yaml(case.dir)

    create_plots(case)
    if case.save_contours:
        create_contours(case)


def create_plots(case: Case) -> None:
    create_surface_plots(case)
    create_comparison_plots(case)
    plot_convergence(case)
