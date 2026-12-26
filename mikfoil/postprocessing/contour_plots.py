import pyvista as pv

from mikfoil.case import Case

VARIABLES = [
    "Mach",
    "Pressure",
    "Eddy_Viscosity",
    "Nu_Tilde",
    "LM_gamma",
    "LM_gamma_eff",
    "LM_gamma_sep",
    "Turb_Kin_Energy",
]

COLOR_BAR = {
    "position_x": 0.2,
    "position_y": 0.02,
    "width": 0.6,
    "height": 0.12,
    "n_labels": 4,
    "fmt": "%.3g",
    "title_font_size": 20,
    "label_font_size": 18,
}


def create_contours(case: Case) -> None:
    """Saves a picture of the flow around the airfoil for every variable that the SU2 config calculated."""
    chord = case.mesh_config.chord
    volume = pv.read(case.su2_dir / "volume.vtu")
    near_field = volume.clip_box([-0.5 * chord, 1.5 * chord, -0.5 * chord, 0.5 * chord, -1.0, 1.0], invert=False)

    for variable in VARIABLES:
        if variable not in volume.array_names:
            continue
        plotter = pv.Plotter(off_screen=True, window_size=(1200, 720))
        plotter.add_mesh(near_field, scalars=variable, cmap="turbo", lighting=False, scalar_bar_args=COLOR_BAR)
        plotter.view_xy()
        plotter.enable_parallel_projection()
        plotter.camera.focal_point = (0.5 * chord, -0.08 * chord, 0.0)
        plotter.camera.position = (0.5 * chord, -0.08 * chord, chord)
        plotter.camera.parallel_scale = 0.6 * chord  # half of the picture height
        plotter.screenshot(case.contours_dir / f"contour_{variable.lower()}.png")
        plotter.close()
