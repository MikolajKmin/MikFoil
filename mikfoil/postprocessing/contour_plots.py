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


def create_contours(case: Case) -> None:
    """Saves a picture of the flow around the airfoil for every variable that the SU2 config calculated."""
    chord = case.mesh_config.chord
    volume = pv.read(case.su2_dir / "volume.vtu")
    near_field = volume.clip_box([-0.5 * chord, 1.5 * chord, -0.5 * chord, 0.5 * chord, -1.0, 1.0], invert=False)

    plotter = pv.Plotter(off_screen=True)
    for variable in VARIABLES:
        if variable in volume.array_names:
            plotter.clear()
            plotter.add_mesh(near_field, scalars=variable, cmap="turbo")
            plotter.view_xy()
            plotter.screenshot(case.contours_dir / f"contour_{variable.lower()}.png")
    plotter.close()
