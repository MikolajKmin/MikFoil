import pyvista as pv

from mikfoil.case import Case


def create_contours(case: Case) -> None:
    vtu_path = case.su2_dir / "volume.vtu"
    if not vtu_path.exists():
        return

    chord = case.mesh_config.chord
    volume_mesh = pv.read(str(vtu_path))
    bounds = [-0.5 * chord, 1.5 * chord, -0.5 * chord, 0.5 * chord, -1.0, 1.0]
    near_field = volume_mesh.clip_box(bounds, invert=False)

    scalars_to_plot = [
        "Mach",
        "Pressure",
        "Eddy_Viscosity",
        "Nu_Tilde",
        "LM_gamma",
        "LM_gamma_eff",
        "LM_gamma_sep",
        "Turb_Kin_Energy",
    ]

    mesh_viewer = pv.Plotter(off_screen=True)
    for scalar in scalars_to_plot:
        if scalar in volume_mesh.array_names:
            mesh_viewer.clear()
            mesh_viewer.add_mesh(near_field, scalars=scalar, cmap="viridis", show_edges=False)
            mesh_viewer.view_xy()
            mesh_viewer.screenshot(case.contours_dir / f"contour_{scalar.lower()}.png")
    mesh_viewer.close()
    pv.close_all()



