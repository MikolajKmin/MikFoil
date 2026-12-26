from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import pyvista as pv

from mikfoil import Case, MeshConfig, create_airfoil, generate_mesh
from mikfoil.meshing import Mesh, plot_mesh
from mikfoil.postprocessing import plot_contour, plot_curves

COARSE = MeshConfig(fineness=0.3)


@pytest.fixture
def mesh() -> Mesh:
    return generate_mesh(create_airfoil("NACA2412", COARSE), COARSE)


def save_flow(case: Case, mesh: Mesh, mach: np.ndarray) -> None:
    """Writes the files that SU2 would write, with the given Mach number in every point."""
    case.setup()
    points = mesh.points.transpose(1, 0, 2).reshape(-1, 2)
    grid = mesh.to_pyvista()
    corners = np.array([grid.get_cell(i).point_ids for i in range(grid.n_cells)])
    cells = np.insert(corners, 0, 4, axis=1).ravel()
    volume = pv.UnstructuredGrid(cells, np.full(len(corners), pv.CellType.QUAD), np.insert(points, 2, 0.0, axis=1))
    volume["Mach"] = mach
    volume.save(case.su2_dir / "volume.vtu")
    airfoil = mesh.points[mesh.num_wake_pts - 1 :][: mesh.num_airfoil_pts, 0]
    pv.PolyData(np.insert(airfoil, 2, 0.0, axis=1)).cast_to_unstructured_grid().save(case.su2_dir / "surface.vtu")


def test_a_curve_keeps_its_data_and_options(tmp_path: Path) -> None:
    series = {"x": [0, 1, 2], "y": [3.0, 1.0, 2.0], "label": "SU2", "marker": "o"}
    panel = {"x_label": "x/c", "y_label": "cp", "series": [series], "invert_y": True}
    fig = plot_curves(panel, filepath=tmp_path / "new_folder" / "cp.png")

    (ax,) = fig.axes
    (line,) = ax.lines
    assert line.get_ydata().tolist() == [3.0, 1.0, 2.0]
    assert line.get_marker() == "o"
    assert ax.get_xlabel() == "x/c"
    assert ax.yaxis_inverted()
    assert ax.get_legend() is not None
    assert (tmp_path / "new_folder" / "cp.png").exists()
    assert series["x"] == [0, 1, 2]  # the dictionary can be used again
    assert plt.get_fignums() == []  # nothing stays open


def test_number_of_panels_has_to_match() -> None:
    panel = {"x_label": "x", "y_label": "y", "series": [{"x": [0, 1], "y": [0, 1]}]}
    assert len(plot_curves([panel, panel], cols=2).axes) == 2
    with pytest.raises(ValueError):
        plot_curves([panel, panel])


def test_meshes_are_compared_with_the_same_limits(mesh: Mesh) -> None:
    fig = plot_mesh({"One": mesh, "Two": mesh}, xlim=(0.0, 0.5), ylim=(-0.2, 0.2), cols=2)
    assert [ax.get_xlim() for ax in fig.axes] == [(0.0, 0.5)] * 2
    assert [ax.texts[0].get_text() for ax in fig.axes] == ["One", "Two"]
    assert len(fig.axes[0].collections[0].get_segments()) == mesh.num_points + mesh.num_layers


def test_contours_share_one_colour_scale(tmp_path: Path, mesh: Mesh) -> None:
    cases = {}
    for name, mach in (("Slow", 0.1), ("Fast", 0.3)):
        case = Case("NACA2412", 0.0, mach, 1e6, project_dir=tmp_path)
        x = mesh.points[:, :, 0].T.ravel()
        save_flow(case, mesh, mach + 0.01 * np.clip(x, -1, 2))
        cases[name] = case

    fig = plot_contour(cases, "Mach", cols=2)
    slow, fast = (ax.collections[0] for ax in fig.axes[:2])
    assert slow.get_clim() == fast.get_clim()
    assert slow.levels[0] < 0.1
    assert fast.levels[-1] > 0.3
