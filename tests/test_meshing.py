from pathlib import Path

import numpy as np
import pytest

from mikfoil import (
    MeshConfig,
    create_airfoil,
    export_su2_mesh,
    export_vtk_mesh,
    first_layer_from_yplus,
    generate_mesh,
)
from mikfoil.meshing.farfield_mesh import build_farfield_curve
from mikfoil.meshing.mesh_math import geometric_spacing
from mikfoil.meshing.mesh_metrics import compute_mesh_metrics

SD7003 = Path(__file__).parents[1] / "data" / "airfoil_data" / "sd7003.dat"


def test_geometric_spacing() -> None:
    points = geometric_spacing(first_cell=0.01, total_length=5.0, growth_rate=1.2)
    cells = np.diff(points)
    assert points[0] == 0.0
    assert points[-1] == pytest.approx(1.0)
    assert cells[0] == pytest.approx(0.01 / 5.0)
    assert np.allclose(cells[1:] / cells[:-1], cells[1] / cells[0])
    assert 1.0 < cells[1] / cells[0] <= 1.2

    with pytest.raises(ValueError, match="growth_rate"):
        geometric_spacing(0.01, 5.0, 1.0)


def test_farfield_is_a_line_a_semicircle_and_a_line() -> None:
    points = build_farfield_curve(x_te=1.0, x_center=0.25, radius=10.0, num_upper=15, num_lower=9)
    assert points.shape == (23, 2)
    assert points[0] == pytest.approx([1.0, 10.0])
    assert points[14] == pytest.approx([-9.75, 0.0])
    assert points[-1] == pytest.approx([1.0, -10.0])


@pytest.mark.parametrize("use_normals", [True, False])
@pytest.mark.parametrize("fineness", [0.5, 1.0])
def test_first_layer_height_does_not_depend_on_fineness(use_normals: bool, fineness: float) -> None:
    config = MeshConfig(use_normals=use_normals, fineness=fineness, first_layer_height=1e-5)
    mesh = generate_mesh(create_airfoil("NACA2412", config), config)
    leading_edge = mesh.points[:, 0, 0].argmin()
    first_cell = mesh.points[leading_edge, 1] - mesh.points[leading_edge, 0]
    assert np.linalg.norm(first_cell) == pytest.approx(1e-5, rel=0.02)


@pytest.mark.parametrize(
    "airfoil, reynolds, fineness, s_mid",
    [
        ("NACA0012", 6.0e6, 2.0, 0.015),
        ("NACA4412", 1.52e6, 2.0, 0.015),
        ("NACA6412", 3.0e6, 2.0, 0.015),
        (SD7003, 3.028e5, 1.0, 0.005),
    ],
)
def test_mesh_quality(airfoil: str | Path, reynolds: float, fineness: float, s_mid: float) -> None:
    first_layer_height = first_layer_from_yplus(reynolds, y_plus=0.5, chord=1.0)
    config = MeshConfig(fineness=fineness, s_mid=s_mid, first_layer_height=first_layer_height)
    metrics = compute_mesh_metrics(generate_mesh(create_airfoil(airfoil, config), config))
    assert metrics["min_angle"] >= 45.0
    assert metrics["max_skewness"] < 0.70


def test_round_back_needs_leaning_growth_vectors(tmp_path: Path) -> None:
    angle = np.linspace(0.0, 2.0 * np.pi, 361)
    circle = np.column_stack([0.5 + 0.5 * np.cos(angle), 0.5 * np.sin(angle)])
    np.savetxt(tmp_path / "cylinder.dat", circle, header="Cylinder", comments="", fmt="%.8f")

    min_angle = {}
    for te_angle in [45.0, 90.0]:
        config = MeshConfig(first_layer_height=0.01, s_le=0.02, s_mid=0.02, s_te=0.02, te_angle=te_angle)
        mesh = generate_mesh(create_airfoil(tmp_path / "cylinder.dat", config), config)
        min_angle[te_angle] = compute_mesh_metrics(mesh)["min_angle"]
    assert min_angle[45.0] > 35.0
    assert min_angle[90.0] < 5.0


def test_mesh_files(tmp_path: Path) -> None:
    config = MeshConfig(fineness=0.5)
    mesh = generate_mesh(create_airfoil("NACA0012", config), config)
    export_vtk_mesh(mesh, tmp_path / "mesh.vts")
    export_su2_mesh(mesh, tmp_path / "mesh.su2")
    assert (tmp_path / "mesh.vts").is_file()

    lines = (tmp_path / "mesh.su2").read_text(encoding="utf-8").splitlines()
    headers = dict(line.split("= ") for line in lines if "=" in line and "MARKER" not in line)
    num_cells = (mesh.num_points - 1) * (mesh.num_layers - 1)
    num_nodes = mesh.num_points * mesh.num_layers - mesh.num_wake_pts  # the wake line is shared
    assert int(headers["NELEM"]) == num_cells
    assert int(headers["NPOIN"]) == num_nodes

    cells = np.array([line.split()[1:] for line in lines[2 : 2 + num_cells]], dtype=int)
    assert set(cells.ravel()) == set(range(num_nodes))

    airfoil_start = lines.index("MARKER_TAG= airfoil") + 2
    airfoil_lines = lines[airfoil_start : airfoil_start + mesh.num_airfoil_pts - 1]
    airfoil_edges = np.array([line.split()[1:] for line in airfoil_lines], dtype=int)
    assert airfoil_edges[0, 0] == airfoil_edges[-1, 1]  # closed at the trailing edge
