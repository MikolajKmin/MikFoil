from pathlib import Path

import numpy as np

from mikfoil.meshing.mesh_types import Mesh

# Element types of the SU2 mesh format
SU2_LINE = 3
SU2_QUAD = 9


def export_vtk_mesh(mesh: Mesh, filepath: str | Path) -> None:
    """Writes a .vts file for ParaView."""
    mesh.to_pyvista().save(str(filepath))


def export_su2_mesh(mesh: Mesh, filepath: str | Path) -> None:
    """Writes the mesh with two boundaries: airfoil and farfield."""
    # node[i, j] is the number of the node at point i around the airfoil, in layer j.
    node = np.arange(mesh.num_points * mesh.num_layers).reshape(mesh.num_points, mesh.num_layers)

    # The upper and lower wake touch along the wake line, so both use the nodes of the upper one.
    wake = np.arange(mesh.num_wake_pts)
    node[mesh.num_points - 1 - wake, 0] = node[wake, 0]
    kept_nodes, node = np.unique(node, return_inverse=True)
    node = node.reshape(mesh.num_points, mesh.num_layers)
    coordinates = mesh.points.reshape(-1, 2)[kept_nodes]

    quads = np.column_stack([
        node[:-1, :-1].ravel(),
        node[1:, :-1].ravel(),
        node[1:, 1:].ravel(),
        node[:-1, 1:].ravel(),
    ])

    airfoil_start = mesh.num_wake_pts - 1
    airfoil_nodes = node[airfoil_start : airfoil_start + mesh.num_airfoil_pts, 0]
    boundaries = {
        "airfoil": _connect(airfoil_nodes[:-1], airfoil_nodes[1:]),
        "farfield": np.vstack([
            _connect(node[:-1, -1], node[1:, -1]),  # outer boundary
            _connect(node[0, 1:], node[0, :-1]),  # outlet above the wake
            _connect(node[-1, :-1], node[-1, 1:]),  # outlet below the wake
        ]),
    }
    write_su2_file(coordinates, quads, boundaries, filepath)


def write_su2_file(
    coordinates: np.ndarray, quads: np.ndarray, boundaries: dict[str, np.ndarray], filepath: str | Path
) -> None:
    """Writes the points, the four corners of every cell, and the edges of every boundary."""
    with open(filepath, "w", encoding="utf-8") as file:
        file.write(f"NDIME= 2\nNELEM= {len(quads)}\n")
        np.savetxt(file, quads, fmt=f"{SU2_QUAD} %d %d %d %d")

        file.write(f"NPOIN= {len(coordinates)}\n")
        np.savetxt(file, np.column_stack([coordinates, np.arange(len(coordinates))]), fmt="%.10f %.10f %d")

        file.write(f"NMARK= {len(boundaries)}\n")
        for name, edges in boundaries.items():
            file.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {len(edges)}\n")
            np.savetxt(file, edges, fmt=f"{SU2_LINE} %d %d")


def _connect(first_nodes: np.ndarray, second_nodes: np.ndarray) -> np.ndarray:
    return np.column_stack([first_nodes, second_nodes])
