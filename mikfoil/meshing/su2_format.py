from pathlib import Path

import numpy as np
from mikfoil.meshing.mesh_types import Mesh

SU2_QUAD_TYPE = 9
SU2_LINE_TYPE = 3

def build_quad_elements(num_points: int, num_layers: int) -> np.ndarray:
    point_indices = np.arange(num_points - 1)
    layer_indices = np.arange(num_layers - 1)
    
    point_grid, layer_grid = np.meshgrid(point_indices, layer_indices, indexing='ij')
    
    node_bottom_left = point_grid * num_layers + layer_grid
    node_bottom_right = (point_grid + 1) * num_layers + layer_grid
    node_top_right = (point_grid + 1) * num_layers + (layer_grid + 1)
    node_top_left = point_grid * num_layers + (layer_grid + 1)
    
    quads = np.column_stack((
        np.full(node_bottom_left.size, SU2_QUAD_TYPE),
        node_bottom_left.flatten(),
        node_bottom_right.flatten(),
        node_top_right.flatten(),
        node_top_left.flatten()
    ))
    
    return quads

def build_boundary_edges(grid: Mesh) -> dict[str, np.ndarray]:
    num_points = grid.num_points
    num_layers = grid.num_layers
    nw = grid.num_wake_pts
    na = grid.num_airfoil_pts
    
    start_idx = nw - 1
    airfoil_pts = np.arange(start_idx, start_idx + na - 1)
    airfoil_n1 = airfoil_pts * num_layers
    airfoil_n2 = (airfoil_pts + 1) * num_layers
    airfoil_edges = np.column_stack((
        np.full(airfoil_n1.size, SU2_LINE_TYPE),
        airfoil_n1,
        airfoil_n2
    ))
    
    point_indices = np.arange(num_points - 1)
    farfield_n1 = point_indices * num_layers + (num_layers - 1)
    farfield_n2 = (point_indices + 1) * num_layers + (num_layers - 1)
    farfield_edges = np.column_stack((
        np.full(farfield_n1.size, SU2_LINE_TYPE),
        farfield_n1,
        farfield_n2
    ))
    
    layer_indices = np.arange(num_layers - 1)
    
    wake_out_upper_n1 = 0 * num_layers + layer_indices + 1
    wake_out_upper_n2 = 0 * num_layers + layer_indices
    wake_out_upper_edges = np.column_stack((
        np.full(wake_out_upper_n1.size, SU2_LINE_TYPE),
        wake_out_upper_n1,
        wake_out_upper_n2
    ))
    
    wake_out_lower_n1 = (num_points - 1) * num_layers + layer_indices
    wake_out_lower_n2 = (num_points - 1) * num_layers + (layer_indices + 1)
    wake_out_lower_edges = np.column_stack((
        np.full(wake_out_lower_n1.size, SU2_LINE_TYPE),
        wake_out_lower_n1,
        wake_out_lower_n2
    ))
    
    farfield_combined = np.vstack([
        farfield_edges,
        wake_out_upper_edges,
        wake_out_lower_edges
    ])
    
    return {
        "airfoil": airfoil_edges,
        "farfield": farfield_combined
    }

def export_su2_mesh(grid: Mesh, filepath: str | Path) -> None:
    num_points = grid.num_points
    num_layers = grid.num_layers
    total_nodes = num_points * num_layers
    flat_coords = grid.points.reshape(total_nodes, 2)

    node_ids = np.arange(total_nodes)
    w = np.arange(grid.num_wake_pts)
    idx_upper = w * num_layers
    idx_lower = (num_points - 1 - w) * num_layers
    node_ids[idx_lower] = node_ids[idx_upper]

    unique_ids, unique_indices, inverse = np.unique(node_ids, return_index=True, return_inverse=True)

    quads = build_quad_elements(num_points, num_layers)
    quads[:, 1:] = inverse[quads[:, 1:]]

    boundaries = build_boundary_edges(grid)
    airfoil_edges = boundaries["airfoil"]
    farfield_combined = boundaries["farfield"]
    airfoil_edges[:, 1:] = inverse[airfoil_edges[:, 1:]]
    farfield_combined[:, 1:] = inverse[farfield_combined[:, 1:]]

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("NDIME= 2\n")
        f.write(f"NELEM= {len(quads)}\n")
        np.savetxt(f, quads, fmt="%d")

        f.write(f"NPOIN= {len(unique_ids)}\n")
        points_export = np.column_stack((flat_coords[unique_indices], np.arange(len(unique_ids))))
        np.savetxt(f, points_export, fmt=["%.10f", "%.10f", "%d"])

        f.write("NMARK= 2\n")
        f.write("MARKER_TAG= airfoil\n")
        f.write(f"MARKER_ELEMS= {len(airfoil_edges)}\n")
        np.savetxt(f, airfoil_edges, fmt="%d")

        f.write("MARKER_TAG= farfield\n")
        f.write(f"MARKER_ELEMS= {len(farfield_combined)}\n")
        np.savetxt(f, farfield_combined, fmt="%d")
