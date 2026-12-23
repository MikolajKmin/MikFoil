# MikFoil

MikFoil is a Python library designed to automate the repeatable phases of 2D airfoil Computational Fluid Dynamics (CFD). It provides full control over modeling decisions while remaining incredibly easy to use.

![NACA 23012 Mesh](docs/assets/mesh_near.png)
![NACA 23012 Mach Contour](docs/assets/contour_mach.png)

## Core Capabilities

- **Custom Mesher:** Generates structured, mapped meshes for any airfoil (using NACA number or `.dat` files) in seconds. Mesh parameters are fully tunable.
- **Simulation Automation:** Automates CFD simulation setup and orchestration using the SU2 solver.
- **Batch Processing:** Scales seamlessly for large automated batches, mesh independence studies, and validating CFD models against experimental data.
- **Postprocessing & Validation:** Automates the most common airfoil postprocessing tasks and provides tools for quick result validation.

## Installation

Install directly from GitHub with [`uv`](https://docs.astral.sh/uv/) or `pip`:

```bash
pip install git+https://github.com/MikolajKmin/MikFoil.git
```

Or from a local clone (`uv` includes all core & notebook tutorial dependencies automatically via `uv sync --extra tutorials`):

```bash
git clone https://github.com/MikolajKmin/MikFoil.git
cd MikFoil
uv sync --extra tutorials
```

### External Solver Setup
- **SU2 (required for CFD):** Install [SU2 v8+](https://su2code.github.io/download.html) and add its `bin/` folder to `PATH` (or set `SU2_CFD_PATH`). Standard serial builds work out of the box (`n_procs=None`); if you install an MPI build with `mpiexec` / [MS-MPI](https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi) on Windows, MikFoil uses parallel execution automatically.
- **XFOIL (optional):** Add `xfoil` to `PATH` (or set `XFOIL_PATH`) to include XFOIL reference polars and $C_p$ curves alongside SU2; if absent, MikFoil skips XFOIL cleanly.

## Getting Started

Nine step-by-step Jupyter Notebook tutorials in [`tutorials/`](tutorials/) walk through standalone meshing, batch YAML workflows, sweeps, validation, transition modeling, and custom SU2 configs.

### Full CFD Pipeline

```python
from mikfoil import Case, execute_case

case = Case(
    airfoil="NACA2412",
    aoa=2.0,
    mach=0.15,
    reynolds=1e6,
)

# Generates C-grid mesh, runs SU2 + XFOIL, and exports plots/contours/metrics
execute_case(case)
```

### Standalone Mesher

```python
from mikfoil import MeshConfig, create_airfoil, export_su2_mesh, first_layer_from_yplus, generate_mesh

cfg = MeshConfig(fineness=1.0, first_layer_height=first_layer_from_yplus(3e6, y_plus=1.0, chord=1.0))
geom = create_airfoil("NACA 0012", cfg)
mesh = generate_mesh(geom, cfg)
export_su2_mesh(mesh, "naca0012.su2")
```
