# MikFoil

MikFoil is a Python library that automates the repeatable parts of 2D airfoil CFD: meshing, running [SU2](https://su2code.github.io/), postprocessing, and comparison with XFOIL and experiments. Every setting stays in plain Python and plain-text SU2 configs, so you can see and change what is being solved.

![Mesh around NACA 23012](docs/assets/mesh_near.png)
![Mach number around NACA 23012](docs/assets/contour_mach.png)

## What it does

- **Meshing:** structured C-grids for NACA 4- and 5-digit airfoils or any `.dat` file, with the first layer sized for a target y+. Can be used on its own.
- **Simulation:** fills a readable SU2 config template from a `Case` and runs it.
- **Batches:** a sweep is a `for` loop over `Case` objects, or a YAML file.
- **Results:** every case gets its own folder with the mesh, config, logs, surface data, plots and a summary, including whether the run converged.

## Installation

```bash
pip install git+https://github.com/MikolajKmin/MikFoil.git
```

For the tutorials, clone the repository and install the extra packages:

```bash
git clone https://github.com/MikolajKmin/MikFoil.git
cd MikFoil
pip install -e ".[tutorials]"
```

The solvers are installed separately:

- **SU2 (needed for simulations):** install [SU2 v8](https://su2code.github.io/download.html) and add its `bin/` folder to `PATH`, or set `SU2_CFD_PATH`. An MPI build runs in parallel when `mpiexec` is available.
- **XFOIL (optional):** add `xfoil` to `PATH` or set `XFOIL_PATH`. Without it the comparison is skipped. On Linux, XFOIL needs a display; on a server, run it under `xvfb`.

## Usage

### One case

```python
from mikfoil import Case, execute_case

case = Case(airfoil="NACA2412", aoa=2.0, mach=0.15, reynolds=1e6)
execute_case(case)

print(case.results.cl, case.results.cd, case.results.converged)
```

### A sweep

```python
import copy

for aoa in [0, 2, 4, 6, 8]:
    new_case = copy.deepcopy(case)
    new_case.aoa = aoa
    execute_case(new_case)
```

A finished case is not run again. If you change a setting that is not part of the folder name, such as the mesh, give the case a `suffix`; MikFoil stops rather than mixing two setups in one folder.

### Only the mesh

```python
from mikfoil import MeshConfig, create_airfoil, export_su2_mesh, first_layer_from_yplus, generate_mesh

config = MeshConfig(first_layer_height=first_layer_from_yplus(3e6, y_plus=1.0, chord=1.0))
airfoil = create_airfoil("NACA 0012", config)
export_su2_mesh(generate_mesh(airfoil, config), "naca0012.su2")
```

## SU2 configs

| `su2_config` | Solver | Use |
|---|---|---|
| `default` | compressible RANS, SST | attached subsonic flow |
| `separated` | compressible RANS, SST, limiter on | strong separation |
| `incompressible` | incompressible RANS, SST | low Mach number |
| `transition` | incompressible RANS, SST + Langtry-Menter | laminar-turbulent transition at low Mach number |

To use your own, copy one of the [templates](mikfoil/su2/core_configs), edit it and pass its path as `su2_config`.

## Limits

Steady 2D RANS on single-element airfoils. Open trailing edges are closed. Results past stall should not be trusted, and `converged` should be checked before using any number.

## Tutorials

The notebooks in [`tutorials/`](tutorials) go step by step from meshing (1, 2, 4) and single runs (3) to batches (5), polars (6), comparison with experiments (7), transition (8) and custom configs (9).

## Tests

```bash
pip install pytest
pytest
```

## License

MIT. SU2 and XFOIL are separate programs with their own licenses.
