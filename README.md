# MikFoil

MikFoil is a Python library that automates the repeatable parts of 2D airfoil CFD: meshing, running [SU2](https://su2code.github.io/), plotting, and comparison with XFOIL and experiments. The modelling decisions stay with you, in plain Python settings and complete SU2 config files.

![Mesh around NACA 23012](docs/assets/mesh_near.png)
![Mach number around NACA 23012](docs/assets/contour_mach.png)

## What it does

- **Meshing:** structured C-grids for NACA 4- and 5-digit airfoils or any `.dat` file, with the first layer sized for a target y+.
- **Simulation:** takes a complete SU2 config, writes the values of the case into it and runs it.
- **Studies:** a mesh study, a sweep or a comparison of models is a `for` loop over `Case` objects.
- **Comparison:** XFOIL runs for the same conditions, and measured pressure can be added to the same plots.

Each part can be used alone. The mesher, for example, doesn't need SU2, and its functions can also mesh a [flat plate](tutorials/07_Flat_plate.ipynb).

## Installation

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

Everything that was used and calculated stays in one folder:

```
cases/NACA2412_AoA_2_M_0.15_Re_1e06/
    case_inputs.yaml     all settings of the case
    case_data.yaml       lift, drag, y+, run time, and whether the run converged
    surface_data.csv     pressure and friction from SU2, XFOIL and the experiment
    su2/                 mesh, SU2 config, solver log, convergence history, flowfield
    validation/          XFOIL commands, log and output, comparison plots
    plots/  contours/    pictures of the results and of the mesh
```

### A study

```python
import copy

for fineness in [0.5, 1, 1.5]:
    new_case = copy.deepcopy(case)
    new_case.mesh_config.fineness = fineness
    new_case.suffix = f"fineness_{fineness}"
    execute_case(new_case)
```

The same loop works for the angle of attack, the airfoil or the SU2 config. The folder name has the airfoil, angle, Mach and Reynolds number. If you change something else, give the case a `suffix`. A finished SU2 run is not repeated.

### Only the mesh

```python
from mikfoil import MeshConfig, create_airfoil, export_su2_mesh, first_layer_from_yplus, generate_mesh

config = MeshConfig(first_layer_height=first_layer_from_yplus(3e6, y_plus=1.0, chord=1.0))
airfoil = create_airfoil("NACA 0012", config)
export_su2_mesh(generate_mesh(airfoil, config), "naca0012.su2")
```

## SU2 configs

The [built-in configs](mikfoil/su2/core_configs) are complete SU2 files that also run without MikFoil. For every case MikFoil copies one and overwrites only the values in its first block, such as the Mach number and the angle of attack.

| `su2_config` | Solver | Use |
|---|---|---|
| `default` | compressible RANS, SST | attached subsonic flow |
| `separated` | compressible RANS, SST, limiter on | strong separation |
| `incompressible` | incompressible RANS, SST | low Mach number |
| `transition` | incompressible RANS, SST + Langtry-Menter | laminar-turbulent transition at low Mach number |

To use your own, copy one of them, edit it and pass its path as `su2_config`. XFOIL works the same way with [`xfoil_config`](mikfoil/validation/core_configs). Its `default` has the transition fixed at 5% of the chord, so use `xfoil_config="transition"` together with `su2_config="transition"`.

## Limits

Steady 2D RANS on single-element airfoils. The default mesh and config were tested at low Mach numbers (0.09 and 0.15). Open trailing edges are closed. Results past stall should not be trusted. Check `converged` before using any number.

## Tutorials

1. [Meshing](tutorials/01_Meshing.ipynb): NACA airfoils, airfoils from a file, export
2. [Meshing algorithm](tutorials/02_Meshing_algorithm.ipynb): how the mesh is made, step by step
3. [Running a simulation](tutorials/03_Running_a_simulation.ipynb): one case, its SU2 config and its folder
4. [Studies in loops](tutorials/04_Studies_in_loops.ipynb): mesh study, angle of attack sweep, batch from a file
5. [Comparing with experiments](tutorials/05_Comparing_with_experiments.ipynb): cases made from a folder of measurements
6. [Choosing the model](tutorials/06_Choosing_the_model.ipynb): laminar-turbulent transition and your own SU2 config
7. [Flat plate](tutorials/07_Flat_plate.ipynb): the same tools put together for another problem

## Tests

```bash
pip install pytest
pytest
```

## License

MIT. SU2 and XFOIL are separate programs with their own licenses.
