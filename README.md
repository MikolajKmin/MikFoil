# MikFoil

MikFoil is a Python library that automates the repeatable parts of 2D airfoil CFD: meshing, running [SU2](https://su2code.github.io/), plotting, and comparison with XFOIL and experiments. It is a set of small tools rather than a finished program. A study is a short `for` loop, and every setting stays in plain Python and plain-text SU2 configs, so you can see and change what is being solved.

![Mesh around NACA 23012](docs/assets/mesh_near.png)
![Mach number around NACA 23012](docs/assets/contour_mach.png)

## What it does

- **Meshing:** structured C-grids for NACA 4- and 5-digit airfoils or any `.dat` file, with the first layer sized for a target y+. Can be used on its own.
- **Simulation:** fills a readable SU2 config template from a `Case` and runs it.
- **Studies:** a mesh study, a sweep or a comparison of models is a `for` loop over `Case` objects.
- **Comparison:** XFOIL runs for the same conditions, and measured pressure can be added to the same plots.

Each tool can be used alone or replaced. The mesher, for example, doesn't need SU2, and the functions inside it can be put together in a different way for a [flat plate](tutorials/07_Flat_plate.ipynb).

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

Everything that was used and calculated stays in one folder, so it can be opened and checked:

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

The same loop works for the angle of attack, the airfoil or the SU2 config. The folder name has the airfoil, angle, Mach and Reynolds number. If you change something else, give the case a `suffix`, because MikFoil stops rather than mixing two setups in one folder. A finished SU2 run is not repeated.

### Plots

Every case is plotted on its own when it finishes. To compare cases, or to draw something else, there are three functions. They all use the same style, and they only read finished results, so no simulation runs again.

```python
from mikfoil.meshing import plot_mesh
from mikfoil.postprocessing import plot_contour, plot_curves

plot_curves({
    "x_label": "Angle of attack [deg]",
    "y_label": "Lift coefficient",
    "series": [{"label": "SU2", "x": [case.aoa for case in cases], "y": [case.results.cl for case in cases], "marker": "o"}],
}, filepath="lift.png")

plot_contour({"Coarse": coarse_case, "Fine": fine_case}, "Mach", cols=2, filepath="mach.png")
plot_mesh({"Coarse": coarse_mesh, "Fine": fine_mesh}, xlim=(-0.1, 0.4), ylim=(-0.2, 0.2), cols=2, filepath="meshes.png")
```

Contours drawn together share one colour scale. All three return a matplotlib figure, which a notebook shows without a `filepath`.

### Only the mesh

```python
from mikfoil import MeshConfig, create_airfoil, export_su2_mesh, first_layer_from_yplus, generate_mesh

config = MeshConfig(first_layer_height=first_layer_from_yplus(3e6, y_plus=1.0, chord=1.0))
airfoil = create_airfoil("NACA 0012", config)
export_su2_mesh(generate_mesh(airfoil, config), "naca0012.su2")
```

### Default mesh

`fineness` is usually the only mesh setting you need. The spacing is small at the leading edge, where pressure changes quickly, and at the trailing edge, because it affects lift. It is larger in the middle of the airfoil, where little changes.

The defaults were chosen for low drag error with few cells. This is NACA 0012 at Mach 0.15 and a Reynolds number of 6 million, next to the codes listed by [NASA](https://tmbwg.github.io/turbmodels/naca0012_val_sst.html) with the same turbulence model:

| | Cells | CL at 10° | CD at 10° | CL at 15° | CD at 15° |
|---|---|---|---|---|---|
| `fineness=1` | 33 000 | 1.079 | 0.0126 | 1.494 | 0.0233 |
| `fineness=2` | 120 000 | 1.079 | 0.0124 | 1.503 | 0.0225 |
| NASA list | 230 000 | 1.077 to 1.084 | 0.0124 to 0.0125 | 1.507 to 1.511 | 0.0219 to 0.0228 |

This was checked only at low Mach numbers (0.09 and 0.15). Close to stall, `fineness=1` may not converge.

## SU2 configs

| `su2_config` | Solver | Use |
|---|---|---|
| `default` | compressible RANS, SST | attached subsonic flow |
| `separated` | compressible RANS, SST, limiter on | strong separation |
| `incompressible` | incompressible RANS, SST | low Mach number |
| `transition` | incompressible RANS, SST + Langtry-Menter | laminar-turbulent transition at low Mach number |

To use your own, copy one of the [templates](mikfoil/su2/core_configs), edit it and pass its path as `su2_config`.

## Limits

Steady 2D RANS on single-element airfoils. Open trailing edges are closed. Results past stall should not be trusted. Check `converged` before using any number.

## Tutorials

1. [Meshing](tutorials/01_Meshing.ipynb): NACA airfoils, airfoils from a file, export
2. [Meshing algorithm](tutorials/02_Meshing_algorithm.ipynb): how the mesh is made, step by step
3. [Running a simulation](tutorials/03_Running_a_simulation.ipynb): one case and its folder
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
