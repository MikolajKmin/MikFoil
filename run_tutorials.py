import subprocess
import sys

notebooks = [
    "tutorials/01_Meshing_NACA_airfoils.ipynb",
    "tutorials/02_Meshing_imported_airfoils.ipynb",
    "tutorials/03_Running_simulations.ipynb",
    "tutorials/04_Meshing_algorithm.ipynb",
    "tutorials/05_Running_simulations_in_batches.ipynb",
    "tutorials/06_AOA_sweep.ipynb",
    "tutorials/07_Validating_with_experimental_data.ipynb",
    "tutorials/08_Laminar_to_turbulent_transition.ipynb",
    "tutorials/09_Custom_configs.ipynb",
]

for nb in notebooks:
    print(f"Running {nb}...")
    result = subprocess.run([
        "uv", "run", "python", "-m", "nbconvert",
        "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=-1", "--inplace", nb
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"ERROR running {nb}:")
        print(result.stdout)
        print(result.stderr)
        sys.exit(1)
    else:
        print(f"SUCCESS: {nb}")

print("All notebooks executed successfully.")
