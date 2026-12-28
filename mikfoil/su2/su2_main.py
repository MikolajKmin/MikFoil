import os
import shutil
import subprocess
import time
from pathlib import Path

from mikfoil.case import Case
from mikfoil.data_management.history_data import read_su2_results
from mikfoil.su2.config_generation import generate_su2_config
from mikfoil.su2.restart_selection import get_best_restart_file

WINDOWS_MPIEXEC = r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
MAX_DEFAULT_PROCS = 6


def run_cfd(case: Case) -> None:
    """Writes the SU2 config, runs SU2 in the case folder and reads the forces."""
    restart_file = get_best_restart_file(case) if case.restart else None
    if restart_file is not None:
        shutil.copy2(restart_file, case.su2_dir / "restart.dat")

    # Without a case to start from, SU2 starts from uniform flow.
    config = generate_su2_config(case, restart=restart_file is not None)
    (case.su2_dir / "config.cfg").write_text(config, encoding="utf-8")

    start_time = time.time()
    run_su2(case.su2_dir, case.n_procs)

    read_su2_results(case)
    case.results.success = True
    case.results.execution_time = time.time() - start_time
    case.results.su2_config = str(case.su2_config)
    case.results.save_to_yaml(case.dir)
    if not case.results.converged:
        print(
            f"Warning: '{case.name}' did not converge in {case.results.iterations} iterations "
            f"(final RMS = {case.results.final_rms:.2f})."
        )


def run_su2(folder: Path, n_procs: int | None = None) -> None:
    """Runs SU2 with config.cfg from the folder. What it prints goes to su2_log.txt."""
    command = [*find_su2_command(n_procs), "config.cfg"]
    with open(folder / "su2_log.txt", "w", encoding="utf-8") as log_file:
        subprocess.run(command, cwd=folder, check=True, stdout=log_file, stderr=subprocess.STDOUT)


def find_su2_command(n_procs: int | None) -> list[str]:
    """Finds SU2, and mpiexec if it should run in parallel."""
    su2_path = os.getenv("SU2_CFD_PATH") or shutil.which("SU2_CFD")
    if not su2_path and os.getenv("SU2_RUN"):
        su2_path = shutil.which("SU2_CFD", path=os.environ["SU2_RUN"])
    if not su2_path:
        raise FileNotFoundError("SU2_CFD not found. Set SU2_CFD_PATH or SU2_RUN, or add it to PATH.")

    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    if not mpiexec and Path(WINDOWS_MPIEXEC).is_file():
        mpiexec = WINDOWS_MPIEXEC

    # SU2 for Windows comes with and without MPI. Without it, mpiexec would start the same run several times.
    su2_has_mpi = os.name != "nt" or b"msmpi.dll" in Path(su2_path).read_bytes()
    can_run_parallel = mpiexec is not None and su2_has_mpi

    if n_procs is None:
        half_of_cores = max(1, (os.cpu_count() or 2) // 2)
        n_procs = min(MAX_DEFAULT_PROCS, half_of_cores) if can_run_parallel else 1
    if n_procs == 1:
        return [su2_path]
    if not can_run_parallel:
        raise RuntimeError("n_procs above 1 needs mpiexec and an MPI build of SU2_CFD.")
    return [mpiexec, "-n", str(n_procs), su2_path]
