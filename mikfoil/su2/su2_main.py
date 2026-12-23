from dataclasses import replace
from pathlib import Path
import os
import shutil
import subprocess
import time

from mikfoil.case import Case
from mikfoil.data_management.history_data import extract_convergence_telemetry
from mikfoil.su2.config_generation import generate_su2_config
from mikfoil.su2.restart_selection import get_best_restart_file


def run_cfd(case: Case) -> None:
    """Executes the SU2 solver via CLI using compatible restart flowfields when available."""
    case.results.load_from_yaml(case.dir)
    if case.results.success:
        return

    case.setup()
    best_restart_file = get_best_restart_file(case)
    if best_restart_file is not None:
        shutil.copy2(best_restart_file, case.su2_dir / "restart.dat")

    render_case = replace(case, restart=best_restart_file is not None)
    case.write_config(generate_su2_config(render_case))

    su2_path = os.getenv("SU2_CFD_PATH") or shutil.which("SU2_CFD")
    if not su2_path and os.getenv("SU2_RUN"):
        su2_path = shutil.which("SU2_CFD", path=os.getenv("SU2_RUN"))

    if not su2_path:
        raise FileNotFoundError(
            "SU2_CFD executable not found. Set SU2_CFD_PATH or SU2_RUN, or add it to PATH."
        )

    log_path = case.su2_dir / "su2_log.txt"
    start_time = time.time()

    n_procs = case.n_procs or min(6, max(1, (os.cpu_count() or 2) // 2))
    su2_is_mpi = os.name != "nt" or b"msmpi.dll" in Path(su2_path).read_bytes()
    default_mpiexec = r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun") or (default_mpiexec if os.path.isfile(default_mpiexec) else None)
    if case.n_procs is not None and case.n_procs > 1 and (not mpiexec or not su2_is_mpi):
        raise RuntimeError("Parallel execution (n_procs > 1) requires an MPI build of SU2_CFD and mpiexec.")
    cmd = [mpiexec, "-n", str(n_procs), su2_path, "config.cfg"] if (n_procs > 1 and mpiexec and su2_is_mpi) else [su2_path, "config.cfg"]
    with open(log_path, "w", encoding="utf-8") as log_file:
        subprocess.run(
            cmd,
            cwd=str(case.su2_dir),
            check=True,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

    converged, iterations, final_rms = extract_convergence_telemetry(case)
    case.results.success = True
    case.results.converged = converged
    case.results.iterations = iterations
    case.results.final_rms = final_rms
    case.results.execution_time = time.time() - start_time
    case.results.su2_config = str(case.su2_config)
    if not converged:
        print(
            f"Warning: '{case.name}' reached {iterations} iterations without full SU2 convergence "
            f"(final RMS = {final_rms:.2f})."
        )
