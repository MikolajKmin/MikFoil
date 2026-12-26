import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import read_surface_data, save_surface_data
from mikfoil.validation.experimental import read_experimental_surface_data
from mikfoil.validation.xfoil import read_XFOIL_surface_data, run_xfoil


def perform_validation(case: Case) -> None:
    """Runs XFOIL and adds its pressure and friction, and those of the experiment, to surface_data.csv."""
    surface_data = [read_surface_data(case)]

    run_xfoil(case)
    if case.results.xfoil_converged:
        surface_data.append(read_XFOIL_surface_data(case))
    if case.experimental_data_file:
        surface_data.append(read_experimental_surface_data(case))

    save_surface_data(case, pd.concat(surface_data, ignore_index=True))
