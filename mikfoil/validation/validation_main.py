import pandas as pd

from mikfoil.case import Case
from mikfoil.data_management.surface_data import add_surface_data
from mikfoil.validation.experimental import read_experimental_surface_data
from mikfoil.validation.xfoil import read_XFOIL_surface_data, run_xfoil


def perform_validation(case: Case) -> None:
    run_xfoil(case)

    frames = []
    if case.results.xfoil_converged:
        frames.append(read_XFOIL_surface_data(case))

    if case.experimental_data_file:
        frames.append(read_experimental_surface_data(case))

    if frames:
        add_surface_data(case, pd.concat(frames, ignore_index=True))
