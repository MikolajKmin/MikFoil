from pathlib import Path

from mikfoil.case import Case


def create_validation_cases(folder: str | Path) -> list[Case]:
    """Creates a case for every measurement in a folder with the file names of the ASPIRE database."""
    files = sorted(Path(folder).rglob("*.csv"))
    return [read_validation_case(file) for file in files if "coordinates" not in file.stem]


def read_validation_case(file: str | Path) -> Case:
    """Reads the conditions from a name such as 'NACA 0012_Am2.0_M0.3_Re3e6_A_TM100526.csv', where m is a minus."""
    file = Path(file)
    airfoil, conditions = file.stem.split("_A", maxsplit=1)
    aoa, conditions = conditions.split("_M", maxsplit=1)
    mach, conditions = conditions.split("_Re", maxsplit=1)
    reynolds = conditions.split("_")[0]

    return Case(
        airfoil=airfoil.replace(" ", "_"),
        aoa=float(aoa.replace("m", "-")),
        mach=float(mach),
        reynolds=float(reynolds),
        experimental_data_file=file.resolve(),
    )
