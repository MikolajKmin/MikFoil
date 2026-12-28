"""
MikFoil doesn't build the SU2 setup. A config is a complete file that also runs without MikFoil. Only the lines that
belong to the case, such as the Mach number and the angle of attack, are overwritten.
"""

import math
import re
from pathlib import Path

from mikfoil.case import Case

SU2_CONFIGS = Path(__file__).parent / "core_configs"
AIR_DENSITY = 1.225  # [kg/m^3], the same as INC_DENSITY_INIT in the configs
SPEED_OF_SOUND = 340.29  # [m/s]


def generate_su2_config(case: Case, restart: bool = False) -> str:
    """Writes the values of the case into its SU2 config."""
    chord = case.mesh_config.chord
    aoa = math.radians(case.aoa)
    velocity = case.mach * SPEED_OF_SOUND
    viscosity = AIR_DENSITY * velocity * chord / case.reynolds

    config_file = find_config(case.su2_config, SU2_CONFIGS, ".cfg", case)
    config = config_file.read_text(encoding="utf-8")
    if not re.search(r"^(AOA|INC_VELOCITY_INIT)\s*=", config, flags=re.MULTILINE):
        raise ValueError(f"'{config_file}' needs a line with AOA or INC_VELOCITY_INIT to set the angle of attack.")

    return set_su2_values(config, {
        # Compressible solver
        "MACH_NUMBER": case.mach,
        "AOA": case.aoa,
        "REYNOLDS_NUMBER": case.reynolds,
        "REYNOLDS_LENGTH": chord,
        # Incompressible solver
        "INC_VELOCITY_INIT": f"( {velocity * math.cos(aoa):.6f}, {velocity * math.sin(aoa):.6f}, 0.00 )",
        "MU_CONSTANT": f"{viscosity:.6e}",
        # Both
        "REF_ORIGIN_MOMENT_X": 0.25 * chord,
        "REF_LENGTH": chord,
        "REF_AREA": chord,
        "RESTART_SOL": "YES" if restart else "NO",
    })


def set_su2_values(config: str, values: dict) -> str:
    """Overwrites options that are in the config. The ones that are not there are left out."""
    for option, value in values.items():
        config = re.sub(rf"^{option}\s*=.*$", f"{option}= {value}", config, flags=re.MULTILINE)
    return config


def find_config(config: str | Path, builtin_dir: Path, extension: str, case: Case) -> Path:
    """A config is a built-in name, a path, or a file in the project folder."""
    candidates = [builtin_dir / f"{config}{extension}", Path(config), Path(case.project_dir) / config]
    for path in candidates:
        if path.is_file():
            return path

    raise FileNotFoundError(f"Config '{config}' not found. Searched: {', '.join(str(path) for path in candidates)}")
