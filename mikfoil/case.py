from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class MeshConfig:
    """Settings of the mesh. Spacings are for fineness 1 and in chords."""
    use_normals: bool = True  # lines follow the growth vectors, otherwise they are straight
    fineness: float = 1.0  # one number that makes the whole mesh finer or coarser
    domain_radius: float = 100.0  # [chords]
    wake_length: float = 100.0  # [chords]
    chord: float = 1.0  # [m]
    first_layer_height: float = 0.001  # [m], calculated from target_y_plus when a Case is run

    # Spacing along the airfoil. It changes linearly over the first and the last 20% of the surface.
    s_le: float = 0.00025  # leading edge, short because pressure changes quickly there
    s_mid: float = 0.03  # middle, use less if something small happens there, such as a separation bubble
    s_te: float = 0.001  # trailing edge, a longer one makes lift too high

    radial_growth_rate: float = 1.1  # away from the airfoil, affects drag the most
    wake_growth_rate: float = 1.25  # along the wake, hardly affects the forces


@dataclass
class Results:
    """Everything a run gives as a single number or flag. Saved as case_data.yaml."""
    success: bool = False  # SU2 finished
    converged: bool | None = None  # SU2 met its convergence criteria
    iterations: int | None = None
    final_rms: float | None = None  # worst residual of the flow equations, log10
    xfoil_converged: bool = False
    execution_time: float = 0.0  # [s]
    su2_config: str | None = None

    cl: float | None = None
    cd: float | None = None
    cm: float | None = None  # positive nose-up
    cl_std100: float | None = None  # standard deviation over the last 100 iterations
    cd_std100: float | None = None
    y_plus_mean: float | None = None
    y_plus_max: float | None = None
    cp_rmse_su2: float | None = None  # difference from the measured pressure
    cp_rmse_xfoil: float | None = None

    xfoil_cl: float | None = None
    xfoil_cd: float | None = None
    xfoil_cm: float | None = None
    xfoil_top_xtr: float | None = None
    xfoil_bot_xtr: float | None = None

    mesh_number_of_cells: int | None = None
    mesh_min_angle: float | None = None  # [deg]
    mesh_max_skewness: float | None = None

    upper_transition_x: float | None = None
    upper_separation_x: float | None = None
    upper_reattachment_x: float | None = None

    def save_to_yaml(self, case_dir: Path) -> None:
        data = {name: value for name, value in asdict(self).items() if value is not None}
        (case_dir / "case_data.yaml").write_text(yaml.dump(data, sort_keys=False), encoding="utf-8")

    def load_from_yaml(self, case_dir: Path) -> None:
        file = case_dir / "case_data.yaml"
        if not file.exists():
            return

        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        for result in fields(self):
            if result.name in data:
                setattr(self, result.name, data[result.name])


@dataclass
class Case:
    """One simulation: its settings, its folder and its results."""
    airfoil: str | Path  # NACA name or a file with coordinates
    aoa: float  # [deg]
    mach: float
    reynolds: float

    mesh_config: MeshConfig = field(default_factory=MeshConfig)
    target_y_plus: float | None = 1.0  # None uses first_layer_height from mesh_config

    su2_config: str | Path = "default"  # name of a built-in config or a path
    xfoil_config: str | Path = "default"
    experimental_data_file: str | Path | None = None

    restart: bool = False  # start from the nearest finished case in the same project
    n_procs: int | None = None
    save_contours: bool = True

    project_dir: str | Path = field(default_factory=Path.cwd)
    suffix: str = ""  # added to the folder name

    results: Results = field(default_factory=Results, init=False)

    def __post_init__(self):
        self.project_dir = Path(self.project_dir)

    @property
    def airfoil_name(self) -> str:
        return Path(self.airfoil).stem

    @property
    def name(self) -> str:
        mantissa, exponent = f"{self.reynolds:.3e}".split("e")
        reynolds = f"{float(mantissa):g}e{int(exponent):02d}"
        name = f"{self.airfoil_name}_AoA_{self.aoa:g}_M_{self.mach:g}_Re_{reynolds}"
        return f"{name}_{self.suffix}" if self.suffix else name

    @property
    def cases_dir(self) -> Path:
        return Path(self.project_dir) / "cases"

    @property
    def dir(self) -> Path:
        return self.cases_dir / self.name

    @property
    def su2_dir(self) -> Path:
        return self.dir / "su2"

    @property
    def validation_dir(self) -> Path:
        return self.dir / "validation"

    @property
    def plots_dir(self) -> Path:
        return self.dir / "plots"

    @property
    def contours_dir(self) -> Path:
        return self.dir / "contours"

    @property
    def mesh_path(self) -> Path:
        return self.su2_dir / "mesh.su2"

    def setup(self) -> None:
        """Creates the folders of the case."""
        for folder in (self.su2_dir, self.validation_dir, self.plots_dir, self.contours_dir):
            folder.mkdir(parents=True, exist_ok=True)

    def record_inputs(self) -> None:
        """Saves the settings in case_inputs.yaml, or stops if the folder holds a run with other settings."""
        inputs = {
            "airfoil": str(self.airfoil),
            "aoa": float(self.aoa),
            "mach": float(self.mach),
            "reynolds": float(self.reynolds),
            "mesh_config": asdict(self.mesh_config),
            "target_y_plus": self.target_y_plus,
            "su2_config": str(self.su2_config),
            "xfoil_config": str(self.xfoil_config),
        }
        file = self.dir / "case_inputs.yaml"
        if not file.exists():
            file.write_text(yaml.dump(inputs, sort_keys=False), encoding="utf-8")
            return

        stored = yaml.safe_load(file.read_text(encoding="utf-8"))
        changed = [name for name, value in inputs.items() if stored.get(name) != value]
        if changed:
            raise ValueError(
                f"'{self.dir}' already holds a run with different {', '.join(changed)}. "
                "Give this case its own suffix or project_dir."
            )
