from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Case:
    airfoil: str | Path
    aoa: float
    mach: float
    reynolds: float

    mesh_config: 'MeshConfig' = field(default_factory=lambda: MeshConfig())

    su2_config: str | Path = "default"
    target_y_plus: float | None = 1.0

    # SU2 (default, incompressible, transition)
    restart: bool = False
    n_procs: int | None = None
    save_contours: bool = True

    # XFoil parameters
    xfoil_config: str | Path = "default"

    # Other variables to define
    project_dir: Path | str = field(default_factory=Path.cwd)
    suffix: str = ""
    experimental_data_file: Path | str | None = None

    # Results and state
    results: 'Results' = field(default_factory=lambda: Results(), init=False)

    def __post_init__(self):
        """So both pathlib Paths and strings work"""
        if isinstance(self.project_dir, str):
            self.project_dir = Path(self.project_dir)
        if isinstance(self.experimental_data_file, str):
            self.experimental_data_file = Path(self.experimental_data_file)

    @property
    def airfoil_name(self) -> str:
        return Path(self.airfoil).stem

    @property
    def name(self) -> str:
        mantissa, exponent = f"{self.reynolds:.3e}".split("e")
        re_formatted = f"{float(mantissa):g}e{int(exponent):02d}"
        base_name = f"{self.airfoil_name}_AoA_{self.aoa:g}_M_{self.mach:g}_Re_{re_formatted}"

        if not self.suffix:
            return base_name

        return f"{base_name}_{self.suffix}"

    @property
    def cases_dir(self) -> Path:
        return self.project_dir / "cases"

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
        self.su2_dir.mkdir(parents=True, exist_ok=True)
        self.validation_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.contours_dir.mkdir(parents=True, exist_ok=True)

    def record_inputs(self) -> None:
        """Writes the settings that define the result, or stops if the folder holds a run with other settings."""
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
        inputs_file = self.dir / "case_inputs.yaml"
        if inputs_file.exists():
            stored = yaml.safe_load(inputs_file.read_text(encoding="utf-8"))
            changed = [key for key, value in inputs.items() if stored.get(key) != value]
            if changed:
                raise ValueError(
                    f"'{self.dir}' already holds a run with different {', '.join(changed)}. "
                    "Give this case its own suffix or project_dir."
                )
            return

        inputs_file.write_text(yaml.dump(inputs, sort_keys=False), encoding="utf-8")

    def write_config(self, content: str) -> None:
        self.setup()
        config_path = self.su2_dir / "config.cfg"
        config_path.write_text(content, encoding="utf-8")


@dataclass
class MeshConfig:
    """Structural parameters and resolution of the generated mesh."""
    use_normals: bool = True
    fineness: float = 1.0
    domain_radius: float = 100.0
    wake_length: float = 100.0
    chord: float = 1.0
    first_layer_height: float = 0.001

    s_le: float = 0.001
    s_mid: float = 0.015
    s_te: float = 0.005

    radial_growth_rate: float = 1.15
    wake_growth_rate: float = 1.12


@dataclass
class Results:
    """Stores all output metrics and state flags generated during execution."""
    success: bool = False
    converged: bool | None = None
    iterations: int | None = None
    final_rms: float | None = None
    xfoil_converged: bool = False
    execution_time: float = 0.0
    su2_config: str | None = None

    cl: float | None = None
    cd: float | None = None
    cm: float | None = None
    cl_std100: float | None = None
    cd_std100: float | None = None
    y_plus_mean: float | None = None
    y_plus_max: float | None = None
    cp_rmse_su2: float | None = None
    cp_rmse_xfoil: float | None = None

    xfoil_cl: float | None = None
    xfoil_cd: float | None = None
    xfoil_cm: float | None = None
    xfoil_top_xtr: float | None = None
    xfoil_bot_xtr: float | None = None

    mesh_number_of_cells: int | None = None
    mesh_min_angle: float | None = None
    mesh_max_skewness: float | None = None

    upper_transition_x: float | None = None
    upper_separation_x: float | None = None
    upper_reattachment_x: float | None = None

    def save_to_yaml(self, case_dir: Path) -> None:
        data = {k: v for k, v in asdict(self).items() if v is not None}
        case_data_file = case_dir / "case_data.yaml"
        case_data_file.write_text(yaml.dump(data, default_flow_style=False, sort_keys=False), encoding="utf-8")

    def load_from_yaml(self, case_dir: Path) -> None:
        case_data_file = case_dir / "case_data.yaml"
        if not case_data_file.exists():
            return

        data = yaml.safe_load(case_data_file.read_text(encoding="utf-8")) or {}
        for result_field in fields(self):
            if result_field.name in data:
                setattr(self, result_field.name, data[result_field.name])
