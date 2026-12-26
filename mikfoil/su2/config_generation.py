import math
from pathlib import Path

from jinja2 import Template

from mikfoil.case import Case

SU2_CONFIGS = Path(__file__).parent / "core_configs"


def generate_su2_config(case: Case) -> str:
    return render_config(case.su2_config, SU2_CONFIGS, ".cfg", case)


def render_config(config: str | Path, builtin_dir: Path, extension: str, case: Case) -> str:
    """Fills a config template with the values of the case. The template is a built-in name or a path."""
    candidates = [builtin_dir / f"{config}{extension}", Path(config), Path(case.project_dir) / config]
    for path in candidates:
        if path.is_file():
            return Template(path.read_text(encoding="utf-8")).render(case=case, math=math)

    raise FileNotFoundError(f"Config '{config}' not found. Searched: {', '.join(str(path) for path in candidates)}")
