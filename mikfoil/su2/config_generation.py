import math
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from mikfoil.case import Case


def render_config_template(
    config_ref: str | Path,
    core_dir: Path,
    extension: str,
    project_dir: str | Path,
    case: Case,
    extra_globals: dict | None = None,
) -> str:
    """Renders a named built-in template or user-provided template path with Jinja2."""
    config_input = str(config_ref)
    core_file = core_dir / f"{config_input}.{extension}"
    config_path = Path(config_input)
    project_relative = Path(project_dir) / config_input

    if core_file.is_file():
        target = core_file
    elif config_path.is_file():
        target = config_path
    elif project_relative.is_file():
        target = project_relative
    else:
        raise FileNotFoundError(
            f"Could not find {extension.upper()} template '{config_ref}'. "
            f"Searched built-in '{core_file}', path '{config_path}', and '{project_relative}'."
        )

    env = Environment(loader=FileSystemLoader(str(target.parent)))
    if extra_globals:
        env.globals.update(extra_globals)

    return env.get_template(target.name).render(case=case)


def generate_su2_config(case: Case) -> str:
    core_dir = Path(__file__).resolve().parent / "core_configs"
    return render_config_template(
        config_ref=case.su2_config,
        core_dir=core_dir,
        extension="cfg",
        project_dir=case.project_dir,
        case=case,
        extra_globals={"math": math},
    )
