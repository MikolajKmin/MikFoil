from dataclasses import asdict
from pathlib import Path

import yaml

from mikfoil.case import Case, MeshConfig


def cases_from_yaml(file_path: str | Path) -> list[Case]:
    """Reads a batch of cases. Settings outside the list of cases are used for every case that doesn't change them."""
    batch = yaml.safe_load(Path(file_path).read_text(encoding="utf-8"))
    case_list = batch.pop("cases")

    cases = []
    for case_settings in case_list:
        settings = {**batch, **case_settings}
        mesh_settings = {**batch.get("mesh_config", {}), **case_settings.get("mesh_config", {})}
        settings["mesh_config"] = MeshConfig(**{name: _to_number(value) for name, value in mesh_settings.items()})
        for name in ("aoa", "mach", "reynolds"):
            settings[name] = float(settings[name])
        cases.append(Case(**settings))

    return sorted(cases, key=lambda case: case.aoa)


def cases_to_yaml(cases: list[Case], output_path: str | Path) -> None:
    case_list = []
    for case in sorted(cases, key=lambda case: case.aoa):
        settings = asdict(case)
        del settings["results"]
        case_list.append({name: str(value) if isinstance(value, Path) else value for name, value in settings.items()})

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.dump({"cases": case_list}, sort_keys=False), encoding="utf-8")


def _to_number(value):
    """PyYAML reads numbers without a decimal point, such as 3e6, as text."""
    return float(value) if isinstance(value, str) else value
