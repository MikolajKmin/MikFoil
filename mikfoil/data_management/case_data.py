import yaml
from dataclasses import asdict
from pathlib import Path

from mikfoil.case import Case, MeshConfig


def cases_from_yaml(file_path: Path) -> list[Case]:
    with open(file_path, "r", encoding="utf-8") as file:
        yaml_data = yaml.safe_load(file) or {}

    mesh_config_batch = yaml_data.get("mesh_config", {})
    su2_config_batch = yaml_data.get("su2_config", "default")

    cases = []
    for case_yaml in yaml_data.get("cases", []):
        case_data = dict(case_yaml)
        case_data.pop("results", None)
        mesh_kwargs = {**mesh_config_batch, **case_data.pop("mesh_config", {})}
        # PyYAML reads numbers such as 3e6 as text.
        mesh_config = MeshConfig(**{k: float(v) if isinstance(v, str) else v for k, v in mesh_kwargs.items()})
        su2_config_case = case_data.pop("su2_config", su2_config_batch)

        case = Case(
            airfoil=case_data.pop("airfoil"),
            aoa=float(case_data.pop("aoa")),
            mach=float(case_data.pop("mach")),
            reynolds=float(case_data.pop("reynolds")),
            mesh_config=mesh_config,
            su2_config=su2_config_case,
            **case_data,
        )
        cases.append(case)

    cases.sort(key=lambda case: case.aoa)
    return cases


def cases_to_yaml(cases: list[Case], output_path: Path) -> None:
    sorted_cases = sorted(cases, key=lambda case: case.aoa)

    cases_list = []
    for case in sorted_cases:
        case_dict = asdict(case)
        case_dict.pop("results", None)
        for k, v in case_dict.items():
            if isinstance(v, Path):
                case_dict[k] = str(v)
        cases_list.append(case_dict)

    batch_dict = {
        "mesh_config": {},
        "su2_config": "default",
        "cases": cases_list,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, mode="w", encoding="utf-8") as file:
        yaml.dump(batch_dict, file, default_flow_style=False, sort_keys=False)
