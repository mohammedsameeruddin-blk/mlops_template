from pathlib import Path

from ruamel.yaml import YAML


def experiment_tracking_table(yaml: YAML, path: Path) -> str:
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.load(stream)
    tables = {
        action["functions"]["kwargs"]["experiment_details"]
        for action in config.get("actions", [])
        if action.get("functions", {}).get("kwargs", {}).get("experiment_details")
    }
    if len(tables) != 1:
        raise ValueError(
            f"Expected one experiment tracking table in {path}, found {len(tables)}"
        )
    table = tables.pop()
    if not isinstance(table, str):
        raise TypeError(f"Experiment tracking table in {path} must be a string")
    return table
