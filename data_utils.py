"""Shared dataset path helpers used by public DICI entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from config import CAUSAL_DATASETS, DATA_ROOT, GWAS_DATASETS, PROJECT_ROOT


def resolve_data_path(path: str | Path) -> Path:
    """Resolve a project-relative path without depending on the shell cwd."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def require_files(paths: Iterable[str | Path]) -> list[Path]:
    """Return resolved files, raising one actionable error for missing inputs."""
    resolved = [resolve_data_path(path) for path in paths]
    missing = [path for path in resolved if not path.is_file()]
    if missing:
        details = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Required DICI input file(s) not found:\n{details}")
    return resolved


def causal_dataset_config(name: str) -> dict:
    try:
        return CAUSAL_DATASETS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown causal-discovery dataset: {name}") from exc


def causal_input_paths(name: str, subdataset: str | None = None) -> list[Path]:
    """Return required raw inputs for the selected causal-discovery run."""
    key = name.lower()
    config = causal_dataset_config(key)
    if key == "fmri":
        selected = subdataset or "sim1"
        if selected not in config["subdatasets"]:
            raise ValueError(f"FMRI subdataset must be one of {config['subdatasets']}")
        paths = [config["data_dir"] / selected / "raw.csv"]
        repeat_dir = config["data_dir"] / selected / "repeats"
        if repeat_dir.is_dir():
            paths.append(repeat_dir / "repeat_01.csv")
        return paths
    if key == "dream4":
        return [config["expression_dir"], config["gold_dir"]]
    if key == "hela":
        selected = subdataset or "hela_01"
        if selected not in config["subdatasets"]:
            raise ValueError(f"HeLa subdataset must be one of {config['subdatasets']}")
        return [config["data_dir"] / f"{selected}.csv"]
    if key == "irma":
        selected = subdataset or "switch_on"
        if selected not in config["subdatasets"]:
            raise ValueError(f"IRMA subdataset must be one of {config['subdatasets']}")
        return [config["data_dir"] / f"IRMA_{selected}.txt", config["truth_file"]]
    return [config["data_file"]]


def validate_inputs(paths: Iterable[str | Path]) -> None:
    """Validate files and directories before launching a long-running job."""
    missing = []
    for path in paths:
        resolved = resolve_data_path(path)
        if not resolved.exists():
            missing.append(resolved)
    if missing:
        details = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Required DICI input(s) not found:\n{details}")


def gwas_input_path(target: str) -> Path:
    try:
        return GWAS_DATASETS[target.lower()]["data_file"]
    except KeyError as exc:
        raise ValueError(f"Unknown GWAS target: {target}") from exc


def perturbation_input_paths() -> tuple[Path, Path]:
    root = DATA_ROOT / "perturbseq"
    return root / "DixitRegev2016.h5ad", root / "cell_metadata.csv"
