"""Dataset root and source-path resolution for the local and Kaggle profiles.

Roots come from `configs/data.yaml` (located relative to this file, never the current
working directory). Manifest paths are source-relative and use forward slashes. A profile
may declare explicit prefix rewrites for datasets whose mounted layout adds wrapper
folders (RIM-ONE-DL on Kaggle):

    prefix_maps:
      kaggle:
        rimone_dl:
          "RIM-ONE_DL_images/": "RIM-ONE_DL_images/RIM-ONE_DL_images/"

Resolution never searches the filesystem: a path either maps to exactly one existing file
or raises `PathResolutionError`. If both the rewritten and the unmapped path exist, the
layout is ambiguous and resolution fails.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data.yaml"
DATASETS = ("chaksu", "refuge2", "origa", "papila", "acrima", "rimone_dl")
PROFILES = ("local", "kaggle")


class PathResolutionError(RuntimeError):
    """A root or source path is missing, ambiguous or malformed."""


@dataclass(frozen=True)
class DataRoots:
    profile: str
    roots: dict[str, Path]
    prefix_maps: dict[str, dict[str, str]] = field(default_factory=dict)

    def root(self, dataset: str) -> Path:
        if dataset not in self.roots:
            raise PathResolutionError(f"dataset {dataset!r} has no root in profile {self.profile!r}")
        return self.roots[dataset]

    def check_roots(self, datasets: tuple[str, ...] = DATASETS) -> None:
        missing = [f"{d}: {self.roots.get(d)}" for d in datasets if d not in self.roots or not self.roots[d].is_dir()]
        if missing:
            raise PathResolutionError(f"profile {self.profile!r}: missing dataset roots: {missing}")

    def candidate(self, dataset: str, relative_path: str) -> Path:
        """Mapped absolute path without touching the filesystem."""
        rel = _validate_relative(relative_path)
        for prefix, replacement in self.prefix_maps.get(dataset, {}).items():
            if rel.startswith(prefix):
                rel = replacement + rel[len(prefix):]
                break
        return self.root(dataset) / Path(*PurePosixPath(rel).parts)

    def resolve(self, dataset: str, relative_path: str) -> Path:
        """Absolute path of an existing source file; raises if missing or ambiguous."""
        mapped = self.candidate(dataset, relative_path)
        unmapped = self.root(dataset) / Path(*PurePosixPath(_validate_relative(relative_path)).parts)
        if mapped != unmapped and mapped.is_file() and unmapped.is_file():
            raise PathResolutionError(
                f"{dataset}: ambiguous layout, both {mapped} and {unmapped} exist for {relative_path!r}")
        if not mapped.is_file():
            raise PathResolutionError(f"{dataset}: source file not found: {relative_path!r} -> {mapped}")
        return mapped


def _validate_relative(relative_path: str) -> str:
    if not relative_path:
        raise PathResolutionError("empty relative path")
    if "\\" in relative_path:
        raise PathResolutionError(f"backslash in manifest path {relative_path!r}; use forward slashes")
    p = PurePosixPath(relative_path)
    if p.is_absolute() or ".." in p.parts or relative_path.startswith(("/", "~")) or ":" in p.parts[0]:
        raise PathResolutionError(f"manifest path must be source-relative: {relative_path!r}")
    return relative_path


def load_data_roots(profile: str | None = None, config_path: Path | str | None = None) -> DataRoots:
    """Profile from the argument, else the DATA_PROFILE environment variable, else 'local'."""
    profile = profile or os.environ.get("DATA_PROFILE", "local")
    if profile not in PROFILES:
        raise PathResolutionError(f"unknown data profile {profile!r}; expected one of {PROFILES}")
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if profile not in config:
        raise PathResolutionError(f"{path}: no {profile!r} profile")
    roots = {}
    for dataset, value in config[profile].items():
        if not isinstance(value, str) or "<" in value:
            raise PathResolutionError(f"{path}: {profile}.{dataset} is not a configured path: {value!r}")
        roots[dataset] = Path(value)
    prefix_maps = (config.get("prefix_maps") or {}).get(profile) or {}
    for dataset, mapping in prefix_maps.items():
        for prefix, replacement in mapping.items():
            if not (prefix.endswith("/") and replacement.endswith("/")):
                raise PathResolutionError(f"prefix map entries must end with '/': {prefix!r} -> {replacement!r}")
    return DataRoots(profile=profile, roots=roots, prefix_maps=prefix_maps)
