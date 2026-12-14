"""Resolve audited configuration aliases without maintaining duplicate files.

This module has no ROS, model, or hardware imports and also works from an sdist
where legacy symlink files are intentionally omitted.
"""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath

ALIAS_SCHEMA = "linker_config_path_aliases_v1"
ALIAS_MANIFEST = "configs/path_aliases.json"


def relative_path(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Configuration alias paths must be nonempty relative POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "." in path.parts or path.as_posix() != value:
        raise ValueError("Configuration alias paths must stay inside the source tree")
    return value


def load_path_aliases(root: Path) -> dict:
    root = root.resolve()
    manifest = root / ALIAS_MANIFEST
    if manifest.is_symlink():
        raise ValueError("The configuration alias manifest must be a regular file")
    data = json.loads(manifest.read_text())
    if data.get("schema") != ALIAS_SCHEMA:
        raise ValueError("Unsupported configuration alias manifest")
    for group in ("aliases", "source_links", "retired_field_stations"):
        table = data.get(group, {})
        if not isinstance(table, dict):
            raise ValueError("Alias manifest groups must be path mappings")
        for old, new in table.items():
            relative_path(old)
            relative_path(new)
            if old == new:
                raise ValueError("An alias cannot point to itself")
    aliases = data.get("aliases", {})
    if set(aliases) & set(aliases.values()):
        raise ValueError("Configuration alias chains are not supported")
    if set(aliases) & set(data.get("source_links", {})):
        raise ValueError("Configuration aliases and source links must not overlap")
    return data


def validate_path_aliases(root: Path) -> dict:
    """Canonical configs are the only real copies; missing old aliases are OK."""
    root = root.resolve()
    data = load_path_aliases(root)
    for old, new in data.get("aliases", {}).items():
        alias, canonical = root / old, root / new
        if not canonical.is_file() or canonical.is_symlink() or not canonical.resolve().is_relative_to(root):
            raise ValueError(f"Missing or noncanonical configuration target: {new}")
        if alias.is_symlink():
            target = os.readlink(alias)
            if os.path.isabs(target) or target != os.path.relpath(canonical, alias.parent):
                raise ValueError(f"Configuration alias has changed: {old}")
            if alias.resolve() != canonical.resolve():
                raise ValueError(f"Configuration alias escapes its canonical target: {old}")
        elif alias.exists():
            raise ValueError(f"Configuration conflict: {old} is a second real file; use the canonical {new}")
    return data


def resolve_config_path(path: str | Path) -> Path:
    """Use the canonical file's directory for all relative configuration fields."""
    path = Path(os.path.abspath(Path(path).expanduser()))
    for root in path.parents:
        if not (root / ALIAS_MANIFEST).exists():
            continue
        data = validate_path_aliases(root)
        relative = path.relative_to(root).as_posix()
        for retired in data.get("retired_field_stations", {}):
            if relative == retired or relative.startswith(retired + "/"):
                raise ValueError(
                    "This dated field station is archived; create a station from the public templates"
                )
        target = data.get("aliases", {}).get(relative)
        return (root / target).resolve() if target else path.resolve()
    return path.resolve()
