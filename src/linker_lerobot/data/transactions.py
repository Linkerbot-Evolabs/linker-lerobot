"""Recoverable publication of complete local artifacts; the previous output survives failure."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

from filelock import FileLock

from linker_lerobot.data.store import atomic_write_json


def _remove(path):
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def publication_lock(output):
    output = Path(output).absolute()
    return FileLock(str(output.with_name(f".{output.name}.publish.lock")))


@contextmanager
def staged_output(output, *, overwrite=False, sources=(), publish_guard=None):
    output = Path(output).absolute()
    resolved = output.resolve()
    for source in sources:
        source = Path(source).resolve()
        if (
            resolved == source
            or resolved in source.parents
            or (source.is_dir() and source in resolved.parents)
        ):
            raise ValueError("Output must not replace the source or one of its parents")
    if output.is_symlink():
        raise ValueError("Output must not be a symbolic link")
    output.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    stage = output.with_name(f".{output.name}.stage-{token}")
    backup = output.with_name(f".{output.name}.backup-{token}")
    journal = output.with_name(f".{output.name}.publish.json")
    lock = publication_lock(output)
    published = False
    had_output = output.exists()
    with lock:
        if journal.exists():
            old = json.loads(journal.read_text())
            old_backup, old_stage = Path(old["backup"]), Path(old["stage"])
            if old_backup.parent != output.parent or old_stage.parent != output.parent:
                raise ValueError("Invalid publication recovery paths")
            if old_backup.exists():
                _remove(output)
                os.replace(old_backup, output)
            elif not old.get("had_output"):
                _remove(output)
            _remove(old_stage)
            journal.unlink()
        if output.exists() and not overwrite:
            raise FileExistsError(output)
    try:
        yield stage
        if not stage.exists():
            raise ValueError("Conversion did not produce an output")
        guard = publish_guard(stage) if publish_guard else nullcontext()
        with lock:
            try:
                with guard:
                    if output.exists() and not overwrite:
                        raise FileExistsError(output)
                    had_output = output.exists()
                    atomic_write_json(
                        journal, {"stage": str(stage), "backup": str(backup), "had_output": had_output}
                    )
                    if had_output:
                        os.replace(output, backup)
                    os.replace(stage, output)
                    published = True
            except BaseException:
                if backup.exists():
                    _remove(output)
                    os.replace(backup, output)
                elif published and not had_output:
                    _remove(output)
                journal.unlink(missing_ok=True)
                raise
            journal.unlink(missing_ok=True)
            _remove(backup)
    finally:
        _remove(stage)
