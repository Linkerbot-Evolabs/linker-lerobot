"""Atomic live Subtask state snapshots for the Collection workbench."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def write_state(path: str | Path, sub_task_index: int, sub_task: str, stamp_ns: int) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(
                {
                    "sub_task_index": sub_task_index,
                    "sub_task": sub_task,
                    "stamp_ns": stamp_ns,
                },
                temporary,
                ensure_ascii=False,
            )
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
