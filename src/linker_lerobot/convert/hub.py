"""Push a local LeRobot dataset to the Hugging Face Hub."""

from __future__ import annotations

from pathlib import Path

from linker_lerobot.data.readiness import checked_export
from linker_lerobot.runtime_resources import offline_operation


@checked_export
@offline_operation
def push_dataset(root: Path, repo_id: str, *, private: bool = False, tags: list[str] | None = None) -> str:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id=repo_id, root=Path(root))
    ds.push_to_hub(tags=tags, private=private)
    return f"https://huggingface.co/datasets/{repo_id}"
