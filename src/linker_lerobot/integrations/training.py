"""Required Linker hardware binding for training and all checkpoint writers."""

from pathlib import Path
from typing import Any

from linker_lerobot.hardware_contract import attach_training_contract, write_checkpoint_contract


class LinkerTrainingHooks:
    """Preserve the existing binding and resume rules without framework reverse imports."""

    def prepare(
        self, policy: Any, dataset: Any, *, resume: bool = False, checkpoint: Path | None = None
    ) -> None:
        attach_training_contract(policy, dataset, resume=resume, checkpoint=checkpoint)

    def save_checkpoint(self, root: Path, policy: Any) -> None:
        # RL and ordinary upstream datasets legitimately have no hardware contract.
        # Keep that no-op distinct from a missing or broken integration provider.
        write_checkpoint_contract(root, getattr(policy, "_hardware_contract", None))
