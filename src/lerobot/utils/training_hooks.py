"""Required distribution-provided training integration, independent of hardware packages."""

from __future__ import annotations

from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Protocol

ENTRY_POINT_GROUP = "lerobot.training_hooks"
ENTRY_POINT_NAME = "default"


class TrainingHooks(Protocol):
    """Bind dataset metadata before training and preserve it in every checkpoint."""

    def prepare(
        self, policy: Any, dataset: Any, *, resume: bool = False, checkpoint: Path | None = None
    ) -> None:
        """Validate training/resume metadata and attach the provider's state to the policy."""
        ...

    def save_checkpoint(self, root: Path, policy: Any) -> None:
        """Write bindings after model files exist; legitimately unbound policies may be a no-op."""
        ...


def load_training_hooks() -> TrainingHooks:
    """Load this distribution's required integration; installation errors are fatal.

    The provider must also handle ordinary, unbound datasets and policies. A missing
    provider is an incomplete installation, not evidence that a model is unbound.
    Both console and module training entrypoints use this same resolver, as does
    checkpoint saving outside supervised training (for example the RL learner).
    """
    providers = tuple(entry_points(group=ENTRY_POINT_GROUP, name=ENTRY_POINT_NAME))
    if len(providers) != 1:
        raise RuntimeError(
            f"Expected exactly one {ENTRY_POINT_GROUP}:{ENTRY_POINT_NAME} provider; "
            f"found {len(providers)}. Reinstall this source checkout in its isolated environment."
        )
    try:
        hooks = providers[0].load()()
        if not all(callable(getattr(hooks, method, None)) for method in ("prepare", "save_checkpoint")):
            raise TypeError("Provider must implement prepare() and save_checkpoint()")
    except Exception as exc:
        raise RuntimeError(f"Cannot load required {ENTRY_POINT_GROUP}:{ENTRY_POINT_NAME} provider") from exc
    return hooks
