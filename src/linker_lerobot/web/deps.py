"""Process-wide singletons for the web app (data root, job runner, current session)."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

from linker_lerobot.data import DataRoot
from linker_lerobot.recording import Session
from linker_lerobot.web.jobs import JobRunner


@dataclass
class AppState:
    data: DataRoot
    jobs: JobRunner
    mock: bool = False
    session: Session | None = None
    mock_camera: object | None = None
    pico: object | None = None
    glove: object | None = None
    gamepad_input_owner: object | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    preview_shutdown: threading.Event = field(default_factory=threading.Event)
    segment_requests: object | None = None


_STATE: AppState | None = None


def init_state(data_root: Path | None = None, mock: bool | None = None) -> AppState:
    global _STATE
    data = DataRoot(data_root)
    mock = bool(int(os.environ.get("LINKER_MOCK", "0"))) if mock is None else mock
    if mock:
        from linker_lerobot.hands.storage import configure_mock_pose_directory

        configure_mock_pose_directory(data.root)
    # The glove owns a serial port and a polling thread; bind the process-wide
    # singleton here so ``_shutdown`` can actually release it.  Import failures
    # must never stop the workbench from starting.
    glove = None
    try:
        from linker_lerobot.glove import paths as glove_paths
        from linker_lerobot.glove.service import service as glove_service

        glove_paths.set_data_root(data.root)
        glove = glove_service()
    except Exception:  # noqa: BLE001 - the glove is optional by design
        glove = None
    _STATE = AppState(data=data, jobs=JobRunner(data.root / "jobs"), mock=mock, glove=glove)
    return _STATE


def get_state() -> AppState:
    if _STATE is None:
        return init_state()
    return _STATE


def require_dataset_ready(root: Path, *, allow_stale=False) -> None:
    from fastapi import HTTPException

    root = Path(root).resolve()
    st = get_state()
    session = st.session
    if (
        session
        and session.config.mode == "direct"
        and session.dataset_root.resolve() == root
        and not session.dataset_finalized
    ):
        raise HTTPException(409, "Dataset is still open; stop the recording session before reading it")
    for ep in st.data.episodes.iter():
        if ep.lerobot_root and Path(ep.lerobot_root).resolve() == root and ep.save_status != "saved":
            raise HTTPException(409, f"Episode {ep.id} is {ep.save_status}: {ep.save_error or 'not ready'}")
    from linker_lerobot.data.readiness import require_ready

    try:
        require_ready(root, allow_stale=allow_stale)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
