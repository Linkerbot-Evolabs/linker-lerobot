"""``linker-lerobot-record``: teleoperate and record episodes from the terminal.

Examples::

    # MCAP mode (default): mock robot + keyboard teleop, 3 episodes of 20 s
    linker-lerobot-record --robot.side=right --robot.arm.type=mock --robot.hand.type=mock \
        --teleop.type=linker_keyboard --num_episodes=3 --episode_time_s=20 --task="pick the cup"

    # Direct LeRobotDataset mode
    linker-lerobot-record --mode=direct --dataset_repo_id=linker/cup_o6 ... --robot.arm.type=so101_follower --robot.arm.port=/dev/ttyACM0

Keyboard (in addition to the teleop's own keys): the lerobot record listener is not used; use the
teleop events (``q`` stop recording, ``r`` re-record, ``n`` next subtask, ``c`` mark invalid, ``esc`` exit).
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import draccus

import linker_lerobot.teleoperators  # noqa: F401  (register configs)
from lerobot.configs import parser
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.utils.utils import init_logging
from linker_lerobot.data import DataRoot, Subtask, Task
from linker_lerobot.data.recording import RecordingSelection
from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.robots import LinkerArmHandRobotConfig


@dataclass
class RecordCliConfig:
    robot: LinkerArmHandRobotConfig
    teleop: TeleoperatorConfig | None = None
    mode: str = "mcap"  # mcap | direct
    fps: int = 30
    task: str = "teleop"
    subtasks: list[str] = field(default_factory=list)
    num_episodes: int = 1
    episode_time_s: float = 30.0
    reset_time_s: float = 5.0
    data_root: str | None = None
    dataset_repo_id: str | None = None
    dataset_root: str | None = None
    include_images: bool = True
    record_topics: list[str] | None = None
    hand_mode: str = "inprocess"
    teleop_is_joint_space: bool = False
    auto_start: bool = True  # start each episode automatically after reset_time_s
    outcome: str = "unknown"
    reviewed: bool = False
    outcome_reason: str = "duration_limit"
    latency_profiles: list[str] = field(default_factory=list)
    observe_only: bool = False


@parser.wrap()
def record(cfg: RecordCliConfig) -> None:
    init_logging()
    logging.info(draccus.dump(cfg))
    data = DataRoot(Path(cfg.data_root) if cfg.data_root else None)
    # reuse an existing task with the same instruction instead of creating TASK-000N on every run
    task = next((t for t in data.tasks.list() if t.description == cfg.task), None)
    if task is None:
        task = Task(
            id=data.new_task_id(),
            name=cfg.task[:40],
            description=cfg.task,
            subtasks=[Subtask(index=i, name=s, prompt=s) for i, s in enumerate(cfg.subtasks)],
        )
        data.tasks.upsert(task)
    if all(
        cfg.robot.arm_for(side).type == "mock" and cfg.robot.hand_for(side).type in {"mock", "none"}
        for side in cfg.robot.sides
    ):
        from linker_lerobot.hands.storage import configure_mock_pose_directory

        configure_mock_pose_directory(data.root)
    session = Session(
        SessionConfig(
            robot=cfg.robot,
            teleop=cfg.teleop,
            fps=cfg.fps,
            mode=cfg.mode,  # type: ignore[arg-type]
            include_images=cfg.include_images,
            recording=RecordingSelection(ros_topics=cfg.record_topics),
            dataset_repo_id=cfg.dataset_repo_id,
            dataset_root=Path(cfg.dataset_root) if cfg.dataset_root else None,
            hand_mode=cfg.hand_mode,
            teleop_is_joint_space=cfg.teleop_is_joint_space,
            latency_profiles=cfg.latency_profiles,
            observe_only=cfg.observe_only,
        ),
        data_root=data,
    )
    session.start()
    try:
        while session.status.state == "connecting":
            time.sleep(0.1)
        if session.status.state == "error":
            raise SystemExit(session.status.error)
        if cfg.observe_only:
            logging.info("observe-only session; no commands or episodes will be sent")
            _sleep_while_alive(session, cfg.episode_time_s)
            return
        session.request("select_task", task=task).result(timeout=10)
        if not cfg.auto_start:
            logging.info("Waiting for controller record input; selected task: %s", task.name)
            completed = set()
            while len(completed) < cfg.num_episodes and session.status.state not in ("error", "idle"):
                if session.status.episode_id and session.status.episode_elapsed_s >= cfg.episode_time_s:
                    session.stop_episode(
                        valid=True if cfg.reviewed else None,
                        outcome=cfg.outcome,
                        outcome_reason=cfg.outcome_reason,
                    ).result(timeout=15)
                if session.last_stopped_episode_id:
                    completed.add(session.last_stopped_episode_id)
                time.sleep(0.1)
            return
        for i in range(cfg.num_episodes):
            logging.info("episode %d/%d: get ready (%.0fs)", i + 1, cfg.num_episodes, cfg.reset_time_s)
            _sleep_while_alive(session, cfg.reset_time_s)
            while session.encoding:
                time.sleep(0.1)
            session.start_episode(task).result(timeout=10)
            t0 = time.monotonic()
            while session.status.state == "recording" and time.monotonic() - t0 < cfg.episode_time_s:
                time.sleep(0.1)
            if session.status.state == "recording":
                session.stop_episode(
                    valid=True if cfg.reviewed else None,
                    outcome=cfg.outcome,
                    outcome_reason=cfg.outcome_reason,
                ).result(timeout=15)
            _sleep_while_alive(session, 0.5)
            if session.status.state in ("error", "idle"):
                break
        logging.info("done; episodes under %s", data.episodes.root)
    finally:
        session.stop()
        if session.status.error:
            raise RuntimeError(session.status.error)


def _wait_until(pred, timeout_s: float) -> None:
    t0 = time.monotonic()
    while not pred() and time.monotonic() - t0 < timeout_s:
        time.sleep(0.05)


def _sleep_while_alive(session: Session, seconds: float) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds and session.status.state not in ("error", "idle"):
        time.sleep(0.1)


def main() -> None:
    record()


if __name__ == "__main__":
    main()
