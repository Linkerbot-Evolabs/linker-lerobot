"""Regression checks for simulated duration and deleting completed evaluations."""

import fcntl
import json
import signal
from pathlib import Path
from unittest.mock import Mock

import pytest

from linker_lerobot.sim_workbench.config import WorkbenchConfig
from linker_lerobot.sim_workbench.duration import control_steps
from linker_lerobot.sim_workbench.policy_jobs import PolicyJobs
from linker_lerobot.sim_workbench.rollout_rtc import resolve_rtc


def test_model_config_is_portable_and_optional(tmp_path):
    toml = tmp_path / "station.toml"
    paths = (
        "urdf",
        "data_root",
        "output_root",
        "base_checkpoint",
        "tuned_checkpoint",
        "dataset_info",
        "tokenizer",
    )
    toml.write_text('workspace = "assets"\n' + "".join(f'{key} = "{key}"\n' for key in paths))
    assert WorkbenchConfig.read(toml).models == ()
    model_entry = (
        '\n[[models]]\nid = "durian-test"\nlabel = "Durian RTC"\n'
        'checkpoint = "checkpoints/best/pretrained_model"\ndataset_info = "durian/meta/info.json"\n'
    )
    with toml.open("a") as stream:
        stream.write(model_entry)
    config = WorkbenchConfig.read(toml)
    jobs = PolicyJobs(
        tmp_path,
        config.urdf,
        config.base_checkpoint,
        config.tuned_checkpoint,
        config.tokenizer,
        config.dataset_info,
        configured_models=config.models,
    )
    model = next(entry for entry in jobs.models() if entry["id"] == "durian-test")
    assert model["checkpoint"] == str(tmp_path / "assets/checkpoints/best/pretrained_model")
    assert model["dataset_info"] == str(tmp_path / "assets/durian/meta/info.json")
    assert not model["ready"]
    with toml.open("a") as stream:
        stream.write(model_entry)
    with pytest.raises(ValueError, match="unique"):
        WorkbenchConfig.read(toml)


def test_simulated_duration_uses_training_frame_rate():
    assert control_steps(None, 0.07, 100) == 7
    assert control_steps(None, 0.25, 30) == 8
    assert control_steps(4, None, 30) == 4
    assert control_steps(None, None, 30) == 600
    assert control_steps(None, None, 10) == 200
    with pytest.raises(ValueError):
        control_steps(10, 1, 30)
    for duration in (-1, 0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            control_steps(None, duration, 30)


def test_rtc_prefix_is_limited_by_training_and_remaining_predictions():
    assert resolve_rtc("trained", None, 20, 50, 5) == ("trained", 2)
    assert resolve_rtc("trained", None, 20, 50, 49) == ("trained", 1)
    assert resolve_rtc("trained", 20, 20, 50, 5) == ("trained", 20)
    assert resolve_rtc("off", None, 0, 50, 50) == ("off", 0)


@pytest.mark.parametrize(
    ("mode", "prefix", "delay", "chunk_steps", "base"),
    [
        ("trained", 1, 20, 5, True),
        ("trained", 1, 0, 5, False),
        ("trained", None, 20, 50, False),
        ("trained", 21, 20, 5, False),
        ("trained", 2, 20, 49, False),
        ("trained", True, 20, 5, False),
        ("off", 2, 20, 5, False),
    ],
)
def test_rtc_rejects_incompatible_job_options(mode, prefix, delay, chunk_steps, base):
    with pytest.raises(ValueError):
        resolve_rtc(mode, prefix, delay, 50, chunk_steps, base_probe=base)


def test_delete_only_selected_terminal_job(tmp_path):
    jobs = PolicyJobs(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    ids = ["a" * 32, "b" * 32]
    for job_id, status in zip(ids, ("completed", "running"), strict=True):
        directory = tmp_path / job_id
        directory.mkdir()
        (directory / "job.json").write_text(json.dumps({"id": job_id, "status": status, "created_at": "1"}))
        (directory / "replay.mp4").touch()
    with (tmp_path / ids[1] / "worker.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError):
            jobs.delete(ids[1])
        jobs.delete(ids[0])
        assert not (tmp_path / ids[0]).exists()
        assert jobs.artifact(ids[1], "replay.mp4").exists()
        assert [job["id"] for job in jobs.list()] == [ids[1]]
        with pytest.raises(FileNotFoundError):
            jobs.delete(ids[0])


def test_custom_results_directory_survives_restart_and_offline_volume(tmp_path, monkeypatch):
    workbench = tmp_path / "station"
    args = (workbench, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    jobs = PolicyJobs(*args)
    volume = tmp_path / "评测结果"
    location = jobs.locations.register(volume)
    spec = {
        "id": "tuned",
        "ready": True,
        "fps": 30,
        "chunk_size": 50,
        "rtc_training_max_delay": 0,
        "checkpoint": ".",
        "dataset_info": ".",
    }
    monkeypatch.setattr(jobs, "models", lambda: [spec])

    def launch(argv, **kwargs):
        directory = Path(argv[-1])
        request = json.loads((directory / "request.json").read_text())
        assert request["location_id"] == location["id"]
        state = json.loads((directory / "job.json").read_text())
        (directory / "job.json").write_text(json.dumps({**state, "status": "completed"}))
        (directory / "replay.mp4").write_bytes(b"recording")
        return Mock(poll=lambda: 0)

    monkeypatch.setattr("linker_lerobot.sim_workbench.policy_jobs.subprocess.Popen", launch)
    job = jobs.start("tuned", "pick", location_id=location["id"])
    job_id = job["id"]
    assert job["output_dir"] == str(volume / job_id)
    assert not (workbench / job_id).exists()

    primary = tmp_path / "new-profile"
    new_jobs = PolicyJobs(primary, *args[1:], history_roots=[workbench])
    (volume / job_id / "report.json").write_text('{"task_status":{"success":true}}')
    assert new_jobs.list()[0]["task_success"] is True
    assert new_jobs.get(job_id)["output_dir"] == str(volume / job_id)
    assert new_jobs.artifact(job_id, "replay.mp4").read_bytes() == b"recording"
    assert not (primary / job_id).exists()

    restored = PolicyJobs(*args)
    assert restored.list()[0]["output_dir"] == job["output_dir"]
    assert restored.artifact(job_id, "replay.mp4").read_bytes() == b"recording"
    moved = volume.rename(tmp_path / "disconnected")
    assert restored.list() == new_jobs.list() == []
    moved.rename(volume)
    assert restored.list()[0]["id"] == job_id

    state_path = volume / job_id / "job.json"
    state = json.loads(state_path.read_text())
    state_path.write_text(json.dumps({**state, "status": "running"}))
    with (volume / job_id / "worker.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        restored.cancel(job_id)
        assert (volume / job_id / "cancel").is_file()
        with pytest.raises(RuntimeError):
            restored.delete(job_id)
    assert restored.get(job_id)["status"] == "cancelled"
    new_jobs.delete(job_id)
    assert not (workbench / ".external-jobs" / f"{job_id}.json").exists()
    assert not (volume / job_id).exists()
    assert restored.list() == []


def test_worker_preserves_last_finger_feedback_on_interrupt(tmp_path, monkeypatch):
    import numpy as np

    from linker_lerobot.sim_workbench import pi05, policy_jobs

    jobs = PolicyJobs(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    job_id = "a" * 32
    folder = tmp_path / job_id
    folder.mkdir()
    state = {"id": job_id, "model": "tuned", "created_at": "1", "status": "queued"}
    (folder / "job.json").write_text(json.dumps(state))
    request = {"model": "tuned", "dataset_info": None, "checkpoint": ".", "urdf": ".", "tokenizer": "."}
    (folder / "request.json").write_text(json.dumps(request))

    def interrupted_rollout(args, on_frame, on_finger_motion):
        motion = {"right_hand.index_mcp_pitch.pos": {"measured_range_rad": [0.0, 0.9]}}
        on_finger_motion(1, motion)
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        on_frame(dict.fromkeys(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"), image), 1, 15.0)
        assert json.loads((folder / "job.json").read_text())["finger_motion"] == motion
        motion["right_hand.index_mcp_pitch.pos"]["measured_range_rad"][1] = 1.8
        raise InterruptedError

    monkeypatch.setattr(pi05, "rollout", interrupted_rollout)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    policy_jobs.worker(folder)
    detail = jobs.get(job_id)
    assert detail["status"] == "cancelled"
    assert detail["finger_motion_steps"] == 1
    assert detail["finger_motion"]["right_hand.index_mcp_pitch.pos"]["measured_range_rad"] == [0.0, 0.9]
    assert not detail["has_report"]
    assert jobs.list()[0]["finger_motion_steps"] == 1
    assert "finger_motion" not in jobs.list()[0]
