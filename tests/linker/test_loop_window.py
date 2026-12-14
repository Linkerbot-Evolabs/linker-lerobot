import importlib.util
import json
from pathlib import Path

from linker_lerobot.recording.loop_window import LoopWindow, classify

ROOT = Path(__file__).resolve().parents[2]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def run(window, clock, ticks, *, recording=False):
    summary = None
    for index, (source, pending) in enumerate(ticks):
        # The last tick closes the window so every tick lands in one summary.
        clock.now += window.period_s if index == len(ticks) - 1 else 1 / 30
        summary = (
            window.tick(
                source=source,
                pending=pending,
                recording=recording,
                rollout=True,
                operator_hold=False,
                paused=False,
                period_ms=33.3,
            )
            or summary
        )
    return summary


def test_classify_separates_policy_stalls_from_operator_holds():
    common = {"rollout": True, "operator_hold": False, "paused": False}
    assert classify(source="policy", pending=None, **common) == "policy_published"
    assert classify(source="policy", pending="not_due", **common) == "policy_pending"
    assert classify(source="hold", pending=None, **common) == "policy_starved"
    assert (
        classify(source="hold", pending=None, rollout=True, operator_hold=True, paused=False)
        == "operator_hold"
    )
    assert classify(source="human", pending=None, **common) == "human"
    assert classify(source=None, pending=None, **common) == "no_dispatch"


def test_stall_is_counted_only_between_published_policy_ticks():
    clock = Clock()
    window = LoopWindow(clock=clock)
    ticks = (
        [("hold", None)] * 3  # rollout warming up: not a stall
        + [("policy", None)] * 5
        + [("policy", "not_due")]
        + [("policy", None)] * 5
        + [("hold", None)] * 2
        + [("policy", None)] * 14
    )
    summary = run(window, clock, ticks)
    assert summary["stalls"] == [1, 2]
    assert summary["counts"]["policy_published"] == 24
    assert summary["pending"] == {"not_due": 1}


def test_operator_takeover_breaks_a_stall_run():
    clock = Clock()
    window = LoopWindow(clock=clock)
    summary = run(
        window,
        clock,
        [("policy", None)] * 10 + [("human", None)] * 5 + [("policy", None)] * 15,
    )
    assert summary["stalls"] == []


def test_analyzer_compares_recording_and_idle_rollout(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "analyze_loop_diagnostics", ROOT / "scripts/analyze_loop_diagnostics.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def window(wall_s, recording, stalls):
        return {
            "kind": "tick_window",
            "wall_ns": int(wall_s * 1e9),
            "window_s": 1.0,
            "ticks": 30,
            "recording_ticks": 30 if recording else 0,
            "rollout_ticks": 30,
            "counts": {"policy_published": 30 - sum(stalls), "policy_pending": sum(stalls)},
            "pending": {"not_due": sum(stalls)} if stalls else {},
            "stalls": stalls,
            "period_ms_max": 40.0,
            "gc_window_max_ms": 3.0,
            "gc_window_gen2": 0,
            "gc_window_total_ms": 4.0,
            "gc_window_slowest": {
                "ms": 3.0 + wall_s / 1000,
                "cpu_ms": 1.0,
                "generation": 0,
                "young": 50_000,
                "collected": 10,
                "thread": "control",
                "stack": ["capture.py:1 put"],
            }
            if recording
            else None,
            "policy": {
                "completed": 5,
                "expired_chunks": int(recording),
                "expired_inputs": 0,
                "superseded": 0,
                "failures": 0,
                "invalidations": 2 if recording else 0,
                "observation_to_result_ms_max": 300.0 if recording else 150.0,
            },
        }

    rows = [window(10 + i, False, []) for i in range(60)]
    rows += [window(100 + i, True, [1] if i % 2 else []) for i in range(60)]
    rows.append({**window(200, True, []), "recording_ticks": 12})
    rows.append({"kind": "loop_freeze", "wall_ns": int(130.5e9), "period_ms": 120.0})
    log = tmp_path / "loop_diagnostics.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    assert module.main([str(log), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["not_recording"]["stalls_per_min"] == 0
    assert report["recording"]["stalls"] == 30
    assert report["recording"]["stalls_per_min"] == 30.0
    assert report["recording"]["loop_freezes"] == 1
    assert report["not_recording"]["loop_freezes"] == 0
    assert report["mixed_seconds_skipped"] == 1
    assert report["recording"]["inference_per_s"] == 5.0
    assert report["recording"]["expired_chunks"] == 60
    assert report["recording"]["obs_to_result_ms_max"] == 300.0
    assert report["not_recording"]["obs_to_result_ms_p50"] == 150.0
    assert report["recording"]["invalidations"] == 120
    assert report["recording"]["invalid_observations"] == 0
    assert report["not_recording"]["invalidations"] == 0
    assert report["recording"]["gc_total_ms"] == 240.0 and not report["not_recording"]["gc_slowest"]
    # The mixed 200 s window is skipped.
    assert [g["ms"] for g in report["recording"]["gc_slowest"]][:2] == [3.159, 3.158]


def test_policy_take_window_reports_only_new_inferences():
    from collections import deque
    from types import SimpleNamespace

    from linker_lerobot.recording.policy import PolicyRuntime

    runtime = SimpleNamespace(
        _condition=__import__("threading").Condition(),
        _WINDOW_STATS=PolicyRuntime._WINDOW_STATS,
        _WINDOW_TIMINGS=PolicyRuntime._WINDOW_TIMINGS,
        stats=dict.fromkeys(PolicyRuntime._WINDOW_STATS, 0),
        _timing_samples=deque(maxlen=1000),
    )
    take = PolicyRuntime.take_window.__get__(runtime)

    def complete(ms):
        runtime.stats["completed"] += 1
        runtime._timing_samples.append(dict.fromkeys(PolicyRuntime._WINDOW_TIMINGS, ms))

    complete(500.0)
    assert take()["observation_to_result_ms_max"] == 500.0
    complete(120.0)
    complete(180.0)
    runtime.stats["expired_chunks"] += 1
    runtime.stats["invalidations"] += 1
    window = take()
    assert window["completed"] == 2
    assert window["expired_chunks"] == 1
    assert window["invalidations"] == 1
    assert window["observation_to_result_ms_max"] == 180.0
    assert take()["observation_to_result_ms_max"] is None
