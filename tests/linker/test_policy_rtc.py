"""RTC scheduling and simulated dispatch receipts. No real device connections."""

import threading

import numpy as np
import pytest

from lerobot.policies.rtc.protocol import RTCResult
from linker_lerobot.recording.policy import PolicyRuntime
from linker_lerobot.recording.rtc import Prediction, RTCController
from tests.linker.test_policy_latency import setup_input, snapshot, wait_for


def fixtures():
    cfg, contract = setup_input()
    cfg.rtc = True
    cfg.backend = "rpc"
    cfg.checkpoint = "mock-unused"
    return cfg, contract


def receipt(controller, snap, info, index, *, changed=False):
    original = {**snap, "_rtc_info": info}
    action = {"arm.q": 0.1}
    trace = controller.trace(original, index, action)
    return (
        dict(action),
        {"arm": {"policy_trace": trace, "dispatched": True, "clamped": ["q"] if changed else []}},
        {"arm": {"action_source": "policy"}},
    )


def test_parent_uses_actual_dispatch_index_and_deadline_instead_of_submission_count():
    cfg, contract = fixtures()
    control = RTCController(cfg, 30, warmup_ms=100)
    first = snapshot(contract, cfg)
    info = RTCResult(control.request(first, 0, first["monotonic_ns"]), False, "bootstrap", 0)
    control.accept_result(first, info, first["monotonic_ns"] + 200_000_000)
    assert not control.ready(first["monotonic_ns"] + 210_000_000)
    second = {**snapshot(contract, cfg, 2), "monotonic_ns": first["monotonic_ns"] + 250_000_000}
    sent, dispatch, groups = receipt(control, first, info, 7)
    control.feedback(second, sent, dispatch, groups, 0, first["monotonic_ns"] + 250_000_000)
    current = control.request(second, 0, first["monotonic_ns"] + 250_000_000)
    assert control.awaiting is None and current.parent_id == info.request.block_id
    assert current.parent_start == 7 and current.delay_steps >= 9
    assert current.valid_until_ns == second["valid_until_ns"]
    assert not control.report()["effective"]
    # A successful guided installation, not a requested flag, establishes effective RTC.
    guided = RTCResult(current, True, "guided", 20)
    control.accept_result(second, guided, second["monotonic_ns"] + 100_000_000)
    control.feedback(second, *receipt(control, second, guided, 4), 0, second["monotonic_ns"] + 150_000_000)
    assert control.report()["effective"]


@pytest.mark.parametrize("disruption", ["clamped", "mixed", "changed", "missing", "skip", "repeat"])
def test_disruption_invalidates_inflight_guidance_and_recovers_via_bootstrap(disruption):
    cfg, contract = fixtures()
    control = RTCController(cfg, 30)
    first = snapshot(contract, cfg)
    info = RTCResult(control.request(first, 0, first["monotonic_ns"]), False, "bootstrap", 0)
    control.accept_result(first, info, first["monotonic_ns"])
    control.feedback(first, *receipt(control, first, info, 1), 0, first["monotonic_ns"])
    second = snapshot(contract, cfg, 2)
    in_flight = RTCResult(control.request(second, 0, second["monotonic_ns"]), True, "guided", 20)
    sent, dispatch, groups = receipt(control, first, info, 2, changed=disruption == "clamped")
    if disruption == "mixed":
        groups["arm"]["action_source"] = "teleop"
    elif disruption == "changed":
        sent["arm.q"] = 0.2
    elif disruption == "missing":
        dispatch.clear()
    elif disruption in ("skip", "repeat"):
        dispatch["arm"]["policy_trace"]["index"] = 4 if disruption == "skip" else 1
    control.feedback(second, sent, dispatch, groups, 0, second["monotonic_ns"])
    assert not control.accept_result(second, in_flight, second["monotonic_ns"])
    if disruption in ("skip", "repeat"):
        assert control.anchor is not None  # receipt itself is a fresh anchor
    else:
        assert control.request(second, 0, second["monotonic_ns"]).parent_id is None
    control.invalidate("hold")
    third = snapshot(contract, cfg, 3)
    recovery = RTCResult(control.request(third, 0, third["monotonic_ns"]), False, "hold", 0)
    control.invalidate("another_hold")  # unconditional result may survive hold changes
    assert control.accept_result(third, recovery, third["monotonic_ns"])
    control.feedback(third, *receipt(control, third, recovery, 3), 0, third["monotonic_ns"])
    assert control.request(third, 0, third["monotonic_ns"]).parent_id == recovery.request.block_id


def test_expired_uncommitted_chunk_releases_gate_and_never_extends_age():
    cfg, contract = fixtures()
    control = RTCController(cfg, 30)
    snap = snapshot(contract, cfg)
    info = RTCResult(control.request(snap, 0, snap["monotonic_ns"]), False, "bootstrap", 0)
    control.accept_result(snap, info, snap["monotonic_ns"])
    assert control.ready(snap["valid_until_ns"] + 1)
    assert control.anchor is None and control.reason == "result_expired"


class Predictor:
    rtc_warmup_ms = 100

    def __init__(self):
        self.seen = []
        self.release = threading.Event()
        self.release.set()

    def reset(self):
        pass

    def __call__(self, snap):
        self.seen.append(snap)
        assert self.release.wait(3)
        req = snap["_rtc_context"]
        guided = req.parent_id is not None
        return Prediction(
            np.arange(50, dtype=float)[:, None] / 100,
            RTCResult(req, guided, "guided" if guided else req.reason, 20 if guided else 0),
        )

    def close(self):
        self.release.set()


def test_runtime_waits_for_commit_then_requests_from_receipt_and_skips_elapsed_steps_once():
    cfg, contract = fixtures()
    predictor = Predictor()
    runtime = PolicyRuntime(cfg, contract, predictor, 1.0)
    try:
        first = snapshot(contract, cfg)
        runtime.step(first)
        assert runtime.stats["requests"] == 0  # no pre-dispatch request in RTC
        runtime.simulate_dispatch(first)
        wait_for(lambda: runtime.stats["completed"] == 1)
        second = snapshot(contract, cfg, 2)
        runtime.dispatch_feedback(second, {}, {}, {})
        assert runtime._rtc.awaiting is not None
        now = first["monotonic_ns"] + 7 * runtime.period_ns + 1
        proposal = runtime.step(None, now_ns=now)
        assert proposal["policy_trace"]["index"] == 8
        assert proposal["action"]["arm.q"] == 0.08
        third = snapshot(contract, cfg, 3)
        runtime.simulate_dispatch(third, proposal, now_ns=proposal["policy_trace"]["planned_ns"])
        wait_for(lambda: runtime.stats["completed"] == 2)
        context = predictor.seen[-1]["_rtc_context"]
        assert (
            context.parent_id == proposal["policy_trace"]["block_id"]
            and context.parent_start == (third["monotonic_ns"] - first["monotonic_ns"]) // runtime.period_ns
        )
        assert not runtime.report()["rtc"]["effective"]  # guided chunk not yet dispatched
        current = runtime.step(None, now_ns=third["monotonic_ns"] + 8 * runtime.period_ns)
        assert current["policy_trace"]["index"] == 9 and current["action"]["arm.q"] == 0.09
        runtime.simulate_dispatch(
            snapshot(contract, cfg, 4), current, now_ns=current["policy_trace"]["planned_ns"]
        )
        assert runtime.report()["rtc"]["effective"]
        runtime.step(None, paused=True)
        assert not runtime._rtc.blocks and runtime._active is None
    finally:
        runtime.close()


def test_takeover_drops_inflight_rtc_result_and_reset_bootstraps():
    cfg, contract = fixtures()
    predictor = Predictor()
    predictor.release.clear()
    runtime = PolicyRuntime(cfg, contract, predictor, 1.0)
    try:
        first = snapshot(contract, cfg)
        runtime.simulate_dispatch(first)
        wait_for(lambda: len(predictor.seen) == 1)
        runtime.step(None, paused=True)
        runtime.step(None, paused=False)
        predictor.release.set()
        wait_for(lambda: runtime.stats["superseded"] == 1)
        assert runtime.step(None) is None
        runtime.simulate_dispatch(snapshot(contract, cfg, 2))
        wait_for(lambda: runtime.stats["completed"] == 2)
        assert predictor.seen[-1]["_rtc_context"].parent_id is None
    finally:
        runtime.close()


def test_candidate_commits_only_on_actual_receipt_and_waiting_keeps_active():
    cfg, contract = setup_input()
    runtime = PolicyRuntime(cfg, contract, Predictor(), 1.0)
    try:
        first, second = snapshot(contract, cfg, 1), snapshot(contract, cfg, 2)
        first["_generation"] = second["_generation"] = 0
        runtime._active = (first, np.zeros((50, 1)))
        runtime._result = (second, np.ones((50, 1)) * 0.1)
        proposal = runtime.step(None, now_ns=second["monotonic_ns"] + 2 * runtime.period_ns)
        assert runtime._active[0]["observation_id"] == 1
        assert runtime._candidate[0]["observation_id"] == 2
        assert proposal["policy_trace"]["fallback"]["block_id"].endswith(":1")
        runtime.dispatch_feedback(second, {}, {}, {}, error="response_pending")
        assert runtime._candidate is not None and runtime.stats["installed"] == 0
        runtime.simulate_dispatch(second, proposal, now_ns=proposal["policy_trace"]["planned_ns"])
        assert runtime._candidate is None and runtime._active[0]["observation_id"] == 2
        runtime.simulate_dispatch(second, proposal, now_ns=proposal["policy_trace"]["planned_ns"])
        assert runtime.stats["installed"] == 1
    finally:
        runtime.close()


def test_guided_latency_budget_is_not_diluted_by_fast_fallbacks():
    cfg, _ = fixtures()
    control = RTCController(cfg, 30, warmup_ms=490)
    control.record_latency("guided", 650, guided=True)
    for i in range(100):
        control.record_latency(f"fallback-{i}", 300, guided=False)
    assert control.estimate_delay() >= 23
    assert len(control.latencies) == 1 and len(control.unguided_latencies) == 100


def test_insufficient_parent_lifetime_falls_back_before_starting_guidance():
    cfg, contract = fixtures()
    control = RTCController(cfg, 30, warmup_ms=550)
    first = snapshot(contract, cfg)
    info = RTCResult(control.request(first, 0, first["monotonic_ns"]), False, "bootstrap", 0)
    control.accept_result(first, info, first["monotonic_ns"] + 300_000_000)
    now = first["monotonic_ns"] + 400_000_000
    control.feedback(first, *receipt(control, first, info, 11), 0, now)
    current = {**snapshot(contract, cfg, 2), "monotonic_ns": now}
    request = control.request(current, 0, now)
    assert request.parent_id is None and request.reason == "insufficient_rtc_budget"
    assert request.valid_until_ns == current["valid_until_ns"]


def shaped_receipt(control, snap, info, index, revision):
    from dataclasses import asdict

    sent, dispatch, groups = receipt(control, snap, info, index)
    sent["arm.q"] = 0.05
    entry = dispatch["arm"]
    entry["policy_trace"].update(execution_version=2, execution=asdict(control.cfg.execution))
    entry.update(
        input_action={"arm.q": 0.1},
        smoothing_target=dict(sent),
        execution_shaped=True,
        smoothing={"base_revision": revision - 1, "gap_reset": False},
        execution_commit={"kind": "policy_smoother", "base_revision": revision - 1, "revision": revision},
    )
    return sent, dispatch, groups


@pytest.mark.parametrize("mode", ["strict", "model_plan"])
def test_committed_shaping_can_anchor_model_plan_but_preserves_strict_metrics(mode):
    cfg, contract = fixtures()
    cfg.rtc_prefix_mode = mode
    cfg.execution.smoothing_enabled = True
    control = RTCController(cfg, 30)
    first = snapshot(contract, cfg)
    info = RTCResult(control.request(first, 0, first["monotonic_ns"]), False, "bootstrap", 0)
    control.accept_result(first, info, first["monotonic_ns"])
    control.feedback(first, *shaped_receipt(control, first, info, 0, 1), 0, first["monotonic_ns"])
    next_snap = {**first, "observation_id": 2, "monotonic_ns": first["monotonic_ns"] + control.period_ns}
    request = control.request(next_snap, 0, next_snap["monotonic_ns"])
    if mode == "strict":
        assert request.parent_id is None and request.reason == "execution_shaped"
        assert not control.report()["effective"]
        return
    assert request.parent_id == info.request.block_id
    guided = RTCResult(request, True, "guided", 20)
    control.accept_result(next_snap, guided, next_snap["monotonic_ns"])
    assert not control.report()["effective"]  # a completed inference is insufficient
    control.feedback(
        next_snap, *shaped_receipt(control, next_snap, guided, 0, 2), 0, next_snap["monotonic_ns"]
    )
    report = control.report()
    assert report["effective"] and not report["execution_exact_effective"]
    assert report["model_guided_installed"] == 1 and report["guided_installed"] == 0
    assert report["model_unguided_installed"] == 1 and report["normal_shaping_receipts"] == 2
    assert report["observation_to_first_dispatch_ms"]["count"] == 2
    assert report["steady_guided_install_fraction"] == 1
    control.feedback(
        next_snap, *shaped_receipt(control, next_snap, guided, 0, 2), 0, next_snap["monotonic_ns"]
    )
    assert control.report()["model_guided_installed"] == 1
    assert control.report()["normal_shaping_receipts"] == 2
    third = {**next_snap, "observation_id": 3, "monotonic_ns": next_snap["monotonic_ns"] + control.period_ns}
    fallback = RTCResult(control.request(third, 0, third["monotonic_ns"]), False, "execution_shaped", 0)
    control.accept_result(third, fallback, third["monotonic_ns"])
    changed = shaped_receipt(control, third, fallback, 0, 3)
    changed[1]["arm"]["clamped"] = ["arm.q"]
    control.feedback(third, *changed, 0, third["monotonic_ns"])
    assert control.report()["steady_installed"] == 2
    assert control.report()["steady_guided_install_fraction"] == 0.5


@pytest.mark.parametrize(
    "damage",
    [
        "uncommitted",
        "clamped",
        "wrong_target",
        "wrong_input",
        "wrong_revision",
        "reset_revision",
        "gap",
        "mixed",
        "partial",
        "not_dispatched",
        "error",
        "configuration",
        "late",
        "wrong_clock",
    ],
)
def test_model_plan_does_not_accept_unproven_or_disrupted_execution(damage):
    cfg, contract = fixtures()
    cfg.rtc_prefix_mode = "model_plan"
    cfg.execution.smoothing_enabled = True
    control = RTCController(cfg, 30)
    first = snapshot(contract, cfg)
    info = RTCResult(control.request(first, 0, first["monotonic_ns"]), False, "bootstrap", 0)
    control.accept_result(first, info, first["monotonic_ns"])
    control.feedback(first, *shaped_receipt(control, first, info, 0, 1), 0, first["monotonic_ns"])
    later = {**first, "observation_id": 2, "monotonic_ns": first["monotonic_ns"] + control.period_ns}
    pending = RTCResult(control.request(later, 0, later["monotonic_ns"]), True, "guided", 20)
    sent, dispatch, groups = shaped_receipt(control, first, info, 1, 2)
    entry = dispatch["arm"]
    if damage == "uncommitted":
        entry.pop("execution_commit")
    elif damage == "clamped":
        entry["clamped"] = ["arm.q"]
    elif damage == "wrong_target":
        sent["arm.q"] = 0.06
    elif damage == "wrong_input":
        entry["input_action"]["arm.q"] = 0.2
    elif damage == "wrong_revision":
        entry["execution_commit"]["revision"] = 10
    elif damage == "reset_revision":
        entry["execution_commit"].update(base_revision=0, revision=1)
        entry["smoothing"]["base_revision"] = 0
    elif damage == "gap":
        entry["smoothing"]["gap_reset"] = True
    elif damage == "mixed":
        groups["arm"]["action_source"] = "teleop"
    elif damage == "partial":
        entry["policy_trace"]["action"]["hand.q"] = 0.1
    elif damage == "not_dispatched":
        entry["dispatched"] = False
    elif damage == "error":
        entry["error"] = "failed"
    elif damage == "configuration":
        entry["policy_trace"]["execution"]["arm_velocity_rad_s"] *= 2
    elif damage == "late":
        entry["policy_trace"].update(
            planned_ns=first["monotonic_ns"], dispatch_deadline_ns=later["monotonic_ns"]
        )
    elif damage == "wrong_clock":
        entry["policy_trace"]["observed_ns"] += 1
    control.feedback(later, sent, dispatch, groups, 0, later["monotonic_ns"])
    assert control.anchor is None
    assert not control.accept_result(later, pending, later["monotonic_ns"])
    assert not control.report()["effective"]
    assert control.report().get("model_guided_installed", 0) == 0


def test_rejected_observation_keeps_receipt_history_but_requests_nothing():
    """A late camera frame skips one request; the executed step still extends RTC history."""
    cfg, contract = fixtures()
    predictor = Predictor()
    runtime = PolicyRuntime(cfg, contract, predictor, 1.0)

    def dispatched(proposal, snap, *, session_id=None):
        trace = proposal["policy_trace"]
        runtime.dispatch_feedback(
            snap,
            dict(proposal["action"]),
            {"arm": {"policy_trace": trace, "dispatched": True, "clamped": []}},
            {"arm": {"action_source": "policy"}},
            now_ns=trace["planned_ns"],
            session_id=session_id,
        )

    try:
        first = snapshot(contract, cfg)
        runtime.simulate_dispatch(first)
        wait_for(lambda: runtime.stats["completed"] == 1)
        predictor.release.clear()  # later requests stay in flight
        tick = lambda k: runtime.step(None, now_ns=first["monotonic_ns"] + k * runtime.period_ns)  # noqa: E731

        dispatched(tick(2), snapshot(contract, cfg, 2))
        epoch, requests = runtime._rtc.epoch, runtime.stats["requests"]
        dispatched(tick(3), None, session_id="s")  # observation rejected this tick
        assert runtime.stats["requests"] == requests
        dispatched(tick(4), snapshot(contract, cfg, 4))
        assert runtime._rtc.epoch == epoch and runtime._rtc.last_ack[1] == 5  # index = tick + 1

        # Dropping the receipt instead (the old snapshot=None path) breaks continuity.
        dispatched(tick(5), None)
        dispatched(tick(6), snapshot(contract, cfg, 6))
        assert runtime._rtc.epoch == epoch + 1
        assert runtime._rtc.invalidations["dispatch_discontinuity"] == 1
    finally:
        runtime.close()
