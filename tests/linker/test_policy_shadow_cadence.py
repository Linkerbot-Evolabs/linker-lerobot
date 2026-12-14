"""Deterministic RTC shadow timing; no Session, worker thread, RPC or device IO."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.policies.rtc.protocol import RTCResult
from linker_lerobot.recording import policy
from linker_lerobot.recording.rtc import Prediction

ORIGIN_NS = 1_000_000_000
PERIOD_NS = 33_333_333
CYCLE_NS = PERIOD_NS + 100_000
POLL_NS = 5_000_000
OBSERVATION_READY_NS = 1_000_000
INFERENCE_NS = 330_000_000


class SlowPredictor:
    """Return valid model metadata; the test event loop delivers it after 330 ms."""

    rtc_warmup_ms = 330.0
    rtc_training_max_delay = 20

    def __init__(self, mode):
        self.mode = mode
        self.seen = []

    def reset(self):
        pass

    def __call__(self, snapshot):
        self.seen.append(snapshot)
        request = snapshot["_rtc_context"]
        applied = request.parent_id is not None
        return Prediction(
            np.full((50, 1), 0.1),
            RTCResult(
                request,
                applied,
                self.mode if applied else request.reason,
                30 if applied else 0,
                mode=self.mode,
            ),
        )

    def close(self):
        pass


class ShadowCadence:
    """Run production scheduling/receipts with a deterministic inference completion."""

    def __init__(self, monkeypatch, mode, *, observation_offset_ns=0):
        self.now_ns = ORIGIN_NS
        self.observation_offset_ns = observation_offset_ns
        monkeypatch.setattr(policy, "time", SimpleNamespace(monotonic_ns=lambda: self.now_ns))
        self.cfg = policy.PolicyConfig(
            task="shadow cadence regression",
            backend="rpc",
            checkpoint="unused-model",
            dataset_info="unused-meta-info.json",
            rtc=True,
            rtc_mode=mode,
            rtc_prefix_mode="model_plan",
            rtc_horizon=30,
            chunk_steps=50,
            refresh_steps=2,
            max_observation_age_s=2.0,
        )
        self.contract = policy.PolicyContract(["arm.q"], ["arm.q"], {}, 30)
        self.predictor = SlowPredictor(mode)
        self.runtime = policy.PolicyRuntime(self.cfg, self.contract, self.predictor, 2.0, start_worker=False)
        self.inflight = None
        self.receipts = []
        self.polls = []
        self.skipped = []
        self.completions = []
        self.epochs = []
        feedback = self.runtime.dispatch_feedback

        def record_feedback(snapshot, sent, dispatch, groups, *, error=None, now_ns=None):
            if dispatch:
                trace = next(iter(dispatch.values()))["policy_trace"]
                self.receipts.append((now_ns, dict(trace)))
            result = feedback(snapshot, sent, dispatch, groups, error=error, now_ns=now_ns)
            self.epochs.append(self.runtime._rtc.epoch)
            return result

        monkeypatch.setattr(self.runtime, "dispatch_feedback", record_feedback)

    def snapshot(self, cycle):
        tick_ns = ORIGIN_NS + cycle * CYCLE_NS
        observed_ns = tick_ns + self.observation_offset_ns
        snapshot = self.contract.snapshot(
            "shadow-cadence",
            cycle + 1,
            observed_ns,
            {"arm.q": 0.1},
            {"arm": {"sample_id": cycle + 1, "receive_monotonic_ns": tick_ns}},
            {"arm.q": True},
            self.cfg,
            prepare_images=False,
            control_tick_ns=tick_ns,
        )
        assert snapshot["monotonic_ns"] == tick_ns
        assert snapshot["sampled_monotonic_ns"] == observed_ns
        assert snapshot["sampled_monotonic_ns"] - snapshot["monotonic_ns"] == self.observation_offset_ns
        assert snapshot["oldest_sensor_monotonic_ns"] == tick_ns
        assert snapshot["valid_until_ns"] == tick_ns + int(self.cfg.max_observation_age_s * 1e9)
        return snapshot

    def start_prediction(self):
        runtime = self.runtime
        if self.inflight is not None or runtime._pending is None:
            return
        if not runtime._rtc.ready(self.now_ns):
            return
        if self.now_ns - runtime._last_started_ns < self.cfg.refresh_steps * PERIOD_NS:
            return
        generation, snapshot, _ = runtime._pending
        runtime._pending = None
        snapshot = {**snapshot, "_generation": generation}
        assert runtime._input_is_current(generation, snapshot)
        snapshot = self.contract.prepare_snapshot(snapshot, self.cfg)
        request = snapshot["_rtc_context"]
        if request.parent_id is not None and request.continuity_epoch != runtime._rtc.epoch:
            request = replace(
                request,
                parent_id=None,
                parent_start=0,
                continuity_epoch=runtime._rtc.epoch,
                reason="history_changed",
            )
            snapshot = {**snapshot, "_rtc_context": request}
        runtime._last_started_ns = self.now_ns
        runtime.stats["started"] += 1
        predicted = self.predictor(snapshot)
        predicted.rtc_info.validate(request, self.cfg.chunk_steps, mode=self.cfg.rtc_mode)
        self.inflight = (self.now_ns + INFERENCE_NS, snapshot, predicted)

    def finish_predictions_before(self, poll_ns):
        while self.inflight is not None and self.inflight[0] <= poll_ns:
            self.now_ns, snapshot, predicted = self.inflight
            self.inflight = None
            runtime = self.runtime
            info = predicted.rtc_info
            snapshot = {**snapshot, "_rtc_info": info}
            runtime.stats["completed"] += 1
            accepted = runtime._rtc.accept_result(snapshot, info, self.now_ns)
            self.completions.append((self.now_ns, info, accepted))
            if accepted:
                runtime._result = (snapshot, predicted.actions)
            else:
                runtime.stats["superseded"] += 1
            self.start_prediction()

    def run(self, *, duration_ns=2_400_000_000, skipped_cycles=()):
        last_cycle = -1
        for poll_ns in range(ORIGIN_NS, ORIGIN_NS + duration_ns + 1, POLL_NS):
            self.finish_predictions_before(poll_ns)
            self.now_ns = poll_ns
            ready_ns = max(OBSERVATION_READY_NS, self.observation_offset_ns)
            cycle = (poll_ns - ORIGIN_NS - ready_ns) // CYCLE_NS
            if cycle >= 0 and cycle != last_cycle:
                last_cycle = cycle
                if cycle in skipped_cycles:
                    self.skipped.append((cycle, self.inflight))
                else:
                    snapshot = self.snapshot(cycle)
                    assert snapshot["sampled_monotonic_ns"] <= poll_ns
                    self.polls.append(poll_ns)
                    self.runtime.shadow_step(
                        snapshot,
                        control_tick_ns=ORIGIN_NS + cycle * CYCLE_NS,
                        now_ns=poll_ns,
                    )
            self.start_prediction()
        return self.runtime.report()["rtc"]


@pytest.fixture
def cadence(monkeypatch, request):
    mode, offset_ns = request.param if isinstance(request.param, tuple) else (request.param, 0)
    case = ShadowCadence(monkeypatch, mode, observation_offset_ns=offset_ns)
    try:
        yield case
    finally:
        case.runtime.close()


@pytest.mark.parametrize(
    "cadence",
    [
        pytest.param((mode, offset_ms * 1_000_000), id=f"{mode}-observation-{offset_ms}ms")
        for mode in ("guided", "trained")
        for offset_ms in (0, 1, 2, 5)
    ],
    indirect=True,
)
def test_shadow_poll_jitter_keeps_slow_conditioned_chunks_continuously_installed(cadence):
    rtc = cadence.run()
    # A regular 30 Hz Session looks irregular when sampled by the CLI's 5 ms poll.
    assert set(np.diff(cadence.polls)) == {30_000_000, 35_000_000}
    assert cadence.runtime._thread is None
    assert cadence.runtime.stats["submitted"] == 0
    assert rtc["effective"]
    assert rtc[f"{cadence.cfg.rtc_mode}_conditioned"] >= 3
    discontinuities = [
        {
            "at_ms": (now_ns - ORIGIN_NS) / 1e6,
            "observed_ms": (trace["observed_ns"] - ORIGIN_NS) / 1e6,
            "previous_index": previous["index"],
            "index": trace["index"],
        }
        for (_, previous), (now_ns, trace) in zip(cadence.receipts, cadence.receipts[1:], strict=False)
        if previous["block_id"] == trace["block_id"] and trace["index"] != previous["index"] + 1
    ]
    assert rtc["model_guided_installed"] >= 3, {
        "installed": rtc["model_guided_installed"],
        "max_consecutive": rtc["max_consecutive_model_guided_installed"],
        "invalidation_reasons": rtc["invalidation_reasons"],
        "discarded_stale_guidance": rtc.get("discarded_stale_guidance", 0),
        "discontinuities": discontinuities,
    }
    assert rtc["max_consecutive_model_guided_installed"] >= 3
    assert rtc["steady_guided_install_fraction"] == 1
    assert rtc.get("discarded_stale_guidance", 0) == 0
    assert not rtc["invalidation_reasons"]
    assert set(cadence.epochs) == {0}
    assert all(accepted for _, _, accepted in cadence.completions)

    previous = {}
    for now_ns, trace in cadence.receipts:
        assert trace["planned_ns"] <= now_ns < trace["dispatch_deadline_ns"]
        block = trace["block_id"]
        if block in previous:
            assert trace["index"] == previous[block] + 1
        previous[block] = trace["index"]
    assert len(previous) >= 4  # bootstrap, then at least three conditioned installs


@pytest.mark.parametrize("cadence", ["guided", "trained"], indirect=True)
def test_shadow_actual_missing_cycle_invalidates_inflight_conditioning(cadence):
    rtc = cadence.run(skipped_cycles={18})
    [(cycle, inflight)] = cadence.skipped
    assert cycle == 18 and inflight is not None
    assert inflight[2].rtc_info.applied  # the missing cycle occurs during guided inference
    reasons = rtc["invalidation_reasons"]
    assert reasons.get("dispatch_discontinuity", 0) + reasons.get("dispatch_gap", 0) >= 1
    assert max(cadence.epochs) > 0
    assert any(info.applied and not accepted for _, info, accepted in cadence.completions)
    assert rtc.get("discarded_stale_guidance", 0) >= 1
    assert cadence.runtime.stats["submitted"] == 0


@pytest.mark.parametrize("cadence", ["guided", "trained"], indirect=True)
def test_shadow_late_observer_cannot_extend_expired_publication_window(cadence):
    cadence.run(duration_ns=1_200_000_000)
    assert cadence.runtime._rtc.anchor is not None
    previous_receipts = len(cadence.receipts)
    previous_epoch = cadence.runtime._rtc.epoch
    cycle = (cadence.now_ns - ORIGIN_NS) // CYCLE_NS + 1
    tick_ns = ORIGIN_NS + cycle * CYCLE_NS
    # At the exclusive deadline, neither a retained target nor this tick's new
    # target is publishable. Observation freshness must not extend that window.
    cadence.now_ns = tick_ns + 2 * PERIOD_NS
    cadence.runtime.shadow_step(cadence.snapshot(cycle), control_tick_ns=tick_ns, now_ns=cadence.now_ns)
    assert len(cadence.receipts) == previous_receipts
    assert cadence.runtime._rtc.epoch > previous_epoch
    assert cadence.runtime._rtc.anchor is None
    assert cadence.runtime.report()["rtc"]["invalidation_reasons"]["dispatch_gap"] >= 1
    assert cadence.runtime.stats["submitted"] == 0


@pytest.mark.parametrize("cadence", ["guided", "trained"], indirect=True)
def test_using_reporting_poll_as_control_clock_reproduces_the_field_failure(cadence, monkeypatch):
    def old_poll_clock(snapshot, *, control_tick_ns, now_ns=None):
        # Reproduce the old CLI path explicitly; the new helper rejects mixed clocks.
        proposal = cadence.runtime.step(snapshot, now_ns=now_ns)
        cadence.runtime.simulate_dispatch(snapshot, proposal, now_ns=now_ns)
        return proposal

    monkeypatch.setattr(cadence.runtime, "shadow_step", old_poll_clock)
    rtc = cadence.run()
    assert rtc["invalidation_reasons"].get("dispatch_discontinuity", 0) > 0
    assert rtc.get("discarded_stale_guidance", 0) > 0
    assert not rtc["effective"]
    assert rtc["model_guided_installed"] == 0


@pytest.mark.parametrize("cadence", ["guided", "trained"], indirect=True)
def test_duplicate_capture_tick_does_not_create_an_extra_simulated_receipt(cadence):
    cadence.run(duration_ns=1_200_000_000)
    tick_ns = cadence.runtime._shadow_control_tick_ns
    cycle = (tick_ns - ORIGIN_NS) // CYCLE_NS
    before_count = cadence.runtime.report()["rtc"]["simulated_receipts"]
    before_epoch = cadence.runtime._rtc.epoch
    before_receipts = len(cadence.receipts)
    assert (
        cadence.runtime.shadow_step(
            cadence.snapshot(cycle), control_tick_ns=tick_ns, now_ns=cadence.now_ns + POLL_NS
        )
        is None
    )
    assert cadence.runtime.report()["rtc"]["simulated_receipts"] == before_count
    assert cadence.runtime._rtc.epoch == before_epoch
    assert len(cadence.receipts) == before_receipts


@pytest.mark.parametrize("sensor_offset_ns", [-1_000_000, 0, 1_000_000])
def test_policy_cycle_reference_preserves_actual_samples_and_conservative_expiry(sensor_offset_ns):
    cfg = policy.PolicyConfig(task="clock semantics", max_observation_age_s=2)
    contract = policy.PolicyContract(["arm.q"], ["arm.q"], {}, 30)
    cycle_ns = 5_000_000_000
    observed_ns = cycle_ns + 2_000_000
    sensor_ns = cycle_ns + sensor_offset_ns
    samples = {"arm": {"sample_id": 1, "receive_monotonic_ns": sensor_ns}}
    args = ("timing", 1, observed_ns, {"arm.q": 0.1}, samples, {"arm.q": True}, cfg)

    snapshot = contract.snapshot(*args, control_tick_ns=cycle_ns)
    assert snapshot["monotonic_ns"] == cycle_ns
    assert snapshot["sampled_monotonic_ns"] == observed_ns
    assert snapshot["oldest_sensor_monotonic_ns"] == sensor_ns
    assert snapshot["samples"] == samples
    assert snapshot["valid_until_ns"] == min(sensor_ns, cycle_ns) + 2_000_000_000

    # Callers that omit the RTC reference retain the original observation clock.
    legacy = contract.snapshot(*args)
    assert legacy["monotonic_ns"] == observed_ns
    assert legacy["samples"] == samples
    assert legacy["valid_until_ns"] == sensor_ns + 2_000_000_000


def test_policy_cycle_reference_cannot_hide_a_sensor_expiring_during_observation():
    cfg = policy.PolicyConfig(task="freshness boundary", max_observation_age_s=2)
    contract = policy.PolicyContract(["arm.q"], ["arm.q"], {}, 30)
    cycle_ns = 5_000_000_000
    observed_ns = cycle_ns + 2_000_000
    # Fresh at cycle entry by 0.5 ms, stale when the observation read completes.
    sensor_ns = cycle_ns - 2_000_000_000 + 500_000
    with pytest.raises(ValueError, match="Stale policy sensor"):
        contract.snapshot(
            "timing",
            1,
            observed_ns,
            {"arm.q": 0.1},
            {"arm": {"sample_id": 1, "receive_monotonic_ns": sensor_ns}},
            {"arm.q": True},
            cfg,
            control_tick_ns=cycle_ns,
        )


@pytest.mark.parametrize("observation_offset_ns", [0, 1_000_000, 2_000_000, 5_000_000])
def test_readonly_mock_session_exposes_real_cycle_and_read_completion(
    tmp_path, monkeypatch, observation_offset_ns
):
    from linker_lerobot.recording import Session, SessionConfig, session as session_module
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig

    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(n_joints=2),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
            observe_only=True,
            policy_observe=True,
        )
    )
    session._connect()
    try:
        session.status.state = "teleop"
        cfg = policy.PolicyConfig(task="session clock semantics", max_observation_age_s=2)
        # This timing-only Session has no cameras or model; retain every real
        # mock joint field without invoking training-camera preflight.
        names = list(session.robot.action_features)
        contract = policy.PolicyContract(names, names, {}, session.config.fps)
        clock = [ORIGIN_NS]
        times = SimpleNamespace(
            monotonic_ns=lambda: clock[0],
            monotonic=lambda: clock[0] / 1e9,
            time_ns=lambda: 1_700_000_000_000_000_000 + clock[0],
        )
        monkeypatch.setattr(session_module, "time", times)
        read_observation = session.robot.get_observation

        def delayed_observation():
            observation = read_observation()
            clock[0] = session._cycle_started_ns + observation_offset_ns
            for sample in session.robot.last_capture["samples"].values():
                sample["receive_monotonic_ns"] = session._cycle_started_ns
            return observation

        def forbidden(*args, **kwargs):
            pytest.fail("observe-only timing regression attempted to dispatch an action")

        monkeypatch.setattr(session.robot, "get_observation", delayed_observation)
        monkeypatch.setattr(session.robot, "send_action", forbidden)
        monkeypatch.setattr(session, "submit_policy_action", forbidden)
        # These are actual, irregular cycle origins, not tick_number * period.
        for cycle_ns in (ORIGIN_NS, ORIGIN_NS + CYCLE_NS, ORIGIN_NS + 2 * PERIOD_NS + 600_000):
            clock[0] = cycle_ns
            session._cycle_started_ns = cycle_ns
            session._tick()
            observed = session._policy_observation
            assert observed["control_tick_ns"] == cycle_ns
            assert observed["monotonic_ns"] == cycle_ns + observation_offset_ns
            assert session._last_observed_mono_ns == observed["monotonic_ns"]
            assert session.status.last_action == {}
            raw, samples, validity = session._sensor_snapshot
            assert all(sample["receive_monotonic_ns"] == cycle_ns for sample in samples.values())
            snapshot = contract.snapshot(
                session._session_id,
                observed["observation_id"],
                observed["monotonic_ns"],
                raw,
                samples,
                validity,
                cfg,
                prepare_images=False,
                control_tick_ns=observed["control_tick_ns"],
            )
            assert snapshot["monotonic_ns"] == cycle_ns
            assert snapshot["sampled_monotonic_ns"] == cycle_ns + observation_offset_ns
            assert snapshot["samples"] == samples
            assert snapshot["valid_until_ns"] == cycle_ns + 2_000_000_000
        assert session.status.tick == 3
        assert session._thread is None
    finally:
        session._disconnect()


@pytest.mark.parametrize("cadence", ["guided", "trained"], indirect=True)
def test_shadow_rejects_a_reference_from_a_different_clock(cadence):
    cycle = 1
    tick_ns = ORIGIN_NS + cycle * CYCLE_NS
    cadence.now_ns = tick_ns + POLL_NS
    with pytest.raises(ValueError, match="same control-cycle reference"):
        cadence.runtime.shadow_step(
            cadence.snapshot(cycle), control_tick_ns=tick_ns + 1, now_ns=cadence.now_ns
        )
    assert cadence.runtime._shadow_control_tick_ns is None
    assert not cadence.receipts
    assert cadence.runtime.stats["submitted"] == 0
