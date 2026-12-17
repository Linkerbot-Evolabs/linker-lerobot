"""One synchronous control step; Session retains scheduling and request ownership."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from linker_lerobot.processor import HandCommandStep, find_step
from linker_lerobot.robots import StaleObservationError

if TYPE_CHECKING:
    from linker_lerobot.recording.session import Session

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TickResult:
    """Outcome of a step, including steps stopped before command dispatch."""

    observation_id: int
    action_valid: bool
    recorded_frames: int


class ControlLoop:
    """Run existing processing and arbitration on the Session's control thread."""

    def __init__(self, session: Session):
        self.session = session
        self._feedback_paused = False

    def step(self, *, clock=time) -> TickResult:
        session = self.session
        session._tick_source = session._tick_pending = None
        try:
            self._step(clock)
        finally:
            self._account_tick()
        return TickResult(
            self.session._observation_id,
            self.session._last_action_valid,
            self.session._frame_count,
        )

    def _account_tick(self) -> None:
        """Feed the per-second smoothness window; diagnostics never fail a tick."""
        session = self.session
        window = getattr(session, "_loop_window", None)
        if window is None or getattr(session, "_policy_runtime", None) is None:
            return
        try:
            arbiter = session._arbiter
            summary = window.tick(
                source=session._tick_source,
                pending=session._tick_pending,
                recording=session._episode is not None,
                rollout=bool(session._rollout_enabled),
                operator_hold=bool(arbiter is not None and arbiter.operator_owned),
                paused=bool(session._pico_paused or session._policy_runtime._paused),
                period_ms=(getattr(session, "_control_timing", None) or {}).get("period_ms"),
            )
            if summary is not None:
                from linker_lerobot.gc_watch import take_window

                session._journal_loop_event(
                    "tick_window", **summary, **take_window(), policy=session._policy_runtime.take_window()
                )
        except Exception:  # noqa: BLE001
            logger.debug("tick window accounting failed", exc_info=True)

    def _feedback_stale(self, exc: StaleObservationError, *, phase: str) -> None:
        """Hold without publishing targets from old feedback, retaining the fault budget."""
        from linker_lerobot.recording.input_pause import set_input_pause

        session = self.session
        # Native Pico runs outside this loop: stopping the tick alone does not stop it.
        set_input_pause(session, "feedback_stale", True)
        session.robot.cancel_pending_targets()
        if session._policy_runtime:
            session._policy_runtime.invalidate()
            session._arbiter.clear_policy()
        if not self._feedback_paused:
            session._journal_loop_event("stale_observation", phase=phase, error=str(exc))
            session._home_hold = None
            step = find_step(session.teleop_proc, HandCommandStep) if session.teleop_proc else None
            if step is not None:
                # External executors need their normal confirmed shutdown; do not
                # treat an unconfirmed stop as a recoverable in-process pause.
                if step.has_external_executors:
                    raise exc
                step.reset()
            session._hand_inputs.clear()
            session._hand_owned.clear()
            self._feedback_paused = True
        if getattr(session.config.teleop, "type", None) == "linker_pico":
            session._pico_paused = True
        session.status.engaged = False
        session.input_notice = "关节反馈过期，已暂停控制；反馈恢复后请松开输入，再重新接管。"
        session._last_action_valid = False
        session._capture_gap = True
        session._capture_gaps += 1
        session.status.stale_ticks += 1
        session._diagnostic_tick("stale_observation", error=f"{phase}: {exc}")
        if session.status.stale_ticks > session.config.stale_tolerance_ticks:
            # Hand/unknown/multiple feedback faults must not start an arm SDK
            # recovery selected by client dictionary order. Keep input disabled
            # and fail closed; only an identified single arm can use its recovery.
            group = exc.groups[0] if len(exc.groups) == 1 else None
            if (
                group in {"left_arm", "right_arm"}
                and session.arm_recovery
                and session.arm_recovery.fault(str(exc), side=group.removesuffix("_arm"))
            ):
                return
            raise exc
        logger.warning("stale feedback during %s (%d): %s", phase, session.status.stale_ticks, exc)

    def _step(self, clock) -> None:
        session = self.session
        tick_ns = clock.monotonic_ns()
        previous = getattr(session, "_previous_tick_ns", None)
        session._control_timing = {
            "started_monotonic_ns": tick_ns,
            "period_ms": (tick_ns - previous) / 1e6 if previous else None,
        }
        session._previous_tick_ns = tick_ns
        robot = session.robot
        session._last_action_valid = False
        if session._control_stream:
            session._control_stream.check()
        if session._recorder:
            session._recorder.check()
            notice = getattr(session._recorder, "overflow_notice", "")
            if notice and not session.input_notice:
                session.input_notice = notice
        observed_ns, observed_mono = clock.time_ns(), clock.monotonic_ns()
        try:
            obs = robot.get_observation()
            observed_ns, observed_mono = clock.time_ns(), clock.monotonic_ns()
        except StaleObservationError as exc:
            self._feedback_stale(exc, phase="observation")
            return
        if self._feedback_paused:
            from linker_lerobot.recording.input_pause import set_input_pause

            # The teleoperator requires neutral input before it can engage again.
            # Keep the stale counter until dispatch also sees fresh feedback.
            set_input_pause(session, "feedback_stale", False)
        if any(
            not robot.last_capture.get("validity", {}).get(k, False) or not np.isfinite(obs.get(k, np.nan))
            for k in robot.action_features
        ):
            raise RuntimeError("Invalid position feedback; control dispatch blocked")
        session._control_timing["observation_ms"] = (clock.monotonic_ns() - tick_ns) / 1e6
        obs_processed = session.obs_proc(obs)
        session._observation_id += 1
        if session._arbiter is not None:
            session._arbiter.observe(session._observation_id, observed_mono)
        with session._lock:
            session._last_observed_mono_ns = observed_mono
            samples = {}
            for key, sample in robot.last_capture.get("samples", {}).items():
                old_stamp = session._health_samples.get(key, {}).get("source_stamp_ns")
                stamp = sample.get("source_stamp_ns")
                samples[key] = {
                    **sample,
                    "receive_monotonic_ns": sample.get("receive_monotonic_ns", observed_mono),
                    "timestamp_regressed": bool(
                        stamp is not None and old_stamp is not None and stamp < old_stamp
                    ),
                }
            session._health_samples = samples
            if session.config.policy_observe:
                # Only the explicit sensor acceptance path copies images for an external reader.
                import copy

                session._sensor_snapshot = (
                    copy.deepcopy(obs_processed),
                    copy.deepcopy(samples),
                    dict(robot.last_capture.get("validity", {})),
                )
            session._policy_observation = {
                "observation_id": session._observation_id,
                "monotonic_ns": observed_mono,
                "control_tick_ns": getattr(session, "_cycle_started_ns", tick_ns),
                "state": {k: float(v) for k, v in obs_processed.items() if np.isscalar(v)},
            }
        session._diagnostic_tick("observation", observation=obs_processed)
        step = find_step(session.teleop_proc, HandCommandStep) if session.teleop_proc else None
        if step is not None:
            step.validity = robot.last_capture.get("validity", {})
            step.feedback_updated_at = clock.monotonic()
            step.feedback_samples = {
                side: robot.last_capture.get("samples", {}).get(f"{side}_hand", {}).get("sample_id")
                for side in robot.sides
            }
        if session.config.observe_only:
            session.status.stale_ticks = 0
            self._feedback_paused = False
            session.status.tick += 1
            session.status.engaged = False
            session.status.last_action = {}
            if session.teleop is not None:
                session.status.teleop = getattr(session.teleop, "status", {})
            session.status.last_observation = {
                k: float(v) for k, v in obs_processed.items() if isinstance(v, (int, float, np.floating))
            }
            if session._joint_monitor:
                session._joint_monitor.update(
                    session.status.last_observation, {}, {}, session.status.tick, observe_only=True
                )
            return
        raw_action = {}
        source = "hold"
        if session.teleop is not None:
            act = session.teleop.get_action()
            raw_action = dict(act)
            session._guard_pico_input(obs_processed)
            session._native_heartbeat(
                enabled=not session._pico_paused and not bool(getattr(session, "_input_pause_reasons", set()))
            )
            session.status.engaged = bool(float(act.get("engaged", 1.0)) > 0.5)
            events = (
                session.teleop.get_teleop_events() if hasattr(session.teleop, "get_teleop_events") else {}
            )
            if session.gestures.edit_pause.paused:
                from linker_lerobot.teleoperators.contract import TeleopAction

                act = TeleopAction(sides=tuple(robot.sides), engaged=False).to_dict()
                raw_action = dict(act)
                session.status.engaged = False
                events = {}
            if session._pico_paused:
                # Motion events stay suppressed while the Pico input is paused, but the
                # rollout switch must still reach the operator: without it a paused input
                # strands the session in a latched takeover until someone opens the web UI.
                events = {"rollout_toggle": True} if events.get("rollout_toggle") else {}
            session._apply_events(events)
            # An armed restore is deferred until the operator releases every input,
            # so it must run after this tick's action sample and events.
            session._poll_pending_restore()
            if session._stop.is_set():
                return
            act_processed = session.teleop_proc((act, obs_processed))
            source = "demo" if session.status.engaged else "hold"
            session.status.teleop = (
                getattr(session.teleop, "status", {})
                if not callable(getattr(session.teleop, "status", None))
                else {}
            )
        else:
            act_processed = session.teleop_proc(({}, obs_processed))
            session.status.engaged = False
        engaged_groups = set()
        explicit_pose_targets = any(key.endswith("_ee.target.active") for key in raw_action)
        for side in robot.sides:
            engaged = (
                float(
                    raw_action.get(
                        f"{side}_ee.engaged", False if explicit_pose_targets else session.status.engaged
                    )
                )
                > 0.5
            )
            if engaged:
                engaged_groups.add(f"{side}_arm")
            for input_name in ("primitive_id", "hold_primitive_id", "progress", "gripper"):
                key = f"{side}_hand.{input_name}"
                value = float(raw_action.get(key, -1))
                accepted = input_name == "gripper" or (
                    step is not None
                    and side
                    in (
                        step.accepted_inputs
                        if input_name in {"primitive_id", "hold_primitive_id"}
                        else step.progress_inputs
                    )
                )
                if (
                    accepted
                    and value >= 0
                    and (
                        input_name in {"primitive_id", "hold_primitive_id"}
                        or value != session._hand_inputs.get(key, -1)
                    )
                ):
                    session._hand_owned.add(f"{side}_hand")
                session._hand_inputs[key] = value
            if (
                session.config.teleop_is_joint_space
                and session.status.engaged
                and any(k.startswith(f"{side}_hand.") for k in raw_action)
            ):
                session._hand_owned.add(f"{side}_hand")
        arm_input_paused = session.gestures.edit_pause.paused or bool(
            session.status.teleop.get("waiting_for_reengage", False)
        )
        if arm_input_paused:
            engaged_groups.clear()
            for key in robot.action_features:
                if "_arm." in key:
                    act_processed[key] = float(obs_processed[key])
        home = None
        if session._home_hold is not None:
            if clock.monotonic() < session._home_until:
                act_processed = dict(session._home_hold)
                source = "home"
                home = act_processed
            else:
                session._home_hold = None
                step = find_step(session.teleop_proc, HandCommandStep) if session.teleop_proc else None
                if step is not None:
                    step.reset()
                session._hand_owned.clear()
        policy_snapshot = None
        receipt_session_id = None
        if session._policy_runtime is not None:
            runtime = session._policy_runtime
            # A teleop session keeps the policy disarmed until rollout_toggle; the operator's
            # clutch still pauses it per group once armed.
            rollout_off = session.config.teleop is not None and not session._rollout_enabled
            # A latched takeover keeps the policy from predicting until an explicit
            # hand-back; otherwise it would resume the moment the clutch is released.
            operator_owned = session._arbiter.operator_owned if session._arbiter is not None else set()
            paused = (
                bool(engaged_groups | session._hand_owned | operator_owned)
                or arm_input_paused
                or home is not None
                or rollout_off
            )
            snapshot = None
            try:
                if not paused:
                    snapshot = session._policy_contract.snapshot(
                        session._session_id,
                        session._observation_id,
                        observed_mono,
                        obs_processed,
                        samples,
                        robot.last_capture.get("validity", {}),
                        session._policy_config,
                        prepare_images=False,
                        control_tick_ns=getattr(session, "_cycle_started_ns", tick_ns)
                        if session._policy_config.rtc
                        else None,
                    )
            except (ValueError, KeyError) as exc:
                runtime.stats["invalid_observations"] += 1
                runtime.stats["last_error"] = str(exc)
                # Only this tick's inference request is skipped. Planned chunks keep
                # running under their own observation-age deadline; invalidating them
                # turned a single late camera frame into a ~0.5 s hold.
                session._journal_loop_event("policy_observation_skipped", error=str(exc))
                receipt_session_id = session._session_id
            if paused or runtime.failed:
                session._arbiter.clear_policy()
            policy_snapshot = snapshot
            proposal = runtime.step(
                snapshot, paused=paused, now_ns=getattr(session, "_cycle_started_ns", tick_ns)
            )
            if proposal is not None:
                try:
                    session.submit_policy_action(policy_id=session.config.policy_id, **proposal)
                    runtime.stats["submitted"] += 1
                except ValueError as exc:
                    runtime.stats["expired"] += 1
                    runtime.stats["last_error"] = str(exc)
                    session._arbiter.clear_policy()
        if session._arbiter is not None:
            from linker_lerobot.recording.arbitration import aggregate_source

            act_processed, session._tick_groups, session._intervention_events, session._policy_proposal = (
                session._arbiter.resolve(
                    obs_processed,
                    act_processed,
                    engaged_groups
                    | session._hand_owned
                    | ({f"{side}_arm" for side in robot.sides} if arm_input_paused else set()),
                    engaged_groups=engaged_groups,
                    home=home,
                )
            )
            source = aggregate_source(session._tick_groups)
            if any(event.get("event") == "start" for event in session._intervention_events):
                # Takeover starts a new validation chain. Without this reset the
                # teleop lane inherits the wait_started of the pre-rollout chain and
                # the first human target trips the 100 ms no-progress guard, which
                # pauses recovery and powers the arm off.
                session.robot.cancel_pending_targets(reset_wait=True)
        if session._pico_paused:
            act_processed = {key: float(obs_processed[key]) for key in robot.action_features}
            source = "hold"
        world = getattr(robot, "simulation", None)
        if world is not None and source != "home":
            # Pose replay also writes the simulated servos. Hold their applied setpoints
            # across handoff: feeding load-deflected measurements back would cause drift.
            for side in robot.sides:
                owner = session._tick_groups.get(f"{side}_arm", {}).get("action_source")
                # Pico keeps specifying the clutch-relative TCP pose after the controller
                # stops moving. Allow the rate-limited IK to finish following that pose.
                moving = raw_action.get(f"{side}_ee.engaged") and (
                    raw_action.get(f"{side}_ee.target.active")
                    or any(value for key, value in raw_action.items() if key.startswith(f"{side}_ee.delta."))
                )
                if owner == "hold" or (
                    owner in {"demo", "human"} and not session.config.teleop_is_joint_space and not moving
                ):
                    for key in world.arms[side].keys:
                        act_processed[key] = world.targets[key]
                hand_owner = session._tick_groups.get(f"{side}_hand", {}).get("action_source")
                if session._pico_paused or hand_owner == "hold":
                    for name in robot.hands[side].joint_names:
                        key = f"{side}_hand.{name}.pos"
                        act_processed[key] = world.targets[key]
        demo_tick = world is not None and world.demo_active
        if demo_tick:
            act_processed.update(world.demo_targets())
            for group in ("right_arm", "right_hand"):
                session._tick_groups[group].update(
                    action_source="demo", controller="simulation_script", engaged=True
                )
            source = "demo"
        to_send = session.robot_proc((act_processed, obs_processed))
        external = {}
        external_samples = {}
        if session.config.hand_mode == "gesture_node":
            step = find_step(session.teleop_proc, HandCommandStep)
            external, external_samples = step.command_snapshot(
                {side: hand.joint_names for side, hand in robot.hands.items()},
                strict=session._episode is not None,
            )
        from linker_lerobot.robots.arm.recovery_client import TargetValidationPending

        dispatch_ns = clock.monotonic_ns()
        session._control_timing["dispatch_started_monotonic_ns"] = dispatch_ns
        session._control_timing["processing_ms"] = (dispatch_ns - tick_ns) / 1e6 - session._control_timing[
            "observation_ms"
        ]
        try:
            policy_proposal = session._policy_proposal if source == "policy" else None
            rtc_trace = (policy_proposal or {}).get("policy_trace")
            if rtc_trace is None and policy_proposal:
                proposal = policy_proposal
                rtc_trace = {
                    "session_id": session._session_id,
                    "generation": session._policy_runtime._generation if session._policy_runtime else None,
                    "observation_id": proposal["observation_id"],
                    "policy_sequence": proposal["sequence"],
                    "observed_ns": proposal["observation_monotonic_ns"],
                    "valid_until_ns": proposal["valid_until_ns"],
                }
            if rtc_trace and session._policy_config:
                rtc_trace = {
                    **rtc_trace,
                    "validation_headroom_fraction": session._policy_config.execution.validation_headroom_fraction,
                }
            # No executable policy slot means a fresh measured hold. Omitting
            # targets lets Robot use its own current feedback for that hold,
            # rather than validating a noisy earlier observation as motion.
            dispatch_action = {} if world is None and session._policy_runtime and source == "hold" else to_send
            if source in {"demo", "human", "mixed", "hold"}:
                from linker_lerobot.processor import EEDeltaToJointsStep

                ik_step = find_step(session.teleop_proc, EEDeltaToJointsStep)
                if ik_step:
                    active_sides = {
                        side
                        for side in robot.sides
                        if session._arbiter is None
                        or session._tick_groups.get(f"{side}_arm", {}).get("action_source")
                        in {"demo", "human", "hold"}
                    }
                    if demo_tick:
                        active_sides.discard("right")
                    dispatch_action = ik_step.prepare_dispatch(dispatch_action, active_sides=active_sides)
            sent = (
                robot.send_action(dispatch_action, policy_trace=rtc_trace)
                if rtc_trace
                else robot.send_action(dispatch_action)
            )
            if demo_tick and not world.demo_active:
                session._release_demo_input()
            session._control_timing["dispatch_ms"] = (clock.monotonic_ns() - dispatch_ns) / 1e6
            for side, arm in robot.arms.items():
                if getattr(arm, "external_control", False):
                    native_request = robot.last_dispatch[f"{side}_arm"]["requested"]
                    to_send.update(
                        {
                            f"{side}_arm.{name}.pos": float(native_request[i])
                            for i, name in enumerate(arm.joint_names)
                        }
                    )
            sent.update(external)
            for side, sample in external_samples.items():
                robot.last_dispatch[f"{side}_hand"] = {
                    "sent": sample.value.tolist(),
                    "dispatched": True,
                    "command_time_ns": sample.receive_time_ns,
                    "source": "external_command_subscription",
                    "acknowledged": None,
                }
            # A hold/re-anchor after a missed control interval is real output, but
            # must not become a continuous demonstration transition.
            session._last_action_valid = not any(
                entry.get("command_discontinuity")
                for entry in getattr(robot, "last_dispatch", {}).values()
                if isinstance(entry, dict)
            )
        except TargetValidationPending as exc:
            session._control_timing["dispatch_ms"] = (clock.monotonic_ns() - dispatch_ns) / 1e6
            # Silent skips are the visible "brief stop": every early return here
            # publishes nothing and writes no control step.
            pending_fields = {"reason": exc.reason, "source": source}
            pending_fields.update(
                {
                    key: value
                    for key, value in (exc.context or {}).items()
                    if key
                    in {
                        "planned_lead_ms",
                        "queue_selected",
                        "queue_lanes",
                        "queue_pending_lanes",
                        "queue_last_cancel_ms",
                        "trace_block",
                        "trace_index",
                    }
                }
            )
            runtime = session._policy_runtime
            if runtime is not None:
                pending_fields["policy_stats"] = {
                    key: runtime.stats.get(key)
                    for key in ("installed", "superseded", "expired_chunks", "skipped_steps")
                }
                rtc = getattr(runtime, "_rtc", None)
                if rtc is not None:
                    pending_fields["rtc_counts"] = dict(getattr(rtc, "counts", {}))
            session._journal_loop_event("validation_pending", **pending_fields)
            session._tick_source, session._tick_pending = source, exc.reason or "unknown"
            session._diagnostic_tick(
                "validation_pending",
                observation=obs_processed,
                requested=to_send,
                error={"reason": exc.reason, "message": str(exc), **exc.context},
            )
            if session._policy_runtime:
                clear = session._policy_runtime.dispatch_feedback(
                    policy_snapshot, {}, {}, {}, error=exc.reason, session_id=receipt_session_id
                )
                if clear:
                    session._journal_loop_event("policy_cancel", cause="runtime_clear")
                    session._arbiter.clear_policy()
                    robot.cancel_pending_targets()
            from linker_lerobot.processor import EEDeltaToJointsStep

            step = find_step(session.teleop_proc, EEDeltaToJointsStep)
            if step:
                step.validation_pending(exc.reason)
            session._capture_gap = True
            return
        except Exception as exc:
            if (
                isinstance(exc, StaleObservationError)
                and not robot.last_dispatch
                and not getattr(robot, "_external_motion_fault", None)
            ):
                self._feedback_stale(exc, phase="dispatch")
                return
            session._diagnostic_tick(
                "dispatch_error",
                observation=obs_processed,
                requested=to_send,
                error=f"{type(exc).__name__}: {exc}",
            )
            if session._policy_runtime:
                session._policy_runtime.invalidate()
                session._arbiter.clear_policy()
            robot.cancel_pending_targets()
            if session._episode is not None:
                session._capture_sample(
                    obs_processed,
                    {},
                    observed_ns,
                    observed_mono,
                    action_valid=False,
                    source="safety",
                    raw_action=raw_action,
                    requested=to_send,
                )
                session._episode.outcome = "aborted"
                session._episode.outcome_reason = "dispatch_error"
            raise
        session._tick_source = source
        session.status.stale_ticks = 0
        if self._feedback_paused:
            self._feedback_paused = False
            session.input_notice = "关节反馈已恢复；请松开输入，再重新接管。"
        session._diagnostic_tick("dispatch", observation=obs_processed, requested=to_send, sent=sent)
        if session._policy_runtime:
            clear = session._policy_runtime.dispatch_feedback(
                policy_snapshot,
                sent,
                robot.last_dispatch,
                session._tick_groups,
                session_id=receipt_session_id,
            )
            if clear:
                session._journal_loop_event("policy_cancel", cause="runtime_clear_post_dispatch")
                session._arbiter.clear_policy()
                robot.cancel_pending_targets()
        if getattr(session.config.teleop, "type", None) == "linker_pico":
            from copy import deepcopy

            from linker_lerobot.processor import EEDeltaToJointsStep

            ik_step = find_step(session.teleop_proc, EEDeltaToJointsStep)
            if ik_step:
                session.status.teleop["motion_tracking"] = deepcopy(ik_step.tracking_status)
        native = {
            side: arm.diagnostics()
            for side, arm in robot.arms.items()
            if getattr(arm, "external_control", False)
        }
        if native:
            session.status.teleop["native_control"] = native
        if session._episode is not None:
            session._capture_sample(
                obs_processed,
                sent,
                observed_ns,
                observed_mono,
                action_valid=session._last_action_valid,
                source=source,
                raw_action=raw_action,
                requested=to_send,
            )
        if session._episode is not None:
            session._frame_count += 1
            session.status.episode_frames = session._frame_count
            session.status.episode_elapsed_s = clock.monotonic() - session._episode_t0
        session.status.tick += 1
        session.status.last_action = {k: float(v) for k, v in sent.items()}
        session.status.last_observation = {
            k: float(v) for k, v in obs_processed.items() if isinstance(v, (int, float, np.floating))
        }
        step = find_step(session.teleop_proc, HandCommandStep) if session.teleop_proc else None
        if step is not None:
            session.status.hand = step.snapshot()
        if session._pico_abort_reason and session._episode is not None:
            session._episode.valid = False
            session._episode.invalid_reason = session._pico_abort_reason
            session._episode.outcome = "aborted"
            session._episode.outcome_reason = session._pico_abort_reason
            session._finish_episode(valid=False, discard=False)
        session._pico_abort_reason = ""
        from linker_lerobot.processor import SafetyClampStep

        clamp = find_step(session.teleop_proc, SafetyClampStep) if session.teleop_proc else None
        session.status.clamped = list(clamp.last_clamped) if clamp else []
        if session._joint_monitor:
            session._joint_monitor.update(
                session.status.last_observation,
                session.status.last_action,
                session._tick_groups,
                session.status.tick,
            )
