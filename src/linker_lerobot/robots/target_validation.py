"""Exact-target approvals and independent policy validation lanes.

This service never writes hardware targets. The robot retains the final all-group
preflight and publication loop, including the possibility of partial IO failures.
"""

from __future__ import annotations

import logging
import time
from collections.abc import MutableMapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from linker_lerobot import diagnostics as diag
from linker_lerobot.robots.errors import InvalidJointStateError

logger = logging.getLogger(__name__)


@dataclass
class PendingValidation:
    started: float
    targets: list
    holds: frozenset[str]
    futures: list
    completed_at: dict[str, float] = field(default_factory=dict)


_LANE_FIELDS = {
    "_pending_validated_targets": "pending",
    "_next_validation_candidates": "next_candidates",
    "_validation_wait_started": "wait_started",
    "_validation_restarts": "restarts",
}


class _LaneStateView(MutableMapping):
    """Compatibility view for diagnostics that previously inspected lane.state."""

    def __init__(self, lane):
        self.lane = lane

    def __getitem__(self, key):
        return getattr(self.lane, _LANE_FIELDS[key])

    def __setitem__(self, key, value):
        setattr(self.lane, _LANE_FIELDS[key], value)

    def __delitem__(self, key):
        raise TypeError("Validation lane fields cannot be deleted")

    def __iter__(self):
        return iter(_LANE_FIELDS)

    def __len__(self):
        return len(_LANE_FIELDS)


@dataclass
class ValidationLane:
    pending: PendingValidation | None = None
    next_candidates: list | None = None
    wait_started: float | None = None
    restarts: int = 0

    @property
    def state(self):
        return _LaneStateView(self)

    def cancel(self, robot, reason="execution_reset"):
        with robot.target_validator.use_lane(self):
            robot.target_validator.cancel(reason=reason)


class TargetValidator:
    """Own approval state on the robot's single control thread.

    Methods may read feedback and request remote validation, but never publish
    hardware targets. Future callbacks only timestamp their original request;
    callers must serialize lane selection, validation and cancellation.
    """

    def __init__(self, robot, *, clock=None):
        self.robot = robot
        self._clock = clock if clock is not None else lambda: time
        self.default_lane = ValidationLane()
        self.lane = self.default_lane
        self._recovery_stale_since = None

    @property
    def in_policy_lane(self):
        return self.lane is not self.default_lane

    @contextmanager
    def use_lane(self, lane: ValidationLane):
        """Scope operations to one lane and restore the previous lane on exit.

        This context does not lock or copy state. Use it only on the owning
        control thread; cancellation inside it leaves other lanes untouched.
        """
        previous = self.lane
        self.lane = lane
        try:
            yield self
        finally:
            self.lane = previous

    def cancel(self, *, reason=None, reset_wait=True):
        pending = self.lane.pending
        if reason is not None and pending is not None:
            self.event("cancelled", cancel_reason=reason)
        if pending:
            for future, _, _, _ in pending.futures:
                future.cancel()
        self.lane.pending = None
        self.lane.next_candidates = None
        if reset_wait:
            self.lane.wait_started = None
            self.lane.restarts = 0

    def snapshot(self):
        """Return current-lane counters without polling futures or changing state.

        Call on the control thread. The returned dictionary is independent of
        the lane and contains no targets, future objects or hardware handles.
        """
        pending = self.lane.pending
        return {
            "pending": pending is not None,
            "requests": len(pending.futures) if pending else 0,
            "wait_started": self.lane.wait_started,
            "restarts": self.lane.restarts,
        }

    @staticmethod
    def _is_measured_hold(candidate):
        return np.max(np.abs(candidate[3] - np.asarray(candidate[4]["measured"]))) <= 1e-10

    @staticmethod
    def _thread_stacks(limit=8):
        """Compact stacks of every live thread; only attached to timeout events."""
        import sys
        import threading
        import traceback
        from pathlib import Path

        names = {thread.ident: thread.name for thread in threading.enumerate()}
        stacks = []
        for ident, frame in sys._current_frames().items():
            frames = traceback.extract_stack(frame, limit=limit)
            stacks.append(
                {
                    "thread": names.get(ident, str(ident)),
                    "at": [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames],
                }
            )
        return stacks

    def event(self, reason, pending=None, *, trace=None, **detail):
        pending = pending or self.lane.pending
        started = self.lane.wait_started
        now = self._clock().monotonic()
        progress_started = getattr(getattr(self.robot, "_policy_targets", None), "wait_started", None)
        ctx = getattr(self.robot, "_ctx", None)
        context = {
            "reason": reason,
            "wait_ms": (now - started) * 1000 if started is not None else 0.0,
            # A late service response and a stalled callback pool look identical
            # without this: it is the client-side budget that actually fired.
            "executor_gap_ms": ctx.executor_gap_ms() if ctx is not None else None,
            **(
                {
                    "executor_stalled_ms": ctx.executor_stalled_ms(),
                    "executor_cpu_gap_ms": ctx.executor_cpu_gap_ms(),
                    "executor_sched_wait_ms": ctx.executor_sched_wait_ms(),
                    "thread_stacks": self._thread_stacks(),
                }
                if reason in {"timeout", "client_stall"} and ctx is not None
                else {}
            ),
            "request_age_ms": (now - pending.started) * 1000 if pending else None,
            "progress_wait_ms": (now - progress_started) * 1000 if progress_started is not None else None,
            "restarts": self.lane.restarts,
            "requests": [
                {
                    "request_id": r,
                    "profile_id": p,
                    "done": f.done(),
                    "cancelled": f.cancelled(),
                    "response_wait_ms": (pending.completed_at[r] - pending.started) * 1000
                    if r in pending.completed_at
                    else None,
                }
                for f, r, p, _ in pending.futures
            ]
            if pending
            else [],
            "targets": [
                {"group": group, "target": q.tolist(), "prepared_measured": entry["measured"]}
                for group, _, _, q, entry in pending.targets
            ]
            if pending
            else [],
            **detail,
        }
        self.robot.last_validation = context
        if trace is None and pending and pending.targets:
            trace = pending.targets[0][4].get("policy_trace")
        # Keep a bounded failure flight recorder even without the optional
        # telemetry collector. Cancellation must not erase the preceding cause.
        self.robot.validation_history.append(
            {"mono_ns": self._clock().monotonic_ns(), "trace": deepcopy(trace), **deepcopy(context)}
        )
        diag.emit("target_validation", trace=trace, **context)
        return context

    def pending_error(self, reason, message, **detail):
        from linker_lerobot.robots.arm.recovery_client import TargetValidationPending

        return TargetValidationPending(message, reason=reason, context=self.event(reason, **detail))

    # A client-side scheduling freeze can outlive a single 100 ms budget without
    # saying anything about the arm. Reset the measured hold and retry, but only
    # for a bounded window; past that the missing targets are treated as a fault.
    CLIENT_STALL_LIMIT_S = 1.0

    def client_stall_explains(self, wait_s):
        """True when the callback pool itself was stalled for much of ``wait_s``.

        A genuinely slow driver response leaves the heartbeat running; a frozen
        workbench process (GIL held by another thread, or the process descheduled)
        stops both the response callback and the control thread's timing alike.
        Cumulative gaps matter: a chain can lose its budget to several shorter
        freezes even though no single gap spans most of the wait.
        """
        ctx = getattr(self.robot, "_ctx", None)
        if ctx is None:
            return False
        stalled_ms = ctx.executor_stalled_ms(window_s=max(0.5, wait_s))
        return stalled_ms >= 40.0 and stalled_ms >= 0.5 * wait_s * 1000.0

    def note_client_stall(self, now=None):
        """Record a tolerated stall or retry loop; True once they stop being transient."""
        now = self._clock().monotonic() if now is None else now
        since = getattr(self, "_client_stall_since", None)
        if since is None:
            self._client_stall_since = now
            return False
        return now - since > self.CLIENT_STALL_LIMIT_S

    def clear_client_stall(self):
        self._client_stall_since = None

    # Slack inside one 30 Hz tick after ~6 ms of work: enough to absorb the usual
    # few-ms response jitter, small enough to leave the dispatch within the period.
    RESPONSE_WAIT_BUDGET_S = 0.015
    # Largest early arrival we absorb by waiting instead of dropping the tick.
    PLANNED_WAIT_S = 0.005

    def _await_pending(self, pending, budget_s=None):
        """Give in-flight approvals up to ``budget_s`` to land within this tick."""
        budget = self.RESPONSE_WAIT_BUDGET_S if budget_s is None else budget_s
        deadline = time.monotonic() + budget
        futures = [future for future, _, _, _ in pending.futures]
        while time.monotonic() < deadline and any(not future.done() for future in futures):
            time.sleep(0.001)

    RECOVERY_STALE_LIMIT_S = 2.0

    def _recovery_state_stale(self, client):
        """Tolerate a transiently stale recovery client for a bounded window.

        20261117T174532: the readiness guard paused both arms because recovery
        state polling stops during an initial-pose pause and the first tick after
        it resumed still saw the old sample. A client that reports a fault, an
        invalid profile or a live-but-busy driver is still treated as a fault.
        """
        if not client.safety_ready or getattr(client, "fault", False):
            return False
        if client.control_ready or getattr(client, "available", True):
            # A live client that reports "not controllable" (busy/held) is not
            # staleness; only an unrefreshed state sample is.
            return False
        now = self._clock().monotonic()
        if self._recovery_stale_since is None:
            self._recovery_stale_since = now
        return now - self._recovery_stale_since <= self.RECOVERY_STALE_LIMIT_S

    def prompt_completions(self):
        """All outstanding approvals finished, each within the per-request budget.

        The teleop chain guard measures time since the chain started, so ordinary
        tick jitter and intent-driven requeues can exhaust it while every SDK round
        trip was prompt. That is a revalidation loop, not a slow or silent driver.
        """
        pending = self.lane.pending
        if pending is None or not pending.futures:
            return False
        for future, request_id, _, _ in pending.futures:
            if not future.done():
                return False
            completed = pending.completed_at.get(request_id)
            if completed is None or completed - pending.started > 0.1:
                return False
        return True

    def _client_stall_pending(self, message, *, scope, timeout_kind, wait_ms, trace=None):
        from linker_lerobot.robots.arm.recovery_client import TargetValidationPending

        context = self.event(
            "client_stall", scope=scope, timeout_kind=timeout_kind, wait_ms=wait_ms, trace=trace
        )
        logger.warning(
            "Target validation tolerated a transient guard trip (%s/%s, wait %.0f ms, executor gap %.0f ms)",
            scope,
            timeout_kind,
            wait_ms,
            context.get("executor_gap_ms") or -1.0,
        )
        # Restart the chain: the dropped target must not make the next tick inherit
        # an already-exhausted budget and stall again without a fresh attempt.
        self.cancel(reset_wait=True)
        return TargetValidationPending(message, reason="client_stall", context=context)

    def check_timeout(self, *, timed_policy=False):
        from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError

        pending = self.lane.pending
        now = self._clock().monotonic()
        if timed_policy:
            if pending is None:
                return
            # Completion belongs to the callback's clock, not the next control poll.
            # A genuinely late response still fails, even if it is done by that poll.
            waits = []
            for future, request_id, _, _ in pending.futures:
                completed = pending.completed_at.get(request_id)
                if completed is not None:
                    waits.append(completed - pending.started)
                elif not future.done():
                    waits.append(now - pending.started)
                # Future.done can briefly precede its callback. Let result/identity
                # validation proceed rather than inventing a completion timestamp.
            wait = max(waits, default=0.0)
            if wait > 0.1:
                if self.client_stall_explains(wait) and not self.note_client_stall(now):
                    # The response budget was burned by our own frozen process, not
                    # by the driver: drop this target and revalidate on the next tick.
                    raise self._client_stall_pending(
                        "客户端调度停顿，本拍目标作废并重新校验",
                        scope="request",
                        timeout_kind="client_stall",
                        wait_ms=wait * 1000,
                    )
                self.event("timeout", pending, scope="request", timeout_kind="response", wait_ms=wait * 1000)
                self.cancel()
                raise SafetyUnavailableError("单次关节可行性校验响应超过 100ms，已停止新目标")
            return

        # Preserve the cumulative revalidation guard for untimed teleoperation.
        started = self.lane.wait_started
        if started is not None and now - started > 0.1:
            wait = now - started
            if not self.note_client_stall(now):
                if self.client_stall_explains(wait):
                    raise self._client_stall_pending(
                        "客户端调度停顿，目标作废并重新校验",
                        scope="validation_chain",
                        timeout_kind="client_stall",
                        wait_ms=wait * 1000,
                    )
                if self.prompt_completions():
                    # Every SDK round trip was prompt; the chain only consumed its
                    # budget through tick jitter and intent-driven requeues. Restart
                    # the chain instead of declaring the arm unsafe.
                    raise self._client_stall_pending(
                        "校验链因重排反复超时，目标作废并重新排队",
                        scope="validation_chain",
                        timeout_kind="revalidation_churn",
                        wait_ms=wait * 1000,
                    )
            self.event("timeout", scope="validation_chain", timeout_kind="no_progress")
            self.cancel()
            raise SafetyUnavailableError("关节可行性校验超过 100ms，已停止新目标")

    def queue(self, prepared):
        """Copy target values/metadata and submit approvals for the current lane.

        The control-thread caller must first retire any superseded lane request.
        Measured holds need no remote approval. Submission errors cancel the
        current lane and propagate; no hardware target is written here.
        """
        # Snapshot intent against the measurement used to prepare this target, not
        # against a later noisy sample. Neither dispatch metadata nor a caller may
        # mutate a target while its exact SDK approval is outstanding.
        timed_policy = any(
            (item[4].get("policy_trace") or {}).get("execution_version") == 2 for item in prepared
        )
        started = self._clock().monotonic()
        if self.lane.wait_started is None:
            self.lane.wait_started = started
            self.lane.restarts = 0
        else:
            self.lane.restarts += 1
        if timed_policy:
            # New exact target, new request budget. PolicyTargetQueue owns the
            # independent no-publication watchdog across replacements and lanes.
            self.lane.wait_started = started
        else:
            self.check_timeout()
        targets = [
            (prefix, backend, names, q.copy(), deepcopy(entry))
            for prefix, backend, names, q, entry in prepared
        ]
        for _, _, _, _, entry in targets:
            entry["validation_requested_monotonic_ns"] = self._clock().monotonic_ns()
        pending = PendingValidation(
            started,
            targets,
            frozenset(
                item[0] for item in targets if self._is_measured_hold(item) and "trajectory" not in item[4]
            ),
            [],
        )
        self.lane.pending = pending
        try:
            for prefix, backend, _, q, _ in targets:
                client = backend.validation_client
                if client and prefix not in pending.holds:
                    entry = next(item[4] for item in targets if item[1] is backend)
                    if "trajectory" in entry:
                        from linker_lerobot.trajectory import ArmTrajectory

                        plan = ArmTrajectory.from_payload(entry["trajectory"])
                        if plan.fingerprint() != entry["trajectory_digest"]:
                            raise ValueError("trajectory mutated before validation")
                        future, request_id, profile_id = client.validate_trajectory(
                            plan, **entry["trajectory_limits"]
                        )
                    else:
                        future, request_id, profile_id = client.validate_target(q)
                    pending.futures.append((future, request_id, profile_id, backend))
                    # Capture only this request's storage; retired callbacks cannot
                    # update the robot, another lane, or a replacement's timers.
                    future.add_done_callback(
                        lambda _future, key=request_id, completed=pending.completed_at: completed.setdefault(
                            key, self._clock().monotonic()
                        )
                    )
        except Exception:
            self.cancel()
            raise
        self.event("submitted", pending)

    def check_deadline(self, prepared):
        for *_, entry in prepared:
            trace = entry.get("policy_trace") or {}
            if trace.get("execution_version") == 2:
                now = self._clock().monotonic_ns()
                if now >= min(
                    trace.get("dispatch_deadline_ns", trace["valid_until_ns"]), trace["valid_until_ns"]
                ):
                    raise self.pending_error("target_expired", "策略目标错过发布时隙", trace=trace)
                planned_ns = trace.get("planned_ns", 0)
                if now < planned_ns:
                    # The loop occasionally starts a hair before the planned slot
                    # (tick jitter). Dropping the whole tick for 1-2 ms of early
                    # arrival shows up as a visible hold; wait for the slot instead.
                    wait_s = (planned_ns - now) / 1e9
                    if wait_s > self.PLANNED_WAIT_S:
                        queue = getattr(self.robot, "_policy_targets", None)
                        detail = {
                            "planned_lead_ms": round(wait_s * 1000, 1),
                            "trace_block": trace.get("block_id"),
                            "trace_index": trace.get("index"),
                        }
                        if queue is not None:
                            last_cancel = getattr(queue, "last_cancel_ns", None)
                            detail.update(
                                queue_selected=queue.selected,
                                queue_lanes=len(queue.lanes),
                                queue_pending_lanes=sum(1 for lane in queue.lanes.values() if lane.pending),
                                queue_last_cancel_ms=round((now - last_cancel) / 1e6, 1)
                                if last_cancel
                                else None,
                            )
                        raise self.pending_error("not_due", "等待计划发布时间", trace=trace, **detail)
                    time.sleep(wait_s)

    def validate(self, prepared):
        """Advance current-lane approvals and return targets for final preflight.

        Call on the control thread. Returned targets may be approved snapshots
        or measured holds after a known infeasibility; publication remains the
        robot's responsibility. ``TargetValidationPending`` requests a later
        control tick. ``SafetyUnavailableError`` indicates readiness, timeout
        or approval-identity failure; invalid feedback/input errors propagate.
        This method never writes hardware targets.
        """
        from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError, TargetValidationPending

        guarded = [
            (prefix, backend, q)
            for prefix, backend, _, q, _ in prepared
            if backend.validation_client is not None
        ]
        timed_policy = any(
            (item[4].get("policy_trace") or {}).get("execution_version") == 2 for item in prepared
        )
        if not guarded and not timed_policy:
            return prepared
        for _, backend, _ in guarded:
            client = backend.validation_client
            if not client.safety_ready or not client.control_ready:
                if self._recovery_state_stale(client):
                    # The driver reports no fault and the profile is valid; the
                    # client simply has not refreshed its state yet (paused polling
                    # or a frozen workbench). Retry briefly instead of pausing the arm.
                    raise self.pending_error(
                        "recovery_state_stale",
                        "驱动状态暂未刷新，重新校验",
                        detail=client.detail,
                    )
                self.cancel()
                raise SafetyUnavailableError(client.detail)
        if self._recovery_stale_since is not None:
            self._recovery_stale_since = None
        # A fresh measured-position hold is a stop request. It is still checked by the
        # driver's local guard, but must not wait behind an older outward validation.
        if not timed_policy and all(
            self._is_measured_hold(item) for item in prepared if item[1].validation_client
        ):
            self.cancel()
            self.clear_client_stall()
            return prepared
        self.check_timeout(timed_policy=timed_policy)
        pending = self.lane.pending
        if pending:
            # Neutral/reversed input must never dispatch a previously queued outward command.
            for old, new in zip(pending.targets, prepared, strict=True):
                old_hold = old[0] in pending.holds
                new_hold = self._is_measured_hold(new)
                if old[0] == new[0] and old_hold and new_hold:
                    # Continuing to hold does not reverse an earlier motion target.
                    continue
                old_trace = old[4].get("policy_trace") or {}
                new_trace = new[4].get("policy_trace") or {}
                if old_trace.get("execution_version") == 2 and old_trace.get("block_id") == new_trace.get(
                    "block_id"
                ):
                    continue
                current = np.asarray(new[4]["measured"])
                desired, queued = new[3] - current, old[3] - current
                if (
                    old[0] != new[0]
                    or old_hold != new_hold
                    or np.linalg.norm(desired) < 1e-10
                    and np.linalg.norm(queued) > 1e-6
                    or np.dot(desired, queued) < 0
                ):
                    self.event("intent_changed", pending)
                    # Superseding a request whose SDK round trips already finished is
                    # a fresh-target retry, not a stalled chain; still bounded, so a
                    # loop that never publishes eventually stops protecting nothing.
                    self.cancel(reset_wait=self.prompt_completions() and not self.note_client_stall())
                    pending = None
                    break
        if pending is None:
            self.queue(prepared)
            pending = self.lane.pending
        self.check_timeout(timed_policy=timed_policy)
        try:
            self.check_deadline(pending.targets)
        except TargetValidationPending as exc:
            if exc.reason == "target_expired":
                self.cancel(reset_wait=self.prompt_completions() and not self.note_client_stall())
                self.queue(prepared)
            raise
        if any(not future.done() for future, _, _, _ in pending.futures):
            # Each publication carries the approval requested on the previous tick,
            # so a response callback that lands a few ms late costs the whole tick
            # and the arm visibly holds. Spend part of this tick's remaining budget
            # waiting for it instead; sleeping also yields the GIL to the callback
            # thread that recording and inference threads are competing with.
            self._await_pending(pending)
            self.check_timeout(timed_policy=timed_policy)
            if any(not future.done() for future, _, _, _ in pending.futures):
                raise self.pending_error("response_pending", "等待关节可行性校验")
        response_latency_ms = {}
        try:
            for future, request_id, profile_id, backend in pending.futures:
                try:
                    response = future.result()
                except Exception as error:
                    raise SafetyUnavailableError(f"关节校验通信失败：{error}") from error
                completed = pending.completed_at.get(request_id)
                if completed is not None:
                    # True callback latency from submission; validation_wait_ms also
                    # includes the wait until the next control poll.
                    response_latency_ms[id(backend)] = (completed - pending.started) * 1000
                trajectory_entry = next(
                    (e for _, b, _, _, e in pending.targets if b is backend and "trajectory" in e), None
                )
                if trajectory_entry is not None:
                    from linker_lerobot.trajectory import ArmTrajectory

                    plan = ArmTrajectory.from_payload(trajectory_entry["trajectory"])
                    if (
                        response.request_id != request_id
                        or response.profile_id != profile_id
                        or backend.validation_client.profile.profile_id != profile_id
                        or getattr(response, "trajectory_id", None) != plan.plan_id
                        or plan.fingerprint() != trajectory_entry["trajectory_digest"]
                    ):
                        raise SafetyUnavailableError("轨迹批准身份或内容不匹配")
                    checked_ns = getattr(response, "checked_monotonic_ns", 0)
                    completed_ns = round(
                        pending.completed_at.get(request_id, self._clock().monotonic()) * 1e9
                    )
                    if not round(pending.started * 1e9) - 2_000_000 <= checked_ns <= completed_ns + 2_000_000:
                        raise SafetyUnavailableError("轨迹校验服务与客户端时钟不一致")
                    if not response.valid and getattr(response, "code", 2) in (1, 3):
                        raise self.pending_error(
                            "trajectory_rejected" if response.code == 1 else "target_expired",
                            response.message,
                            trace=trajectory_entry["policy_trace"],
                        )
                    trajectory_entry["trajectory_approved"] = bool(response.valid and response.code == 0)
                    trajectory_entry["trajectory_validation_ms"] = getattr(response, "validation_ms", None)
                if (
                    not response.valid
                    and getattr(response, "code", 2) == 1
                    and response.request_id == request_id
                    and response.profile_id == profile_id
                    and backend.validation_client.profile.profile_id == profile_id
                ):
                    # A known-infeasible target is a soft hold, not a hardware fault or a new recovery episode.
                    self.cancel()
                    for prefix, candidate_backend, names, q, entry in prepared:
                        if candidate_backend.validation_client:
                            measured = np.asarray(entry["measured"], float)
                            q[:] = measured
                            entry["sent"] = measured.tolist()
                            entry["clamp_reasons"] = {
                                f"{prefix}.{name}.pos": ["sdk_feasibility"] for name in names
                            }
                            entry["clamped"] = [
                                f"{prefix}.{name}.pos"
                                for i, name in enumerate(names)
                                if not np.isclose(entry["requested"][i], measured[i])
                            ]
                            entry["validation_detail"] = response.message
                    return prepared
                if (
                    not response.valid
                    or getattr(response, "code", 0) != 0
                    or response.request_id != request_id
                    or response.profile_id != profile_id
                    or backend.validation_client.profile.profile_id != profile_id
                ):
                    raise SafetyUnavailableError(response.message or "目标校验结果不匹配")
            for prefix, backend, names, q, entry in pending.targets:
                state = backend.read_state()
                self.robot._validate_position(state, names, "validated target")
                if prefix in pending.holds:
                    # A measured hold is already permitted without an asynchronous
                    # motion approval. Recheck it locally and never replay old feedback.
                    lo, hi = backend.limits()
                    if np.any(state.q < lo) or np.any(state.q > hi):
                        raise InvalidJointStateError(f"holding feedback outside limits for {prefix}")
                    q[:] = state.q
                    entry["sent"] = q.tolist()
                step = backend.config.max_relative_target
                if step is not None and np.any(np.abs(q - state.q) > step + 1e-8):
                    raise self.pending_error(
                        "measurement_changed",
                        "校验期间实测位置发生变化，重新计算目标",
                        group=prefix,
                        current_measured=state.q.tolist(),
                    )
                if hasattr(backend, "guard") and backend.guarded:
                    guard = backend.guard()
                    guard.check(state.q)
                    for _, a, lo, hi in guard.rows:
                        v, measured = float(a @ q), float(a @ state.q)
                        if (
                            v > hi - guard.margin
                            and v > measured + 1e-8
                            or v < lo + guard.margin
                            and v < measured - 1e-8
                        ):
                            raise self.pending_error(
                                "guard_changed",
                                "保护边界已变化，重新计算目标",
                                group=prefix,
                                current_measured=state.q.tolist(),
                            )
                if "trajectory" in entry:
                    from linker_lerobot.trajectory import ArmTrajectory

                    plan = ArmTrajectory.from_payload(entry["trajectory"])
                    lead = entry["trajectory_limits"]["max_lead"]
                    # Entire future curve, not just its main endpoint, must still
                    # fit the latest measured-position envelope before publication.
                    from linker_lerobot.trajectory import critical_times

                    for a, b in zip(plan.knots, plan.knots[1:], strict=False):
                        for ns in critical_times(a, b) | {max(a.ns, plan.publish_ns)}:
                            if plan.publish_ns <= ns <= b.ns:
                                position = plan.sample(ns)[0]
                                if np.any(abs(position - state.q) > lead + 1e-8):
                                    raise self.pending_error(
                                        "measurement_changed",
                                        "实测状态改变了批准轨迹的领先范围",
                                        trace=entry["policy_trace"],
                                    )
                entry["validation_completed_monotonic_ns"] = self._clock().monotonic_ns()
                entry["validation_wait_ms"] = (
                    entry["validation_completed_monotonic_ns"] - entry["validation_requested_monotonic_ns"]
                ) / 1e6
                if id(backend) in response_latency_ms:
                    entry["validation_response_ms"] = response_latency_ms[id(backend)]
                entry["measured"] = state.q.tolist()
                entry["validation_profile"] = getattr(backend, "controller_profile_id", None)
            result = pending.targets
        except TargetValidationPending:
            # Reasons raised after the SDK answered (measured pose moved, guard or
            # boundary changed, deadline) retry against a fresh target; the chain
            # budget tracks unanswered requests, not every revalidation attempt.
            # The tolerated retry loop is still bounded by the same escalation
            # window, so a loop that never publishes finally stops.
            self.cancel(reset_wait=self.prompt_completions() and not self.note_client_stall())
            raise
        except Exception:
            self.event("failed", pending)
            self.cancel()
            raise
        self.event("approved", pending)
        self.clear_client_stall()
        self.cancel(reset_wait=False)
        # Pipeline the latest candidate after this dispatch, maintaining the input cadence.
        if any(
            not self._is_measured_hold(new) and not np.allclose(old[3], new[3], atol=1e-10, rtol=0)
            for old, new in zip(result, prepared, strict=True)
        ):
            self.lane.next_candidates = prepared
        return result
