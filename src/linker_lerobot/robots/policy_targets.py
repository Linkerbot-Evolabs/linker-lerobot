"""Two bounded SDK validation lanes for active and candidate policy blocks.

All methods run on the Session control thread. No IO exists here except calls to
Robot's existing exact-target validation interface; only Robot publishes.
"""

import logging
import time
from copy import deepcopy

import numpy as np

from linker_lerobot import diagnostics as diag
from linker_lerobot.recording.execution import ExecutionConfig, PolicySmoother
from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError, TargetValidationPending
from linker_lerobot.robots.target_validation import ValidationLane
from linker_lerobot.trajectory import ArmTrajectory, TimedArmPlanner

logger = logging.getLogger(__name__)


class PolicyTargetQueue:
    def __init__(self, robot):
        self.robot = robot
        self.lanes = {}
        self.selected = None
        self.wait_started = None
        self.last_cancel_ns = None
        self.last_published = {}
        self.smoother = PolicySmoother()
        self.latest = {}
        self.curves = {}
        self._incoming = {}

    def cancel(self):
        self.last_cancel_ns = time.monotonic_ns()
        for lane in self.lanes.values():
            lane.cancel(self.robot)
        self.lanes.clear()
        self.selected = self.wait_started = None
        self.last_published.clear()
        self.latest.clear()
        self.smoother.reset()
        self.curves.clear()
        self._incoming.clear()

    def prepare(self, action, trace):
        if not all(np.isfinite(float(value)) for value in action.values()):
            raise ValueError("nonfinite policy target before smoothing")
        config = ExecutionConfig(**trace.get("execution", {}))
        config.validate()
        requested = dict(action)
        self._incoming[trace.get("block_id")] = (requested, trace)
        preview, plans = None, {}
        # The hot publication path uses the already prepared, frozen approval.
        # Future targets are prepared after publication against the committed base.
        if config.mode == "timed_cubic":
            lane = self.lanes.get(trace["block_id"])
            pending = lane.pending if lane else None
            if pending:
                meta = pending.targets[0][4].get("smoothing", {})
                old_trace = pending.targets[0][4]["policy_trace"]
                if (
                    meta.get("base_revision") == self.smoother.revision
                    and time.monotonic_ns() < old_trace["dispatch_deadline_ns"]
                ):
                    return [(g, b, list(n), q.copy(), deepcopy(e)) for g, b, n, q, e in pending.targets]
        action = dict(action)
        if config.mode != "legacy":
            action.update(trace["time_sample"]["action"])
        reference, tracking_bounds, measured = {}, {}, {}
        if config.smoothing_enabled:
            for side in self.robot.sides:
                for group, backend in (
                    (f"{side}_arm", self.robot.arms[side]),
                    (f"{side}_hand", self.robot.hands[side]),
                ):
                    if not backend.joint_names:
                        continue
                    state = backend.read_state()
                    self.robot._validate_position(state, backend.joint_names, group)
                    measured[group] = np.array(state.q, copy=True)
                    for name, q in zip(backend.joint_names, state.q, strict=True):
                        key = f"{group}.{name}.pos"
                        reference[key] = (self.robot._last_action or {}).get(key, float(q))
                        step = backend.config.max_relative_target
                        if step is not None:
                            lead = float(step) * (1.0 - config.validation_headroom_fraction)
                            tracking_bounds[key] = (float(q) - lead, float(q) + lead)
            smooth_input = (
                {k: v for k, v in action.items() if "_arm." not in k}
                if config.mode == "timed_cubic"
                else action
            )
            shaped, preview = self.smoother.preview(
                smooth_input,
                reference,
                trace["planned_ns"],
                trace["period_ns"],
                config,
                tracking_bounds=tracking_bounds,
            )
            action.update(shaped)
            if config.mode == "timed_cubic":
                for side in self.robot.sides:
                    group, backend = f"{side}_arm", self.robot.arms[side]
                    keys = [f"{group}.{n}.pos" for n in backend.joint_names]
                    if backend.config.max_relative_target is None:
                        raise ValueError("timed-cubic requires a finite measured-position lead bound")
                    state = self.robot._trajectory_executor(backend).trajectory_state()
                    planner = self.curves.setdefault(group, TimedArmPlanner())
                    lo, hi = backend.limits()
                    lower = np.maximum(lo, [tracking_bounds[k][0] for k in keys])
                    upper = np.minimum(hi, [tracking_bounds[k][1] for k in keys])
                    try:
                        plan = planner.preview(
                            [action[k] for k in keys],
                            [trace["time_sample"]["velocity"][k] for k in keys],
                            measured[group],
                            state,
                            trace,
                            lower,
                            upper,
                            config.arm_velocity_rad_s,
                            config.arm_acceleration_rad_s2,
                            state["ros_offset_ns"],
                            backend.joint_names,
                        )
                    except ValueError as exc:
                        raise TargetValidationPending(str(exc), reason="trajectory_infeasible") from exc
                    plans[group] = plan
                    goal, _, _ = plan.sample(plan.main_ns)
                    for key, value in zip(keys, goal, strict=True):
                        action[key] = float(value)
                        preview["bounds"][key] = [float(value), float(value)]
                preview["trajectory_ids"] = {group: plan.plan_id for group, plan in plans.items()}
            preview["changed"] = any(abs(action[k] - requested[k]) > 1e-6 for k in action)
        prepared = []
        for side in self.robot.sides:
            prepared.extend(
                self.robot._prepare_side(side, action, headroom_fraction=config.validation_headroom_fraction)
            )
        clean_trace = {k: v for k, v in trace.items() if k != "fallback"}
        if plans:
            clean_trace["dispatch_deadline_ns"] = min(
                clean_trace["dispatch_deadline_ns"], *(p.publish_deadline_ns for p in plans.values())
            )
        for group, backend, names, q, entry in prepared:
            entry["policy_trace"] = dict(clean_trace)
            entry["input_action"] = requested
            entry["model_requested"] = [requested[f"{group}.{name}.pos"] for name in names]
            entry["execution_shaped"] = bool(preview and preview["changed"])
            if preview is not None:
                entry["smoothing"] = preview
                entry["smoothing_target"] = dict(action)
            if group in plans:
                plan = plans[group]
                if not np.allclose(q, plan.sample(plan.main_ns)[0], rtol=0, atol=1e-9):
                    raise TargetValidationPending("保护改变了三次轨迹主目标", reason="shape_safety_conflict")
                entry["trajectory"] = plan.payload()
                entry["trajectory_digest"] = plan.fingerprint()
                entry["trajectory_limits"] = {
                    "max_velocity": config.arm_velocity_rad_s,
                    "max_acceleration": config.arm_acceleration_rad_s2,
                    "max_lead": float(backend.config.max_relative_target)
                    * (1 - config.validation_headroom_fraction),
                }
                entry["sent_reference_ns"] = plan.main_ns
        return prepared

    def _inactive_reason(self, trace, now_ns):
        if trace["index"] <= self.last_published.get(trace["block_id"], -1):
            return "already_dispatched"
        if now_ns >= min(trace["valid_until_ns"], trace.get("dispatch_deadline_ns", trace["valid_until_ns"])):
            return "target_expired"
        return None

    def _bridge_due_replaced_lane(self, allowed, now_ns):
        """Publish the action already scheduled for this slot when its chunk is replaced.

        RTC handover swaps the lane at the moment a new chunk installs; the old
        lane's approval is due *now* and was cancelled with it, leaving a visible
        one-tick hold every chunk. The old action is still the correct action for
        this slot, so approve it normally and let the new block start next tick.
        """
        block = self.selected
        if block is None or block in allowed:
            return None
        lane = self.lanes.get(block)
        if lane is None or not lane.pending or not lane.pending.targets:
            return None
        trace = lane.pending.targets[0][4].get("policy_trace") or {}
        if trace.get("execution_version") != 2 or trace.get("block_id") != block:
            return None
        planned = trace.get("planned_ns")
        deadline = min(
            trace.get("dispatch_deadline_ns", trace.get("valid_until_ns", 0)),
            trace.get("valid_until_ns", 0),
        )
        if not isinstance(planned, int) or not planned <= now_ns < deadline:
            return None
        if trace.get("index", -1) <= self.last_published.get(block, -1):
            return None
        prepared = [
            (prefix, backend, list(names), q.copy(), deepcopy(entry))
            for prefix, backend, names, q, entry in lane.pending.targets
        ]
        try:
            with self.robot.target_validator.use_lane(lane):
                approved = self.robot.target_validator.validate(prepared)
        except TargetValidationPending:
            return None
        for key, other in list(self.lanes.items()):
            if other is not lane:
                other.cancel(self.robot, reason="block_replaced")
                self.lanes.pop(key, None)
        return approved

    def select(self, prepared, trace, preparation_error=None):
        fallback = trace.get("fallback")
        allowed = {trace["block_id"]}
        if fallback is not None:
            allowed.add(fallback["block_id"])
        self._incoming = {k: v for k, v in self._incoming.items() if k in allowed}
        now_ns = time.monotonic_ns()
        bridged = self._bridge_due_replaced_lane(allowed, now_ns)
        if bridged is not None:
            return bridged
        for key in list(self.lanes):
            if key not in allowed:
                self.lanes.pop(key).cancel(self.robot, reason="block_replaced")
        identities = [trace] + ([fallback] if fallback is not None else [])
        if all(self._inactive_reason(item, now_ns) for item in identities):
            # Duplicate/obsolete proposals own no live SDK work. Keep sent
            # history, but cancel unusable queued targets and disarm waiting.
            for lane in self.lanes.values():
                lane.cancel(self.robot, reason="no_live_target")
            self.wait_started = None
            reason = self._inactive_reason(trace, now_ns)
            raise TargetValidationPending(
                "策略目标已经发布" if reason == "already_dispatched" else "策略目标已过期",
                reason=reason,
            )
        if self.wait_started is None:
            self.wait_started = time.monotonic()
        candidates = [(prepared, trace)] if prepared is not None else []
        first_pending = preparation_error
        if fallback is not None:
            try:
                candidates.append((self.prepare(fallback["action"], fallback), fallback))
            except TargetValidationPending as exc:
                first_pending = first_pending or exc
        self.latest = {
            identity["block_id"]: self._incoming[identity["block_id"]]
            for targets, identity in candidates
            if targets
        }
        for targets, identity in candidates:
            inactive = self._inactive_reason(identity, time.monotonic_ns())
            if inactive:
                lane = self.lanes.pop(identity["block_id"], None)
                if lane:
                    lane.cancel(self.robot, reason=inactive)
                first_pending = first_pending or TargetValidationPending(
                    "策略目标不可重复或过期发布", reason=inactive
                )
                continue
            lane = self.lanes.setdefault(identity["block_id"], ValidationLane())
            try:
                with self.robot.target_validator.use_lane(lane):
                    pending = lane.pending
                    if pending:
                        old_preview = pending.targets[0][4].get("smoothing")
                        rate_base_changed = any(
                            entry.get("_rate_prepared") is not None
                            and entry["_rate_prepared"][3]["base_revision"]
                            != getattr(getattr(backend, "_rate_envelope", None), "revision", None)
                            for _, backend, _, _, entry in pending.targets
                        )
                        if rate_base_changed or (
                            old_preview and old_preview["base_revision"] != self.smoother.revision
                        ):
                            self.robot.target_validator.event("execution_base_changed", pending)
                            self.robot.target_validator.cancel(reset_wait=False)
                    approved = self.robot.target_validator.validate(targets)
                    preview = approved[0][4].get("smoothing")
                    actual = {
                        f"{group}.{name}.pos": float(q[i])
                        for group, _, names, q, _ in approved
                        for i, name in enumerate(names)
                    }
                    if preview and not self.smoother.compatible(actual, preview):
                        raise self.robot.target_validator.pending_error(
                            "shape_safety_conflict",
                            "安全保护改变平滑目标，需重新校验",
                            trace=approved[0][4]["policy_trace"],
                            base_revision=preview["base_revision"],
                            current_revision=self.smoother.revision,
                            incompatible_joints={
                                key: {
                                    "approved_target": value,
                                    "smoothing_bounds": preview["bounds"][key],
                                    "tracking_bounds": preview.get("tracking_bounds", {}).get(key),
                                }
                                for key, value in actual.items()
                                if not preview["bounds"][key][0] - 1e-9
                                <= value
                                <= preview["bounds"][key][1] + 1e-9
                            },
                        )
            except TargetValidationPending as exc:
                first_pending = first_pending or exc
                continue
            for group, _, _, _, entry in approved:
                if "trajectory" in entry:
                    plan = ArmTrajectory.from_payload(entry["trajectory"])
                    if plan.base_revision != self.curves[group].revision:
                        raise TargetValidationPending("轨迹基准已变化", reason="execution_base_changed")
            self.selected = identity["block_id"]
            return approved
        # A completed, current, fully validated candidate (or active fallback)
        # gets its publication opportunity before declaring lack of progress.
        self._check_progress_timeout(trace)
        if first_pending:
            raise first_pending
        raise TargetValidationPending("策略目标已过期", reason="target_expired")

    def _check_progress_timeout(self, trace):
        if self.wait_started is None:
            # Nothing has been waiting since the last publication (a bridged
            # handover returns before select arms the watch).
            return
        elapsed = time.monotonic() - self.wait_started
        execution = trace.get("execution") or {}
        timeout_s = execution.get("dispatch_gap_timeout_s", 0.1)
        if elapsed <= timeout_s:
            return
        validator = self.robot.target_validator
        if validator.client_stall_explains(elapsed) and not validator.note_client_stall():
            # No publication because this workbench process was frozen, not because
            # the arm lost its targets. Re-arm the watchdog and let the next tick
            # validate a fresh target instead of raising a protection pause.
            logger.warning(
                "Policy dispatch watchdog tolerated a client stall (no publish for %.0f ms)",
                elapsed * 1000,
            )
            self.wait_started = time.monotonic()
            raise TargetValidationPending("客户端调度停顿，重新等待策略目标", reason="client_stall")
        pending = next(
            (lane.pending for lane in self.lanes.values() if lane.pending is not None),
            None,
        )
        if pending and pending.targets:
            trace = pending.targets[0][4].get("policy_trace") or trace
        fault = self.robot.target_validator.event(
            "timeout",
            pending,
            trace=trace,
            wait_ms=elapsed * 1000,
            progress_wait_ms=elapsed * 1000,
            scope="policy_dispatch",
            timeout_kind="no_progress",
            block_id=trace["block_id"],
        )
        self.cancel()
        # Lane cancellation is cleanup, not the cause of the protection pause.
        self.robot.last_validation = fault
        raise SafetyUnavailableError(f"策略执行连续 {timeout_s * 1000:g}ms 无有效目标发布，已停止新目标")

    def published(self):
        self.wait_started = None
        self.robot.target_validator.clear_client_stall()
        entries = list(self.robot.last_dispatch.values())
        traces = [entry.get("policy_trace") for entry in entries]
        if traces and traces[0]:
            self.last_published[traces[0]["block_id"]] = traces[0]["index"]
            self.last_published = {k: v for k, v in self.last_published.items() if k in self.lanes}
        preview = entries[0].get("smoothing") if entries else None
        if preview:
            self.smoother.commit(
                self.robot._last_action,
                preview,
                max(entry["send_completed_monotonic_ns"] for entry in entries),
            )
            for group, entry in self.robot.last_dispatch.items():
                if "trajectory" in entry:
                    plan = ArmTrajectory.from_payload(entry["trajectory"])
                    self.curves[group].commit(plan)
                    diag.emit(
                        "trajectory_published",
                        session_id=traces[0]["session_id"],
                        trace=traces[0],
                        group=group,
                        trajectory=plan.payload(),
                        physical_completion=False,
                    )
            # Only a completed publication and successful commit can certify shaping.
            for entry in entries:
                entry["execution_commit"] = {
                    "kind": "policy_smoother",
                    "base_revision": preview["base_revision"],
                    "revision": self.smoother.revision,
                    **({"trajectory_ids": preview["trajectory_ids"]} if "trajectory_ids" in preview else {}),
                }
            diag.emit(
                "execution_shaping",
                trace=traces[0],
                changed=preview["changed"],
                gap_reset=preview["gap_reset"],
                revision=self.smoother.revision,
                jerk_state=preview.get("jerk_state"),
                timing_ms={"jerk_compute_ms": preview["jerk_state"]["compute_ms"]}
                if "jerk_state" in preview
                else {},
            )
        # Prepare the next exact targets only AFTER the sent-history commit.
        # Both lanes must use the new base, otherwise a candidate could starve
        # forever while the active lane keeps advancing the smoother.
        for key, lane in self.lanes.items():
            try:
                with self.robot.target_validator.use_lane(lane):
                    if key == self.selected:
                        lane.wait_started = None
                        lane.restarts = 0
                    incoming = self.latest.get(key)
                    if incoming:
                        action, trace = incoming
                        now_ns = time.monotonic_ns()
                        if (
                            trace["index"] > self.last_published.get(key, -1)
                            and now_ns < trace.get("planned_ns", now_ns + 1) < trace["valid_until_ns"]
                        ):
                            # Refresh geometry after publication. An unchanged
                            # exact target retains its in-flight approval.
                            targets = self.prepare(action, trace)
                            pending = lane.pending
                            if not preview and pending and len(pending.targets) == len(targets):
                                previous_trace = pending.targets[0][4]["policy_trace"]
                                same_slot = all(
                                    previous_trace.get(k) == trace.get(k)
                                    for k in ("block_id", "index", "planned_ns")
                                )
                                if (
                                    same_slot
                                    and previous_trace["valid_until_ns"] <= trace["valid_until_ns"]
                                    and all(
                                        old[0] == new[0] and np.array_equal(old[3], new[3])
                                        for old, new in zip(pending.targets, targets, strict=True)
                                    )
                                ):
                                    continue
                            self.robot.target_validator.cancel(reset_wait=key == self.selected)
                            self.robot.target_validator.queue(targets)
                            continue
                    self.robot.target_validator.cancel(reset_wait=key == self.selected)
            except Exception as exc:
                # Publication already happened. Preserve its receipt; the next
                # tick performs fresh safety checks before any further write.
                with self.robot.target_validator.use_lane(lane):
                    self.robot.target_validator.event("prefetch_failed", error=str(exc))
                    self.robot.target_validator.cancel(reset_wait=False)
