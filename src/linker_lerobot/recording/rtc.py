"""RTC control history, driven by successful dispatch receipts rather than submissions."""

import math
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass

import numpy as np

from lerobot.policies.rtc.protocol import RTC_PROTOCOL_VERSION, RTCRequest, RTCResult
from linker_lerobot.recording.arbitration import execution_group
from linker_lerobot.rtc_budget import estimate_delay_steps, prefix_budget


@dataclass
class Prediction:
    actions: np.ndarray
    rtc_info: RTCResult


class RTCController:
    def __init__(self, cfg, fps, warmup_ms=0):
        self.cfg = cfg
        self.period_ns = int(1e9 / fps)
        self.seed_ms = max(0.0, warmup_ms)
        self.install_latencies = OrderedDict()
        self.unguided_latencies = OrderedDict()
        self.last_dispatch_ns = None
        self.epoch = 0
        self.blocks = OrderedDict()
        self.latencies = OrderedDict()
        self.first_dispatch_latencies = OrderedDict()
        self.dispatched = set()
        self.installed = set()
        self.receipt_indices = {}
        self.awaiting = None
        self.anchor = None
        self.last_ack = None
        self.last_execution_revision = None
        self.reason = "bootstrap"
        self.counts = Counter()
        self.reasons = Counter()
        self.invalidations = Counter()
        self.model_guided_streak = 0
        self.last_budget = prefix_budget(cfg.rtc_horizon, cfg.chunk_steps, self.estimate_delay())

    def invalidate(self, reason, *, reset=False):
        # Repeated holds must not starve an unconditional in-flight prediction.
        if self.anchor is not None or self.reason != reason or reset:
            self.epoch += 1
            self.counts["history_resets"] += 1
            self.invalidations[reason] += 1
        self.model_guided_streak = 0
        self.anchor = None
        self.last_ack = None
        self.last_execution_revision = None
        self.last_dispatch_ns = None
        self.reason = reason
        if reset:
            self.blocks.clear()
            self.dispatched.clear()
            self.installed.clear()
            self.receipt_indices.clear()
            self.awaiting = None
            self.latencies.clear()
            self.unguided_latencies.clear()
            self.install_latencies.clear()
            self.first_dispatch_latencies.clear()

    def ready(self, now_ns):
        if self.awaiting is not None:
            block = self.blocks.get(self.awaiting)
            if block is None or now_ns > block[0]["valid_until_ns"]:
                self.awaiting = None
                self.invalidate("result_expired")
        return self.awaiting is None

    def estimate_delay(self):
        guided = list(self.latencies.values())
        compute_ms = max(
            self.seed_ms,
            (max(guided) if len(guided) < 10 else float(np.percentile(guided, 95))) if guided else 0,
            max(self.unguided_latencies.values(), default=0),
        )
        installation_ms = max(
            2 * self.period_ns / 1e6,
            float(np.percentile(list(self.install_latencies.values()), 95)) if self.install_latencies else 0,
        )
        return estimate_delay_steps(
            self.period_ns, compute_ms, installation_ms, self.cfg.rtc_delay_margin_steps
        )

    @staticmethod
    def _record(window, key, value):
        if math.isfinite(value) and value >= 0:
            window[key] = max(window.get(key, 0), value)
            window.move_to_end(key)
            while len(window) > 100:
                window.popitem(last=False)

    def record_latency(self, block_id, latency_ms, *, guided=True):
        self._record(self.latencies if guided else self.unguided_latencies, block_id, latency_ms)

    def pending(self, reason, now_ns):
        if reason in {"response_pending", "not_due", "validation_pending", "already_dispatched"}:
            # A missed complete slot breaks the old execution assumption. A
            # candidate waiting while the old lane publishes never enters here.
            if self.last_dispatch_ns is not None and now_ns - self.last_dispatch_ns >= 2 * self.period_ns:
                self.invalidate("dispatch_gap")
        else:
            self.invalidate(reason)

    def accept_result(self, snapshot, info, finished_ns):
        if info.mode != self.cfg.rtc_mode:
            raise ValueError("RTC result sampling mode differs from the requested mode")
        self.counts["completed"] += 1
        if info.applied:
            self.counts[f"{info.mode}_conditioned"] += 1
        self.counts["guided" if info.applied else "unguided"] += 1
        if not info.applied:
            self.reasons[info.reason] += 1
        self.record_latency(
            info.request.block_id, (finished_ns - snapshot["monotonic_ns"]) / 1e6, guided=info.applied
        )
        if info.applied and info.request.continuity_epoch != self.epoch:
            self.counts["discarded_stale_guidance"] += 1
            return False
        key = info.request.block_id
        self.blocks[key] = (
            {
                **{name: snapshot[name] for name in ("monotonic_ns", "valid_until_ns")},
                "finished_ns": finished_ns,
            },
            info,
        )
        self.blocks.move_to_end(key)
        while len(self.blocks) > 3:
            old, _ = self.blocks.popitem(last=False)
            self.dispatched.discard(old)
            self.installed.discard(old)
            self.receipt_indices.pop(old, None)
        self.awaiting = key
        return True

    def trace(self, original, index, action):
        info = original["_rtc_info"]
        return {
            "session_id": original["session_id"],
            "generation": info.request.generation,
            "observation_id": original["observation_id"],
            "observed_ns": original["monotonic_ns"],
            "valid_until_ns": original["valid_until_ns"],
            "block_id": info.request.block_id,
            "index": int(index),
            "action": dict(action),
        }

    def feedback(self, snapshot, sent, dispatch, groups, generation, now_ns):
        """Match each dispatched group to its original proposal through SDK buffering."""
        policy_groups = {execution_group(name) for name in sent}
        entries = [dispatch.get(group, {}) for group in policy_groups]
        traces = [entry.get("policy_trace") for entry in entries]
        trace = traces[0] if traces else None
        identity_ok = bool(
            trace
            and all(value == trace for value in traces)
            and trace.get("session_id") == snapshot["session_id"]
            and trace.get("generation") == generation
            and trace.get("block_id") in self.blocks
        )
        complete = bool(identity_ok and sent.keys() == trace["action"].keys())
        if complete and all(entry.get("dispatched") and not entry.get("error") for entry in entries):
            if trace["block_id"] not in self.dispatched:
                _, info = self.blocks[trace["block_id"]]
                self.counts["guided_published" if info.applied else "unguided_published"] += 1
                # Include unsuccessful continuity/shape receipts in the denominator.
                if self.counts["model_guided_installed"]:
                    self.counts["steady_installed"] += 1
            self.dispatched.add(trace["block_id"])
        eligible = bool(
            complete
            and all(
                entry.get("dispatched") and not entry.get("clamped") and not entry.get("error")
                for entry in entries
            )
            and all(groups.get(g, {}).get("action_source") == "policy" for g in policy_groups)
        )
        exact = eligible and self.cfg.execution.mode == "legacy" and self._same_action(sent, trace["action"])
        shaped_ok = (
            eligible
            and self.cfg.rtc_prefix_mode == "model_plan"
            and self._committed_shaping(trace, sent, entries)
        )
        if not (exact or shaped_ok):
            shaped = any(entry.get("execution_shaped") for entry in entries)
            self.invalidate(
                "execution_shaped" if shaped else "dispatch_changed" if trace else "no_policy_dispatch"
            )
            if self.awaiting in self.dispatched:
                self.awaiting = None
            return
        block, info = self.blocks[trace["block_id"]]
        if (
            trace.get("observed_ns") != block["monotonic_ns"]
            or trace.get("valid_until_ns") != block["valid_until_ns"]
        ):
            self.invalidate("dispatch_changed")
            return
        if (
            "planned_ns" in trace
            and "dispatch_deadline_ns" in trace
            and any(
                not trace["planned_ns"]
                <= entry.get("send_completed_monotonic_ns", now_ns)
                < trace["dispatch_deadline_ns"]
                for entry in entries
            )
        ):
            self.invalidate("target_expired")
            return
        if info.applied and info.request.continuity_epoch != self.epoch:
            self.invalidate("history_changed")
            if self.awaiting == trace["block_id"]:
                self.awaiting = None
            return
        if now_ns > block["valid_until_ns"]:
            self.invalidate("prefix_expired")
            return
        index = trace["index"]
        if type(index) is not int or not 0 <= index < self.cfg.chunk_steps:
            self.invalidate("invalid_dispatch_index")
            return
        if self.last_ack and self.last_ack[0] == trace["block_id"] and index != self.last_ack[1] + 1:
            self.invalidate("dispatch_discontinuity")
            # This receipt can establish the next fresh anchor, but invalidates
            # predictions already conditioned on the previous cadence.
        self.last_ack = (trace["block_id"], index)
        self.last_dispatch_ns = now_ns
        self.last_execution_revision = entries[0]["execution_commit"]["revision"] if shaped_ok else None
        if index > self.receipt_indices.get(trace["block_id"], -1):
            self.receipt_indices[trace["block_id"]] = index
            if shaped_ok and not exact:
                self.counts["normal_shaping_receipts"] += 1
        installing = self.awaiting == trace["block_id"]
        if installing:
            self.awaiting = None
        if installing and trace["block_id"] not in self.installed:
            self.installed.add(trace["block_id"])
            first_guided_install = info.applied and not self.counts["model_guided_installed"]
            latency_ms = (now_ns - block["monotonic_ns"]) / 1e6
            self._record(self.install_latencies, trace["block_id"], (now_ns - block["finished_ns"]) / 1e6)
            self.first_dispatch_latencies[trace["block_id"]] = latency_ms
            while len(self.first_dispatch_latencies) > 100:
                self.first_dispatch_latencies.popitem(last=False)
            if exact:
                self.counts["guided_installed" if info.applied else "unguided_installed"] += 1
            self.counts["model_guided_installed" if info.applied else "model_unguided_installed"] += 1
            self.model_guided_streak = self.model_guided_streak + 1 if info.applied else 0
            self.counts["max_consecutive_model_guided_installed"] = max(
                self.counts["max_consecutive_model_guided_installed"], self.model_guided_streak
            )
            if self.counts["model_guided_installed"]:
                self.counts["steady_installed"] += int(first_guided_install)
                self.counts["steady_guided_installed"] += int(info.applied)
        self.anchor = (trace["block_id"], index, block["valid_until_ns"])
        self.reason = "guided"

    @staticmethod
    def _same_action(left, right):
        if not isinstance(left, dict) or not isinstance(right, dict) or left.keys() != right.keys():
            return False
        try:
            return all(abs(float(left[k]) - float(right[k])) <= 1e-6 for k in left)
        except (TypeError, ValueError):
            return False

    def _committed_shaping(self, trace, sent, entries):
        """Recognize the local limiter's successful commit, never an arbitrary changed command."""
        if (
            trace.get("execution_version") != 2
            or not self.cfg.execution.smoothing_enabled
            or trace.get("execution") != asdict(self.cfg.execution)
        ):
            return False
        if self.cfg.execution.mode == "timed_cubic":
            from linker_lerobot.trajectory import ArmTrajectory

            for entry in entries:
                if "trajectory" in entry:
                    plan = ArmTrajectory.from_payload(entry["trajectory"])
                    if (
                        not entry.get("trajectory_approved")
                        or plan.fingerprint() != entry.get("trajectory_digest")
                        or plan.source_block != trace["block_id"]
                        or plan.plan_id
                        not in entry.get("execution_commit", {}).get("trajectory_ids", {}).values()
                    ):
                        return False
        commits = [entry.get("execution_commit") for entry in entries]
        commit = commits[0]
        if not isinstance(commit, dict) or any(value != commit for value in commits):
            return False
        base, revision = commit.get("base_revision"), commit.get("revision")
        if commit.get("kind") != "policy_smoother" or type(base) is not int or type(revision) is not int:
            return False
        if base < 0 or revision != base + 1:
            return False
        if self.last_execution_revision is not None and base != self.last_execution_revision:
            return False
        return all(
            entry.get("smoothing", {}).get("base_revision") == base
            and not entry.get("smoothing", {}).get("gap_reset")
            and self._same_action(entry.get("input_action"), trace["action"])
            and self._same_action(entry.get("smoothing_target"), sent)
            for entry in entries
        )

    def request(self, snapshot, generation, now_ns):
        self.ready(now_ns)
        parent, start = None, 0
        reason = self.reason
        delay = self.estimate_delay()
        self.last_budget = prefix_budget(self.cfg.rtc_horizon, self.cfg.chunk_steps, delay)
        if self.anchor and now_ns <= self.anchor[2]:
            parent = self.anchor[0]
            block, _ = self.blocks[parent]
            start = (snapshot["monotonic_ns"] - block["monotonic_ns"]) // self.period_ns
            lifetime = (block["valid_until_ns"] - snapshot["monotonic_ns"]) // self.period_ns
            self.last_budget = prefix_budget(
                self.cfg.rtc_horizon, self.cfg.chunk_steps, delay, parent_start=start, lifetime_steps=lifetime
            )
            if self.last_budget["blocked_by"]:
                parent, start, reason = None, 0, "insufficient_rtc_budget"
        elif self.anchor:
            self.invalidate("prefix_expired")
            reason = self.reason
        return RTCRequest(
            "",
            snapshot["session_id"],
            generation,
            self.epoch,
            snapshot["observation_id"],
            snapshot["monotonic_ns"],
            snapshot["valid_until_ns"],
            delay,
            parent,
            int(start),
            reason,
        )

    def status(self):
        """Cheap control-tick status; no percentile calculation or large history copies."""
        return {
            "sampling_mode": self.cfg.rtc_mode,
            "prefix_mode": self.cfg.rtc_prefix_mode,
            "effective": self.counts[
                "model_guided_installed" if self.cfg.rtc_prefix_mode == "model_plan" else "guided_installed"
            ]
            > 0,
            "execution_exact_effective": self.counts["guided_installed"] > 0,
            "consecutive_model_guided_installed": self.model_guided_streak,
            "steady_guided_install_fraction": self.counts["steady_guided_installed"]
            / max(1, self.counts["steady_installed"]),
            "invalidation_reasons": dict(self.invalidations),
            **dict(self.counts),
            **{
                name: self.counts[name]
                for name in (
                    "guided",
                    "unguided",
                    "guided_published",
                    "guided_installed",
                    "unguided_installed",
                    "model_guided_installed",
                    "model_unguided_installed",
                    "normal_shaping_receipts",
                    "max_consecutive_model_guided_installed",
                    "steady_installed",
                    "steady_guided_installed",
                )
            },
        }

    def report(self):
        return {
            "requested": "on",
            "negotiated": "on",
            "protocol_version": RTC_PROTOCOL_VERSION,
            **self.status(),
            "budget": dict(self.last_budget),
            "fallback_reasons": dict(self.reasons),
            "delay_steps": self.estimate_delay(),
            "horizon": self.cfg.rtc_horizon,
            "guidance_weight": self.cfg.rtc_guidance_weight,
            "prefix_schedule": self.cfg.rtc_prefix_schedule,
            "history_size": len(self.blocks),
            "observation_to_first_dispatch_ms": {
                "count": len(self.first_dispatch_latencies),
                "p50": float(np.percentile(list(self.first_dispatch_latencies.values()), 50)),
                "p95": float(np.percentile(list(self.first_dispatch_latencies.values()), 95)),
            }
            if self.first_dispatch_latencies
            else {"count": 0},
            "delay_seed_ms": self.seed_ms,
            "guided_latency_samples": len(self.latencies),
            "unguided_latency_samples": len(self.unguided_latencies),
        }
