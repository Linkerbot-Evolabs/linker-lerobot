"""One owner per execution group, with bounded-age policy proposals and release fences."""

from __future__ import annotations

import copy
import threading
import time
from collections import deque

import numpy as np


def aggregate_source(groups):
    sources = {v["action_source"] for v in groups.values()} - {"hold"}
    if not sources:
        return "hold"
    if sources <= {"demo", "human"}:
        return "human" if "human" in sources else "demo"
    return next(iter(sources)) if len(sources) == 1 else "mixed"


def execution_group(name):
    group = name.split(".", 1)[0]
    return group.replace("_arm", "_hand") if name.endswith(".gripper.pos") else group


class ControlArbiter:
    def __init__(self, action_names, session_id, *, policy_id=None, policy_groups=None, timeout_s=0.2):
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("policy timeout must be finite and positive")
        self.groups = {}
        for name in action_names:
            self.groups.setdefault(execution_group(name), []).append(name)
        self.session_id, self.policy_id = session_id, policy_id
        self.policy_groups = (
            set(policy_groups if policy_groups is not None else self.groups) if policy_id else set()
        )
        if policy_id and not self.policy_groups:
            raise ValueError("Policy arbitration requires at least one execution group")
        if not self.policy_groups <= self.groups.keys() or (policy_groups and not policy_id):
            raise ValueError("Unknown policy group or missing policy_id")
        self.timeout_ns = int(timeout_s * 1e9)
        self.proposal = None
        self.sequence = -1
        self.observations = deque(maxlen=128)
        self.owners = dict.fromkeys(self.groups, "hold")
        self.release_sequence = dict.fromkeys(self.groups, -1)
        self.started = set()
        self.armed = False
        # Groups the operator has taken over from the policy. The latch survives
        # releasing the clutch: letting go only stops motion, it does not hand
        # control back. ``hand_back`` is the single explicit way out.
        self.human_owned = set()
        # Groups whose takeover has been announced; kept separate from
        # ``human_owned`` so hand-back can still emit its ``end`` event.
        self.intervening = set()
        self.pending_releases = set()
        self.lock = threading.RLock()

    def observe(self, observation_id, now_ns):
        with self.lock:
            self.observations.append((observation_id, now_ns))

    def submit(
        self,
        *,
        session_id,
        policy_id,
        sequence,
        observation_id,
        action,
        now_ns=None,
        valid_until_ns=None,
        policy_trace=None,
    ):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        with self.lock:
            if session_id != self.session_id or policy_id != self.policy_id or not self.policy_id:
                raise ValueError("Policy or session identity mismatch")
            if sequence <= self.sequence:
                raise ValueError("Policy sequence must increase")
            observed = dict(self.observations).get(observation_id)
            if observed is None or not 0 <= now_ns - observed <= self.timeout_ns:
                raise ValueError("Policy observation is unknown or expired")
            if valid_until_ns is not None and (
                type(valid_until_ns) is not int or not now_ns <= valid_until_ns <= observed + self.timeout_ns
            ):
                raise ValueError("Policy sensor deadline is invalid or expired")
            required = {key for group in self.policy_groups for key in self.groups[group]}
            if action.keys() != required or not all(np.isfinite(v) for v in action.values()):
                raise ValueError("Policy action must contain exactly the configured finite joint targets")
            self.sequence = sequence
            self.proposal = {
                "policy_id": policy_id,
                "sequence": sequence,
                "observation_id": observation_id,
                "observation_monotonic_ns": observed,
                "received_monotonic_ns": now_ns,
                "action": dict(action),
                **({"policy_trace": copy.deepcopy(policy_trace)} if policy_trace is not None else {}),
                "valid_until_ns": valid_until_ns
                if valid_until_ns is not None
                else observed + self.timeout_ns,
            }

    def clear_policy(self):
        """Drop the current proposal without changing sequence or observation identity."""
        with self.lock:
            self.proposal = None

    def set_armed(self, armed):
        """Mark whether the policy is meant to drive; an early clutch grab is then an intervention.

        Without this, a takeover that happens before the policy's first action is
        recorded as a plain demonstration, and RECAP cannot mark it as S1.
        """
        with self.lock:
            self.armed = bool(armed)

    def release(self, group):
        with self.lock:
            if group not in self.groups:
                raise ValueError("Unknown execution group")
            self.release_sequence[group] = self.sequence
            self.pending_releases.add(group)

    def hand_back(self, group=None):
        """Return one or every operator-owned group to the policy.

        This is the explicit way out of a takeover. Releasing the clutch merely
        stops motion, so the operator can adjust their hand posture without the
        policy resuming underneath them.
        """
        with self.lock:
            targets = list(self.human_owned) if group is None else [group]
            for target in targets:
                if target not in self.groups:
                    raise ValueError(f"Unknown execution group: {target}")
                self.release_sequence[target] = self.sequence
                self.pending_releases.add(target)
                self.human_owned.discard(target)

    @property
    def operator_owned(self):
        with self.lock:
            return set(self.human_owned)

    def resolve(self, observation, human_action, human_groups, *, engaged_groups=(), home=None, now_ns=None):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        with self.lock:
            proposal = self.proposal
            fresh = (
                proposal is not None
                and 0 <= now_ns - proposal["observation_monotonic_ns"] <= self.timeout_ns
                and now_ns <= proposal["valid_until_ns"]
            )
            if proposal is not None:
                trace = proposal.get("policy_trace") or {}
                if trace.get("execution_version") == 2:
                    # An observation can remain fresh after its last action's
                    # publication slot has ended. Do not replay that action.
                    deadline = trace.get("dispatch_deadline_ns")
                    fresh = fresh and type(deadline) is int and now_ns < deadline
                    if not fresh:
                        self.proposal = proposal = None
            action, groups, events = {}, {}, []
            for group, keys in self.groups.items():
                before = self.owners[group]
                human = group in human_groups
                owned = group in self.human_owned
                if before in {"human", "demo", "home"} and not human and not owned:
                    self.release_sequence[group] = self.sequence
                self.pending_releases.discard(group)
                if home is not None:
                    source, target = "home", home
                    self.release_sequence[group] = self.sequence
                    self.human_owned.discard(group)
                elif human:
                    # Armed rollout makes an early grab a takeover, but only for groups the
                    # policy actually controls; hand-only gestures stay plain demonstrations.
                    takeover = group in self.started or (self.armed and group in self.policy_groups)
                    if takeover:
                        self.human_owned.add(group)
                        source = "human"
                    else:
                        source = "demo"
                    target = human_action
                elif owned:
                    # Latched takeover: the clutch released, so hold the measured pose and
                    # keep the group away from the policy until an explicit hand-back.
                    source, target = "hold", observation
                elif group in self.policy_groups and fresh and self.sequence > self.release_sequence[group]:
                    source, target = "policy", proposal["action"]
                    self.started.add(group)
                else:
                    source, target = "hold", observation
                action.update({key: float(target.get(key, observation[key])) for key in keys})
                holding_owned = group in self.human_owned and group in self.policy_groups
                was_intervening = group in self.intervening
                if holding_owned != was_intervening:
                    events.append(
                        {
                            "group": group,
                            "event": "start" if holding_owned else "end",
                            "monotonic_ns": now_ns,
                        }
                    )
                    if holding_owned:
                        self.intervening.add(group)
                    else:
                        self.intervening.discard(group)
                groups[group] = {
                    "action_source": source,
                    "engaged": group in engaged_groups,
                    "is_intervention": holding_owned,
                    "intervention_available": group in self.policy_groups,
                }
                self.owners[group] = source
            return action, groups, events, copy.deepcopy(proposal)
