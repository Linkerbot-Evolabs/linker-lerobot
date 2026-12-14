"""Shared sample eligibility for training readers and the review inspector."""


def demonstration(row, allow_mixed=False):
    groups = row.get("groups")
    if not groups:
        return row.get("action_source") in {"demo", "human"}
    sources = {group["action_source"] for group in groups.values()}
    return bool(sources & {"demo", "human"}) and (
        sources <= {"demo", "human", "hold"} or allow_mixed and sources <= {"demo", "human", "hold", "policy"}
    )


def rl_exclusion(row, index, length, *, successor=None):
    if not row.get("action_valid"):
        return "no_action"
    if not row.get("transition_valid"):
        return "invalid_transition"
    if not row.get("reward_valid"):
        return "invalid_reward"
    next_step_id = row.get("next_step_id", -1) if successor is None else successor
    if next_step_id < 0 or next_step_id >= length:
        return "missing_successor"
    if successor is None and next_step_id != index + 1:
        return "missing_successor"
    if successor is not None and next_step_id <= index:
        return "missing_successor"
    # ``hold`` repeats the observation as the action while the policy is paused;
    # it is a wait, not a demonstration, and must not become a trained action target.
    if row.get("action_source") in {"home", "safety", "unknown", "hold"}:
        return "excluded_action_source"
    return None


def vla_exclusion(row, index, success, allow_mixed=False):
    if not row.get("action_valid"):
        return "no_action"
    if not row.get("observation_valid"):
        return "invalid_observation"
    if not demonstration(row, allow_mixed):
        return "not_demonstration"
    if success is not None and index > success:
        return "after_success"
    return None
