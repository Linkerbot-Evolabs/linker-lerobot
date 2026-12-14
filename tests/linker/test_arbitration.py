"""Real policy proposals, per-group takeover, release fences and demonstration eligibility."""

import time
from types import SimpleNamespace

import pytest

from linker_lerobot.recording.arbitration import ControlArbiter, aggregate_source


def test_session_uses_action_clutches_for_each_arm(tmp_path):
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig
    from linker_lerobot.teleoperators.contract import TeleopAction

    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                side="both",
                left_arm=MockArmConfig(n_joints=2),
                right_arm=MockArmConfig(n_joints=2),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            teleop_is_joint_space=True,
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
        )
    )
    session._connect()
    try:
        action = TeleopAction(
            sides=("left", "right"), engaged=True, engaged_sides={"left": False, "right": True}
        ).to_dict()
        action.update(dict.fromkeys(session.robot.action_features, 0.02))
        session.teleop = SimpleNamespace(
            get_action=lambda: dict(action),
            disconnect=lambda: None,
            status={"engaged": {"left": True, "right": False}},
        )
        session._tick()
        assert session._tick_groups["right_arm"]["engaged"]
        assert not session._tick_groups["left_arm"]["engaged"]
    finally:
        session._disconnect()


@pytest.mark.parametrize("human_group", ["left_arm", "right_arm", "left_hand", "right_hand"])
def test_policy_takeover_release_timeout_and_independent_groups(human_group):
    names = [f"{side}_{kind}.j.pos" for side in ("left", "right") for kind in ("arm", "hand")]
    arbiter = ControlArbiter(names, "session", policy_id="policy")
    obs = dict.fromkeys(names, 0.1)
    human = dict.fromkeys(names, 0.5)
    policy = dict.fromkeys(names, 0.8)
    arbiter.observe(1, 1_000_000_000)

    def submit(sequence, observation_id=1, now_ns=1_010_000_000, **kw):
        arbiter.submit(
            session_id="session",
            policy_id="policy",
            sequence=sequence,
            observation_id=observation_id,
            action=policy,
            now_ns=now_ns,
            **kw,
        )

    submit(0)
    action, groups, events, proposal = arbiter.resolve(obs, human, set(), now_ns=1_020_000_000)
    assert action == policy and aggregate_source(groups) == "policy" and not events
    action, groups, events, _ = arbiter.resolve(obs, human, {human_group}, now_ns=1_030_000_000)
    assert action[f"{human_group}.j.pos"] == 0.5
    assert all(value == 0.8 for key, value in action.items() if not key.startswith(human_group))
    assert aggregate_source(groups) == "mixed"
    assert groups[human_group]["is_intervention"]
    assert events[0]["event"] == "start"
    # Releasing the clutch stops motion but keeps the takeover latched: adjusting the
    # operator's hand posture must not hand the group back to the policy.
    action, groups, events, _ = arbiter.resolve(obs, human, set(), now_ns=1_040_000_000)
    assert action[f"{human_group}.j.pos"] == 0.1
    assert not events
    assert groups[human_group]["is_intervention"] and groups[human_group]["action_source"] == "hold"
    assert human_group in arbiter.operator_owned
    submit(1)
    action, groups, events, _ = arbiter.resolve(obs, human, set(), now_ns=1_050_000_000)
    # A fresh policy chunk cannot reclaim a latched group on its own.
    assert action[f"{human_group}.j.pos"] == 0.1
    assert all(value == 0.8 for key, value in action.items() if not key.startswith(human_group))
    assert groups[human_group]["is_intervention"] and not events
    assert groups[human_group]["action_source"] == "hold"
    # Only an explicit hand-back returns the group to the policy.
    arbiter.hand_back()
    assert not arbiter.operator_owned
    # The release fence still applies: the proposal issued before the hand-back must
    # not reclaim the group; a fresh one must.
    action, groups, events, _ = arbiter.resolve(obs, human, set(), now_ns=1_060_000_000)
    assert action[f"{human_group}.j.pos"] == 0.1 and events[0]["event"] == "end"
    submit(2)
    action, groups, events, _ = arbiter.resolve(obs, human, set(), now_ns=1_070_000_000)
    assert action == policy and not events
    action, groups, _, _ = arbiter.resolve(obs, human, set(), now_ns=1_250_000_000)
    assert action == obs and aggregate_source(groups) == "hold"
    with pytest.raises(ValueError, match="sequence"):
        submit(1)
    with pytest.raises(ValueError, match="expired"):
        submit(3, now_ns=1_250_000_000)
    assert proposal["action"] == policy


def test_policy_rejects_unknown_joints_and_nonfinite_or_old_observations():
    arbiter = ControlArbiter(["right_arm.j.pos"], "s", policy_id="p")
    arbiter.observe(1, 100)
    base = {"session_id": "s", "policy_id": "p", "sequence": 0, "observation_id": 1, "now_ns": 101}
    for action in ({}, {"wrong": 0}, {"right_arm.j.pos": float("nan")}):
        with pytest.raises(ValueError):
            arbiter.submit(**base, action=action)
    with pytest.raises(ValueError, match="identity"):
        arbiter.submit(**{**base, "session_id": "old"}, action={"right_arm.j.pos": 0})
    with pytest.raises(ValueError, match="unknown"):
        arbiter.submit(**{**base, "observation_id": 2}, action={"right_arm.j.pos": 0})


def test_hand_demonstration_without_arm_clutch_is_trainable(tmp_path):
    from linker_lerobot.data import Task
    from linker_lerobot.data.capture import load_manifest
    from linker_lerobot.data.training import VLASequenceDataset
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig

    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(n_joints=2),
                hand=MockHandConfig(model="o6"),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
        )
    )
    session._connect()
    session.status.state = "teleop"
    session.teleop = SimpleNamespace(get_action=lambda: {"engaged": 0}, disconnect=lambda: None)
    try:
        session._tick()
        session._begin_episode(Task(id="t", name="Close hand"))
        # Refresh the timestamped hand feedback immediately before the primitive
        # request; CI scheduling can otherwise exceed the stale-feedback window.
        if session.gestures is not None and session.gestures.step is not None:
            session.gestures.step.feedback_updated_at = time.monotonic()
        session.select_primitive("right", "fist")
        session._handle_requests()
        for _ in range(8):
            session._tick()
        session.stop_episode(valid=True, outcome="success")
        session._handle_requests()
    finally:
        session._disconnect()
    rows = load_manifest(session.dataset_root)["episodes"]["0"]["records"]
    hand_keys = [key for key in rows[0]["action"] if key.startswith("right_hand")]
    assert any(abs(rows[-2]["action"][key] - rows[0]["action"][key]) > 0.01 for key in hand_keys)
    assert all(row["groups"]["right_hand"]["action_source"] == "demo" for row in rows[:-1])
    assert all(not row["engaged"] and not row["is_intervention"] for row in rows)
    assert len(VLASequenceDataset(session.dataset_root)) == 8


def test_mixed_policy_actions_require_explicit_vla_opt_in(tmp_path):
    from linker_lerobot.data.training import VLASequenceDataset

    row = {
        "action_source": "mixed",
        "groups": {
            "right_arm": {"action_source": "policy"},
            "right_hand": {"action_source": "human"},
        },
    }
    view = object.__new__(VLASequenceDataset)
    view.allow_mixed = False
    assert not view._demonstration(row)
    view.allow_mixed = True
    assert view._demonstration(row)


def test_home_requires_a_new_policy_proposal():
    arbiter = ControlArbiter(["right_arm.j.pos"], "s", policy_id="p")
    obs = {"right_arm.j.pos": 0}
    arbiter.observe(1, 1)
    arbiter.submit(
        session_id="s", policy_id="p", sequence=0, observation_id=1, action={"right_arm.j.pos": 1}, now_ns=2
    )
    arbiter.resolve(obs, {}, set(), home={"right_arm.j.pos": 0.2}, now_ns=3)
    action, groups, _, _ = arbiter.resolve(obs, {}, set(), now_ns=4)
    assert action == obs and groups["right_arm"]["action_source"] == "hold"


def test_arm_policy_requires_a_releasable_clutch(tmp_path):
    from linker_lerobot.recording import Session
    from linker_lerobot.teleoperators.keyboard_arm_hand import LinkerKeyboardTeleopConfig
    from tests.linker.test_session import config

    cfg = config(tmp_path, policy_id="p")
    cfg.teleop = LinkerKeyboardTeleopConfig(require_clutch=False, mock_events=True)
    session = Session(cfg)
    with pytest.raises(ValueError, match="require_clutch"):
        session._connect()
    assert session.robot is None
