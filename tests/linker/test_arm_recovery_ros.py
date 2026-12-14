"""Versioned recovery transport with an injected ROS server; never real hardware."""

import time

import pytest

from linker_lerobot.robots.arm.recovery_client import RosRecoveryClient
from linker_lerobot.ros2.context import Ros2Context
from tests.linker.conftest import requires_rclpy


@requires_rclpy
def test_discovery_state_and_action_result_are_verified():
    package = "rokae_control_msgs"
    import importlib

    from rclpy.action import ActionServer
    from rclpy.callback_groups import ReentrantCallbackGroup

    messages = pytest.importorskip(package + ".srv")
    try:
        action_type = importlib.import_module(package + ".action").RecoverArm
    except AttributeError:
        pytest.fail("Rokae recovery message overlay is incompatible; rebuild the project messages")
    ctx = Ros2Context.acquire("recovery_contract_test")
    group = ReentrantCallbackGroup()
    held = [False]
    calls = []
    valid_profile = [True]

    def state(request, response):
        response.state.driver_id = "test-driver"
        response.state.held = held[0]
        response.state.owner_id = "test-owner" if held[0] else ""
        response.state.control_ready = not held[0]
        return response

    def profile(request, response):
        response.valid = response.limits_enabled = response.coupling_verified = valid_profile[0]
        response.message = "Controller soft limits unavailable" if not valid_profile[0] else "Ready"
        response.profile_id = "test-profile"
        return response

    def execute(goal):
        command = goal.request
        assert command.driver_id == "test-driver"
        assert command.protocol_version == 1
        calls.append((command.operation, command.owner_id))
        response = action_type.Result()
        response.stop_confirmed = True
        if command.operation == "begin":
            held[0] = True
        if command.operation == "finish":
            held[0] = False
        if command.operation == "drag":
            response.message = "transition unconfirmed"
            goal.abort()
        else:
            goal.succeed()
        return response

    query = ctx.node.create_service(
        messages.GetArmRecovery, "/right_arm/sdk/recovery/state", state, callback_group=group
    )
    safety = ctx.node.create_service(
        messages.GetArmSafety, "/right_arm/sdk/safety_profile", profile, callback_group=group
    )

    def validate(request, response):
        assert request.profile_id == "test-profile"
        assert len(request.positions) == 7
        assert request.margin_rad == pytest.approx(0.0872664626)
        response.request_id, response.profile_id = request.request_id, request.profile_id
        response.code, response.valid = 0, True
        return response

    validation = ctx.node.create_service(
        messages.ValidateArmTarget, "/right_arm/sdk/validate_target", validate, callback_group=group
    )
    action = ActionServer(
        ctx.node, action_type, "/right_arm/sdk/recovery/execute", execute, callback_group=group
    )
    client = RosRecoveryClient(ctx, "right")

    def until(predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            client.poll()
            assert time.monotonic() < deadline, client.detail
            time.sleep(0.01)

    try:
        until(lambda: client.available and client.control_ready)
        assert not calls
        checked, request_id, profile_id = client.validate_target([0.0] * 7)
        until(lambda: checked.done())
        assert checked.result().valid and checked.result().code == 0
        assert checked.result().request_id == request_id and checked.result().profile_id == profile_id
        client.execute("begin", "test-owner").result(3)
        until(lambda: client.held)
        assert not client.control_ready
        refreshed = client.refresh_profile()
        until(refreshed.done)
        assert refreshed.result().code == 0 and client.safety_ready
        valid_profile[0] = False
        rejected = client.refresh_profile()
        until(rejected.done)
        with pytest.raises(RuntimeError, match="soft limits unavailable"):
            rejected.result()
        assert not client.safety_ready
        valid_profile[0] = True
        refreshed = client.refresh_profile()
        until(refreshed.done)
        assert refreshed.result().code == 0
        with pytest.raises(RuntimeError, match="unconfirmed"):
            client.execute("drag", "test-owner").result(3)
        client.execute("finish", "test-owner").result(3)
        until(lambda: client.control_ready)
        assert calls == [("begin", "test-owner"), ("drag", "test-owner"), ("finish", "test-owner")]
    finally:
        client.close()
        action.destroy()
        ctx.node.destroy_service(query)
        ctx.node.destroy_service(safety)
        ctx.node.destroy_service(validation)
        ctx.release()


@requires_rclpy
@pytest.mark.parametrize(
    "wire_type", ["legacy_control_msgs/srv/GetArmRecovery", "legacy_control_msgs/srv/GetArmRecovery"]
)
def test_foreign_recovery_types_fail_closed(wire_type, monkeypatch):
    from types import SimpleNamespace

    node = SimpleNamespace(
        get_service_names_and_types=lambda: [("/right_arm/sdk/recovery/state", [wire_type])]
    )
    client = RosRecoveryClient(SimpleNamespace(node=node), "right")
    monkeypatch.setattr(
        "linker_lerobot.robots.arm.recovery_client.importlib.import_module",
        lambda *_: pytest.fail("foreign recovery package must not be imported"),
    )
    client._discover()
    assert not client.available and not client.control_ready and not client.safety_ready
    assert "rokae_control_msgs" in client.detail
    assert client._action is None and not client._clients
