"""Deployment validation without loading model weights or commanding devices."""

import json
import time
from pathlib import Path

from linker_lerobot.policy_checkpoint import load_config, validate_normalizers, validate_saved_normalizers


def checkpoint_preflight(cfg, contract):
    model = Path(cfg.checkpoint)
    for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(f"Missing checkpoint asset: {model / name}")
    config = load_config(model)
    contract.validate_checkpoint(config, cfg)
    if cfg.backend == "rpc":
        validate_saved_normalizers(config, model)
        return config

    from lerobot.policies.factory import make_pre_post_processors

    overrides = {"device_processor": {"device": "cpu"}}
    for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for step in json.loads((model / filename).read_text())["steps"]:
            state = step.get("state_file")
            if state and (Path(state).name != state or not (model / state).is_file()):
                raise FileNotFoundError(f"Missing or unsafe processor statistic: {state}")
            if step.get("registry_name") == "tokenizer_processor":
                from transformers import AutoTokenizer

                name = cfg.tokenizer or step["config"].get("tokenizer_name")
                try:
                    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
                except (OSError, ValueError) as exc:
                    raise ValueError(
                        f"Tokenizer unavailable locally: {name}. Run PI05 prepare or set policy.tokenizer."
                    ) from exc
                overrides["tokenizer_processor"] = {"tokenizer": tokenizer}
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(model),
        preprocessor_overrides=overrides,
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    validate_normalizers(config, pre, post)
    return config


def validate_controllers(robot_config, controllers):
    """Check the actual driver plugin, not just a topic name that two plugins can share."""
    indexed = {item.name.strip("/"): item for item in controllers}
    for side in robot_config.sides:
        arm = robot_config.arm_for(side)
        if arm.type != "ros2_joint_trajectory":
            continue
        topic = arm.command_topic or f"/{side}_arm_controller/joint_trajectory"
        name = topic.rsplit("/", 1)[0].strip("/")
        controller = indexed.get(name)
        expected = "joint_trajectory_controller/JointTrajectoryController"
        if controller is None or controller.type != expected or controller.state != "active":
            actual = f"{controller.type} ({controller.state})" if controller else "missing"
            raise ValueError(
                f"{name}: expected active {expected}, found {actual}; start the policy station arm driver"
            )


def controller_preflight(robot_config, timeout_s=5.0, *, execution=None):
    """Only call the controller manager's read-only list service."""
    if not any(robot_config.arm_for(side).type == "ros2_joint_trajectory" for side in robot_config.sides):
        return
    from controller_manager_msgs.srv import ListControllers

    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire()
    client = None
    try:
        client = ctx.node.create_client(ListControllers, "/controller_manager/list_controllers")
        if not client.wait_for_service(timeout_sec=timeout_s):
            raise TimeoutError(
                "Controller manager unavailable; start the policy station driver and check ROS_DOMAIN_ID"
            )
        future = client.call_async(ListControllers.Request())
        deadline = time.monotonic() + timeout_s
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            future.cancel()
            raise TimeoutError("Controller manager list_controllers timed out")
        validate_controllers(robot_config, future.result().controller)
        if execution is not None and execution.mode == "timed_cubic":
            trajectory_controller_preflight(
                ctx, robot_config, timeout_s, execution.trajectory_validation_report
            )
    finally:
        if client is not None:
            ctx.node.destroy_client(client)
        ctx.release()


def validate_trajectory_controller_parameters(params, rate):
    expected = {
        "interpolation_method": "splines",
        "interpolate_from_desired_state": True,
        "allow_nonzero_velocity_at_trajectory_end": True,
        "command_interfaces": ["position"],
        "use_sim_time": False,
    }
    if (
        any(params.get(k) != v for k, v in expected.items())
        or not {"position", "velocity"}.issubset(params.get("state_interfaces", []))
        or rate != 100
    ):
        raise ValueError(
            "timed-cubic requires 100 Hz JTC, splines, position commands, position/velocity feedback, desired-state interpolation and a real ROS clock"
        )


def trajectory_controller_preflight(ctx, robot_config, timeout_s, report_path=None, *, benchmark=False):
    from rcl_interfaces.srv import GetParameters
    from rclpy.parameter import parameter_value_to_python
    from rokae_control_msgs import srv

    if not hasattr(srv, "ValidateArmTrajectory"):
        raise ValueError("timed-cubic requires rebuilt rokae_control_msgs/arm driver")
    clients = []
    profiles = {}

    def parameters(node, names):
        client = ctx.node.create_client(GetParameters, node + "/get_parameters")
        clients.append(client)
        if not client.wait_for_service(timeout_sec=timeout_s):
            raise TimeoutError(f"Missing parameter service: {node}")
        request = GetParameters.Request()
        request.names = names
        future = client.call_async(request)
        end = time.monotonic() + timeout_s
        while not future.done() and time.monotonic() < end:
            time.sleep(0.005)
        if not future.done():
            future.cancel()
            raise TimeoutError(f"Parameter query timed out: {node}")
        return dict(zip(names, map(parameter_value_to_python, future.result().values), strict=True))

    try:
        rate = parameters("/controller_manager", ["update_rate"])["update_rate"]
        for side in robot_config.sides:
            arm = robot_config.arm_for(side)
            if (
                arm.type != "ros2_joint_trajectory"
                or arm.max_relative_target is None
                or abs(arm.time_from_start_s - 0.05) > 1e-9
            ):
                raise ValueError(
                    "timed-cubic requires the 50ms trajectory arm backend and a measured lead bound"
                )
            name = (arm.command_topic or f"/{side}_arm_controller/joint_trajectory").rsplit("/", 1)[0]
            values = parameters(
                name,
                [
                    "interpolation_method",
                    "interpolate_from_desired_state",
                    "allow_nonzero_velocity_at_trajectory_end",
                    "command_interfaces",
                    "state_interfaces",
                    "use_sim_time",
                ],
            )
            validate_trajectory_controller_parameters(values, rate)
            client = ctx.node.create_client(srv.ValidateArmTrajectory, f"/{side}_arm/sdk/validate_trajectory")
            clients.append(client)
            if not client.wait_for_service(timeout_sec=timeout_s):
                raise ValueError(
                    "Driver does not advertise validate_trajectory; restart the rebuilt arm driver"
                )
            client = ctx.node.create_client(srv.GetArmSafety, f"/{side}_arm/sdk/safety_profile")
            clients.append(client)
            if not client.wait_for_service(timeout_sec=timeout_s):
                raise ValueError("Missing read-only safety profile service")
            future = client.call_async(srv.GetArmSafety.Request(refresh=False))
            end = time.monotonic() + timeout_s
            while not future.done() and time.monotonic() < end:
                time.sleep(0.005)
            if not future.done():
                future.cancel()
                raise TimeoutError("Safety profile query timed out")
            reply = future.result()
            if not reply.valid or not reply.profile_id:
                raise ValueError("Safety profile is not ready")
            profiles[side] = reply.profile_id
        if not benchmark:
            from linker_lerobot.trajectory_validation_report import validate_report

            validate_report(report_path, profiles)
        return profiles
    finally:
        for client in clients:
            ctx.node.destroy_client(client)
