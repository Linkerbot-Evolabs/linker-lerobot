#!/usr/bin/env python3
"""Activate only named, already-loaded hardware; require confirmed lifecycle state.

Called by run_arm.py only after OS realtime checks. Unlike the installed Jazzy
hardware_spawner, a failed transition MUST produce a nonzero exit code.
"""

from __future__ import annotations

import argparse


def require_active(reply, name):
    if not reply.ok or reply.state.id != 3:  # lifecycle_msgs/State.PRIMARY_STATE_ACTIVE
        raise RuntimeError(f"Hardware {name} did not activate: ok={reply.ok}, state={reply.state.id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("components", nargs="+")
    args = parser.parse_args()
    import rclpy
    from controller_manager_msgs.srv import ListHardwareComponents, SetHardwareComponentState
    from lifecycle_msgs.msg import State

    rclpy.init()
    node = rclpy.create_node("linker_hardware_activation")
    clients = []
    try:

        def call(kind, endpoint, request):
            client = node.create_client(kind, "/controller_manager/" + endpoint)
            clients.append(client)
            if not client.wait_for_service(timeout_sec=30):
                raise TimeoutError(endpoint + " unavailable")
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=30)
            if not future.done():
                future.cancel()
                raise TimeoutError(endpoint + " did not confirm transition")
            return future.result()

        listed = call(ListHardwareComponents, "list_hardware_components", ListHardwareComponents.Request())
        names = {component.name for component in listed.component}
        if set(args.components) - names:
            raise RuntimeError(f"Requested hardware was not loaded: {set(args.components) - names}")
        for name in args.components:
            request = SetHardwareComponentState.Request(
                name=name, target_state=State(id=State.PRIMARY_STATE_ACTIVE, label="active")
            )
            require_active(call(SetHardwareComponentState, "set_hardware_component_state", request), name)
            node.get_logger().info(f"Confirmed active hardware: {name}")
    finally:
        for client in clients:
            node.destroy_client(client)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
