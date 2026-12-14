"""Pose interruption keeps fake ROS alive through stop cleanup; no ROS or hardware IO."""

import signal
import sys
from types import ModuleType, SimpleNamespace

import pytest

from linker_lerobot.ros2 import context
from linker_lerobot.scripts.pose_cancellation import PoseCancellation, PoseCancelled


@pytest.fixture
def fake_ros(monkeypatch):
    state = SimpleNamespace(alive=False, handlers=0, init_calls=[], events=[])
    rclpy = ModuleType("rclpy")
    rclpy.__path__ = []
    signals = ModuleType("rclpy.signals")
    signals.SignalHandlerOptions = SimpleNamespace(NO=0, ALL=3)
    signals.get_current_signal_handlers_options = lambda: state.handlers

    def init(**kwargs):
        state.init_calls.append(kwargs)
        state.alive = True
        state.handlers = kwargs.get("signal_handler_options", signals.SignalHandlerOptions.ALL)

    def shutdown():
        state.events.append("context_shutdown")
        state.alive = False
        state.handlers = signals.SignalHandlerOptions.NO

    node = SimpleNamespace(destroy_node=lambda: state.events.append("node_destroy"))
    rclpy.ok = lambda: state.alive
    rclpy.init = init
    rclpy.shutdown = shutdown
    rclpy.create_node = lambda name: node
    executors = ModuleType("rclpy.executors")

    class Executor:
        def __init__(self, **kwargs):
            pass

        def add_node(self, node):
            pass

        def shutdown(self, **kwargs):
            state.events.append("executor_shutdown")

    class Thread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, **kwargs):
            pass

    executors.MultiThreadedExecutor = Executor
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.signals", signals)
    monkeypatch.setitem(sys.modules, "rclpy.executors", executors)
    monkeypatch.setattr(context, "_require_rclpy", lambda: rclpy)
    monkeypatch.setattr(context.threading, "Thread", Thread)
    monkeypatch.setattr(context.Ros2Context, "_instance", None)
    yield state
    while context.Ros2Context.current() is not None:
        context.Ros2Context.current().release()


def test_default_context_retains_existing_ros_signal_initialization(fake_ros):
    ctx = context.Ros2Context.acquire()
    assert fake_ros.init_calls == [{"args": None}]
    assert fake_ros.handlers == 3
    ctx.release()
    assert not fake_ros.alive


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_pose_signal_waits_for_stop_cleanup_before_ros_release(fake_ros, signum):
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with PoseCancellation() as cancellation:
        ctx = context.Ros2Context.acquire(install_signal_handlers=False)
        assert fake_ros.init_calls == [{"args": None, "signal_handler_options": 0}]
        try:
            # Invoke the process handler directly; never signal a real process.
            signal.getsignal(signum)(signum, None)
            assert fake_ros.alive
            with pytest.raises(PoseCancelled) as requested:
                cancellation.check()
            assert requested.value.signum == signum
            fake_ros.events.append("cancel_goal")
            # Repeated Ctrl+C/termination during a bounded stop wait must not
            # raise asynchronously or invalidate clients used by that wait.
            for repeated in (signal.SIGINT, signal.SIGTERM, signal.SIGINT):
                signal.getsignal(repeated)(repeated, None)
            assert fake_ros.alive
            fake_ros.events.extend(["hand_hold_published", "stop_confirmed"])
        finally:
            ctx.release()
    assert fake_ros.events.index("stop_confirmed") < fake_ros.events.index("context_shutdown")
    assert {sig: signal.getsignal(sig) for sig in previous} == previous


def test_pose_opt_out_rejects_existing_signal_owned_context_without_taking_a_reference(fake_ros):
    ctx = context.Ros2Context.acquire()
    with pytest.raises(RuntimeError, match="Existing ROS context installs signal shutdown handlers"):
        context.Ros2Context.acquire(install_signal_handlers=False)
    assert ctx._refcount == 1
    assert fake_ros.alive and "context_shutdown" not in fake_ros.events


def test_pose_opt_out_rejects_external_default_context_without_reinitializing_it(fake_ros):
    fake_ros.alive, fake_ros.handlers = True, 3
    with pytest.raises(RuntimeError, match="Existing ROS context installs signal shutdown handlers"):
        context.Ros2Context.acquire(install_signal_handlers=False)
    assert context.Ros2Context.current() is None
    assert fake_ros.init_calls == [] and fake_ros.events == []
    assert fake_ros.alive


def test_pose_opt_out_can_share_compatible_context_until_its_last_release(fake_ros):
    first = context.Ros2Context.acquire(install_signal_handlers=False)
    second = context.Ros2Context.acquire(install_signal_handlers=False)
    assert first is second
    first.release()
    assert fake_ros.alive
    second.release()
    assert not fake_ros.alive
    assert len(fake_ros.init_calls) == 1


def test_pose_opt_out_rechecks_signal_ownership_when_reusing_context(fake_ros):
    ctx = context.Ros2Context.acquire(install_signal_handlers=False)
    fake_ros.handlers = 3  # Another owner installed ROS signal shutdown later.
    with pytest.raises(RuntimeError, match="signal shutdown handlers"):
        context.Ros2Context.acquire(install_signal_handlers=False)
    assert ctx._refcount == 1


def test_pose_opt_out_rejects_an_already_shutdown_shared_context(fake_ros):
    ctx = context.Ros2Context.acquire(install_signal_handlers=False)
    fake_ros.alive = False
    with pytest.raises(RuntimeError, match="has shut down"):
        context.Ros2Context.acquire(install_signal_handlers=False)
    assert ctx._refcount == 1


def test_guard_restores_handlers_and_propagates_stop_failure():
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with pytest.raises(RuntimeError, match="stop was not confirmed"), PoseCancellation():
        raise RuntimeError("stop was not confirmed")
    assert {sig: signal.getsignal(sig) for sig in previous} == previous


def test_guard_requires_main_thread_without_changing_handlers(monkeypatch):
    from linker_lerobot.scripts import pose_cancellation

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(pose_cancellation.threading, "current_thread", lambda: object())
    with pytest.raises(RuntimeError, match="main thread"), PoseCancellation():
        pytest.fail("non-main-thread guard must not start")
    assert {sig: signal.getsignal(sig) for sig in previous} == previous


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_native_ros_publisher_survives_real_signals_until_cleanup(tmp_path, signum):
    pytest.importorskip("rclpy")
    import os
    import subprocess
    import textwrap

    program = tmp_path / "native_pose_cancel.py"
    program.write_text(
        textwrap.dedent("""\
        import os
        import signal
        import sys
        import time
        import rclpy
        from rclpy.duration import Duration
        from std_msgs.msg import Int32
        from linker_lerobot.ros2.context import Ros2Context
        from linker_lerobot.scripts.pose_cancellation import PoseCancellation, PoseCancelled

        received = []
        with PoseCancellation() as cancelled:
            context = Ros2Context.acquire("pose_signal_cleanup_test", install_signal_handlers=False)
            publisher = context.publisher(Int32, "/linker_test/pose_cleanup")
            subscription = context.node.create_subscription(
                Int32, "/linker_test/pose_cleanup", lambda msg: received.append(msg.data), 10)
            try:
                deadline = time.monotonic() + 3
                while publisher.get_subscription_count() == 0:
                    assert time.monotonic() < deadline, "test subscriber discovery failed"
                    time.sleep(.01)
                os.kill(os.getpid(), int(sys.argv[1]))
                try:
                    cancelled.check()
                except PoseCancelled:
                    assert rclpy.ok(), "ROS closed before the stop handshake"
                    os.kill(os.getpid(), signal.SIGINT)
                    os.kill(os.getpid(), signal.SIGTERM)
                    assert rclpy.ok(), "repeated cancellation closed ROS"
                    publisher.publish(Int32(data=7))
                    assert publisher.wait_for_all_acked(Duration(seconds=1))
                    deadline = time.monotonic() + 3
                    while not received:
                        assert time.monotonic() < deadline, "cleanup message was not received"
                        time.sleep(.01)
                else:
                    raise AssertionError("cancellation was not observed")
                assert received == [7]
            finally:
                context.node.destroy_subscription(subscription)
                context.node.destroy_publisher(publisher)
                context.release()
            assert not rclpy.ok(), "context was not released after cleanup"
        print("cleanup-message-received-before-shutdown")
        """)
    )
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = env.get("LINKER_TEST_ROS_DOMAIN_ID", "89")
    result = subprocess.run(
        [sys.executable, str(program), str(int(signum))],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        start_new_session=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup-message-received-before-shutdown" in result.stdout
