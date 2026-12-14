"""Process-wide rclpy context shared by every ROS 2 backend, camera and teleoperator.

lerobot instantiates robots, cameras and teleoperators independently; each of them may
need ROS 2. Creating one ``rclpy.Node`` per device would multiply executors and
discovery traffic, so all devices share this singleton: one node, one background
``MultiThreadedExecutor`` pool, refcounted acquire/release. The pool defaults to 4
threads so that service responses (e.g. arm target validation) keep being serviced
while a callback or a slow client-side deserialization holds another thread.

Usage::

    ctx = Ros2Context.acquire()  # starts rclpy + executor on first call
    sub = ctx.subscribe(JointState, "/joint_states", cache)  # fills a LatestCache
    pub = ctx.node.create_publisher(JointState, "/linker/joint_commands", 10)
    ...
    ctx.release()  # shuts rclpy down when the last user leaves

rclpy is imported lazily so the rest of ``linker_lerobot`` stays importable in
environments without ROS 2 (unit tests, dataset tooling).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from itertools import pairwise
from typing import Any

from linker_lerobot import diagnostics as diag
from linker_lerobot.ros2.latest_cache import LatestCache

logger = logging.getLogger(__name__)


def ros2_available() -> bool:
    try:
        import rclpy  # noqa: F401
    except ImportError:
        return False
    return True


def _require_rclpy():
    try:
        import rclpy
    except ImportError as exc:  # pragma: no cover - depends on host
        raise RuntimeError(
            "rclpy is not importable. Source ROS 2 (e.g. `source /opt/ros/jazzy/setup.bash`) "
            "and activate the project's Conda environment with `source scripts/activate_linker.sh`."
        ) from exc
    return rclpy


def stamp_to_ns(stamp: Any) -> int | None:
    """Convert a ``builtin_interfaces/Time`` to integer nanoseconds (None when zero/missing)."""
    try:
        ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    except AttributeError:
        return None
    return ns if ns > 0 else None


class Ros2Context:
    """Refcounted singleton owning the shared node and executor thread."""

    _instance: Ros2Context | None = None
    _class_lock = threading.Lock()

    def __init__(
        self, node_name: str, executor_threads: int, *, install_signal_handlers: bool = True
    ) -> None:
        rclpy = _require_rclpy()
        from rclpy.executors import MultiThreadedExecutor

        try:
            from rclpy import callback_groups
        except ImportError:  # minimal rclpy stubs used by offline tests
            callback_groups = None
        reentrant_group = getattr(callback_groups, "ReentrantCallbackGroup", None)

        if not rclpy.ok():
            if install_signal_handlers:
                rclpy.init(args=None)
            else:
                from rclpy.signals import SignalHandlerOptions

                # The standalone pose CLI owns cooperative cancellation. Keep
                # ROS alive until its action cancellation/hold cleanup finishes.
                rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        if not install_signal_handlers:
            self._require_manual_signal_lifecycle()
        self._rclpy = rclpy
        self.node = rclpy.create_node(node_name)
        self._executor = MultiThreadedExecutor(num_threads=executor_threads)
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, name="linker-ros2-executor", daemon=True)
        self._stop = threading.Event()
        self._refcount = 0
        self._subscriptions: dict[int, tuple[LatestCache, Any]] = {}
        self._transform_workers = {}
        # Cameras connect concurrently; rclpy node entity creation is not thread-safe,
        # so registration is serialized while discovery/first-frame waits stay parallel.
        self._subscribe_lock = threading.Lock()
        # Executor liveness heartbeat. A late service response is indistinguishable
        # from a stalled executor in the fault snapshot unless something in the pool
        # keeps stamping time; 10 ms is short enough to see a 100 ms stall.
        # Readers iterate in Python bytecode; the lock keeps the timer's appends
        # from mutating a deque mid-iteration and keeps the three rows aligned.
        self._heartbeat_lock = threading.Lock()
        self._heartbeat_ns = deque(maxlen=256)
        self._heartbeat_cpu_ns = deque(maxlen=256)
        self._heartbeat_sched = deque(maxlen=256)
        self._heartbeat_ns.append(time.monotonic_ns())
        self._heartbeat_cpu_ns.append(time.process_time_ns())
        self._heartbeat_sched.append(self._proc_schedstat())
        create_timer = getattr(self.node, "create_timer", None)
        self._heartbeat_timer = (
            create_timer(
                0.01,
                self._heartbeat,
                **({"callback_group": reentrant_group()} if reentrant_group else {}),
            )
            if callable(create_timer) and reentrant_group
            else None
        )
        self._thread.start()
        logger.info("Ros2Context started node=%s domain=%s", node_name, os.environ.get("ROS_DOMAIN_ID", "0"))

    # ------------------------------------------------------------------ lifecycle
    def _heartbeat(self) -> None:
        sched = self._proc_schedstat()
        with self._heartbeat_lock:
            self._heartbeat_ns.append(time.monotonic_ns())
            self._heartbeat_cpu_ns.append(time.process_time_ns())
            self._heartbeat_sched.append(sched)

    def _heartbeat_rows(self, *columns):
        with self._heartbeat_lock:
            return [list(column) for column in columns]

    @staticmethod
    def _proc_schedstat():
        """(on-CPU ns, runqueue-wait ns) for the whole process; None when unavailable."""
        try:
            with open("/proc/self/schedstat", "rb") as handle:
                fields = handle.read().split()
            return int(fields[0]), int(fields[1])
        except (OSError, IndexError, ValueError):
            return None

    @staticmethod
    def _max_gap_window(stamps, window_s):
        now = time.monotonic_ns()
        floor = now - int(window_s * 1e9)
        rows = [row for row in stamps if row[0] >= floor] or list(stamps[-1:])
        if not rows:
            return None
        gaps = [(b[0] - a[0], a, b) for a, b in pairwise(rows)]
        if not gaps:
            return None
        return max(gaps, key=lambda item: item[0])

    def executor_gap_ms(self, window_s: float = 0.5) -> float:
        """Longest gap between executor heartbeat callbacks over the last ``window_s``.

        A value near the timer period means the pool kept running; a value near a
        service timeout proves the callback pool itself stalled. The ongoing interval
        since the newest heartbeat counts too: a freeze still in progress has no
        completed gap yet.
        """
        (heartbeat_ns,) = self._heartbeat_rows(self._heartbeat_ns)
        if not heartbeat_ns:
            return 0.0
        now = time.monotonic_ns()
        floor = now - int(window_s * 1e9)
        stamps = [ns for ns in heartbeat_ns if ns >= floor]
        gaps = [b - a for a, b in pairwise(stamps)]
        gaps.append(now - heartbeat_ns[-1])
        return max(gaps) / 1e6

    def executor_stalled_ms(self, window_s: float = 0.5, floor_ms: float = 25.0) -> float:
        """Cumulative heartbeat gaps above the timer's normal jitter.

        The 100 ms guards measure a *chain*, which can accumulate several shorter
        freezes; looking only at the single longest gap misses exactly that case.
        """
        (heartbeat_ns,) = self._heartbeat_rows(self._heartbeat_ns)
        now = time.monotonic_ns()
        if not heartbeat_ns:
            return 0.0
        floor = now - int(window_s * 1e9)
        stamps = [ns for ns in heartbeat_ns if ns >= floor]
        gaps = [b - a for a, b in pairwise(stamps)]
        gaps.append(now - heartbeat_ns[-1])
        threshold = int(floor_ms * 1e6)
        return sum(gap for gap in gaps if gap >= threshold) / 1e6

    def executor_cpu_gap_ms(self, window_s: float = 0.5) -> float:
        """Process CPU time consumed during the longest heartbeat wall gap.

        Zero CPU alongside a long wall gap means the whole process was not being
        scheduled (or every thread was blocked in IO); CPU time comparable to the
        gap means the process was running and another thread held the GIL.
        """
        ns_col, cpu_col = self._heartbeat_rows(self._heartbeat_ns, self._heartbeat_cpu_ns)
        window = self._max_gap_window(list(zip(ns_col, cpu_col, strict=False)), window_s)
        if window is None:
            return 0.0
        _, start, end = window
        return max(0, end[1] - start[1]) / 1e6

    def executor_sched_wait_ms(self, window_s: float = 0.5) -> float:
        """Runqueue wait accrued during the longest heartbeat wall gap.

        Nonzero means the kernel had the process runnable but off-CPU (external
        CPU pressure); ~zero with ~zero CPU means a thread blocked while holding
        the GIL inside a C call.
        """
        ns_col, sched_col = self._heartbeat_rows(self._heartbeat_ns, self._heartbeat_sched)
        window = self._max_gap_window(list(zip(ns_col, sched_col, strict=False)), window_s)
        if window is None:
            return 0.0
        _, start, end = window
        if start[1] is None or end[1] is None:
            return 0.0
        return max(0, end[1][1] - start[1][1]) / 1e6

    @staticmethod
    def _require_manual_signal_lifecycle() -> None:
        from rclpy.signals import SignalHandlerOptions, get_current_signal_handlers_options

        if get_current_signal_handlers_options() != SignalHandlerOptions.NO:
            raise RuntimeError(
                "Existing ROS context installs signal shutdown handlers; "
                "cooperative pose cancellation requires a context initialized without them"
            )

    @classmethod
    def acquire(
        cls,
        node_name: str = "linker_lerobot",
        executor_threads: int = 4,
        *,
        install_signal_handlers: bool = True,
    ) -> Ros2Context:
        """Share the node; opt out of ROS signal shutdown only with a compatible context.

        The opt-out caller must handle process signals and finish stopping its
        devices before release. Existing signal handlers are never removed here.
        """
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = (
                    cls(node_name, executor_threads)
                    if install_signal_handlers
                    else cls(node_name, executor_threads, install_signal_handlers=False)
                )
            elif not install_signal_handlers:
                if not cls._instance._rclpy.ok():
                    raise RuntimeError(
                        "Existing ROS context has shut down; cannot preserve pose cancellation"
                    )
                cls._instance._require_manual_signal_lifecycle()
            cls._instance._refcount += 1
            return cls._instance

    @classmethod
    def current(cls) -> Ros2Context | None:
        return cls._instance

    def release(self) -> None:
        with self._class_lock:
            if type(self)._instance is not self or self._refcount <= 0:
                logger.warning("Ros2Context.release() called on an already-released context; ignoring")
                return
            self._refcount -= 1
            if self._refcount > 0:
                return
            self._shutdown()
            type(self)._instance = None

    def _shutdown(self) -> None:
        self._stop.set()
        try:
            if self._heartbeat_timer is not None:
                self._heartbeat_timer.cancel()
        except Exception:  # pragma: no cover - best effort
            logger.debug("heartbeat timer cancel raised", exc_info=True)
        for worker in list(self._transform_workers.values()):
            worker.close()
        self._transform_workers.clear()
        isolated_nodes = getattr(self, "_isolated", {})
        for entry in list(isolated_nodes.values()):
            self._stop_isolated(entry)
        isolated_nodes.clear()
        try:
            self._executor.shutdown(timeout_sec=1.0)
        except Exception:  # pragma: no cover - best effort
            logger.debug("executor shutdown raised", exc_info=True)
        self._thread.join(timeout=2.0)
        try:
            self.node.destroy_node()
        finally:
            if self._rclpy.ok():
                self._rclpy.shutdown()
        logger.info("Ros2Context stopped")

    def _spin(self) -> None:
        while not self._stop.is_set() and self._rclpy.ok():
            try:
                self._executor.spin_once(timeout_sec=0.1)
                # Yield the GIL so ready workers can run, without imposing a
                # fixed per-callback delay. Dual-arm readers and the recorder
                # exceed 2,000 callbacks/s; a 0.5ms wait drops joint messages
                # before per-device filtering and can falsely stale one side.
                time.sleep(0)
            except Exception:  # pragma: no cover - keep the executor alive
                logger.exception("rclpy executor error")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def sensor_qos():
        from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

        # BEST_EFFORT subscriptions are compatible with both RELIABLE and BEST_EFFORT publishers.
        return QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

    @staticmethod
    def latched_qos():
        from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

        return QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

    def image_qos(self, topic: str, reliability: str = "auto", depth: int = 1):
        """Match image reliability to discovered publishers, keeping the queue bounded.

        Large raw images can lose entire frames when a BEST_EFFORT subscriber drops
        a fragment. Request RELIABLE when every publisher offers it; BEST_EFFORT
        remains necessary for cameras that only offer sensor-data QoS.
        """
        from rclpy.qos import QoSProfile, QoSReliabilityPolicy

        if reliability not in ("auto", "reliable", "best_effort"):
            raise ValueError(f"Invalid image QoS reliability: {reliability!r}")
        if reliability == "auto":
            publishers = self.node.get_publishers_info_by_topic(topic)
            reliability = (
                "reliable"
                if publishers
                and all(p.qos_profile.reliability == QoSReliabilityPolicy.RELIABLE for p in publishers)
                else "best_effort"
            )
        return QoSProfile(
            depth=depth,
            reliability=(
                QoSReliabilityPolicy.RELIABLE
                if reliability == "reliable"
                else QoSReliabilityPolicy.BEST_EFFORT
            ),
        )

    def subscribe(
        self,
        msg_type: type,
        topic: str,
        cache: LatestCache | None = None,
        transform: Callable[[Any], Any] | None = None,
        qos: Any | None = None,
        message_filter: Callable[[Any], bool] | None = None,
        transform_worker: bool = False,
    ) -> LatestCache:
        """Store accepted (optionally transformed) messages in ``cache``.

        ``message_filter`` runs on the raw message before transformation. Rejected
        messages leave the cached value, sequence and reception timestamps unchanged.
        """
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

        cache = cache if cache is not None else LatestCache(topic)

        def failed(packet, exc):
            diag.emit(
                "sensor_error",
                topic=topic,
                receive_monotonic_ns=int(packet[2] * 1e9),
                error=f"{type(exc).__name__}: {exc}",
            )

        def deliver(packet, value, started, completed, replaced=0):
            msg, received_ns, received_monotonic = packet
            header = getattr(msg, "header", None)
            sample = cache.put(
                value,
                stamp_to_ns(header.stamp) if header is not None else None,
                received_ns=received_ns,
                received_monotonic=received_monotonic,
            )
            if diag.enabled():
                diag.emit(
                    "sensor_receive",
                    topic=topic,
                    sample=sample.metadata(topic),
                    timing_ms={
                        "transform_ms": (completed - started) * 1000,
                        "transform_queue_ms": (started - received_monotonic) * 1000,
                        "cache_update_ms": (time.monotonic() - completed) * 1000,
                    },
                    transform_pending_replaced=replaced,
                    message_type=msg_type.__name__,
                )

        worker = None
        if transform_worker:
            from linker_lerobot.ros2.latest_transform import LatestTransform

            if transform is None:
                raise ValueError("transform_worker requires a transform")
            worker = LatestTransform(
                lambda packet: transform(packet[0]), deliver, failed, name=f"linker-decode:{topic}"
            )

        def accept(msg: Any, received_ns: int, received_monotonic: float) -> None:
            packet = msg, received_ns, received_monotonic
            if worker is not None:
                worker.submit(packet)
                return
            try:
                value = transform(msg) if transform is not None else msg
            except Exception as exc:
                failed(packet, exc)
                raise
            deliver(packet, value, received_monotonic, time.monotonic())

        if getattr(self, "_subscribe_lock", None) is None:
            # Offline tests build the context with __new__; production always has
            # these from __init__.
            self._subscribe_lock = threading.Lock()
        workers = getattr(self, "_transform_workers", None)
        if workers is None:
            workers = self._transform_workers = {}
        if message_filter is not None and transform is None and qos is None:
            # Arm and hand groups filter one shared JointState topic. Separate
            # subscriptions are scheduled independently, so one group's cache can
            # fall 100 ms behind its siblings on the same stream; one subscription
            # refreshes every group from the same message.
            with self._subscribe_lock:
                self._add_fanout_route(msg_type, topic, cache, message_filter, accept)
            return cache

        def _cb(msg: Any) -> None:
            received_ns, received_monotonic = time.time_ns(), time.monotonic()
            if message_filter is not None and not message_filter(msg):
                return
            accept(msg, received_ns, received_monotonic)

        with self._subscribe_lock:
            if worker is not None:
                workers[id(cache)] = worker
            try:
                sub = self.node.create_subscription(
                    msg_type,
                    topic,
                    _cb,
                    qos if qos is not None else self.sensor_qos(),
                    # Serialize each topic, but allow independent sensors to make progress.
                    callback_group=MutuallyExclusiveCallbackGroup(),
                )
            except Exception:
                if worker is not None:
                    workers.pop(id(cache), None)
                    worker.close()
                raise
            self._subscriptions[id(cache)] = (cache, sub)
        return cache

    def unsubscribe(self, cache: LatestCache | None) -> None:
        """Destroy the ROS subscription associated with ``cache``.

        Backends own their caches and must call this before releasing the shared
        context. Keeping the mapping here prevents stale callbacks from
        accumulating across reconnects.
        """
        if cache is None:
            return
        lock = getattr(self, "_subscribe_lock", None) or threading.Lock()
        with lock:
            for key, (routes, subscription) in list(getattr(self, "_fanouts", {}).items()):
                if routes.pop(id(cache), None) is None:
                    continue
                if not routes:
                    del self._fanouts[key]
                    try:
                        self.node.destroy_subscription(subscription)
                    except Exception:  # pragma: no cover - best effort during teardown
                        logger.debug("destroy ROS subscription failed", exc_info=True)
                return
        worker = getattr(self, "_transform_workers", {}).pop(id(cache), None)
        if worker is not None:
            worker.close()
        entry = self._subscriptions.pop(id(cache), None)
        if entry is None:
            return
        _, subscription = entry
        try:
            self.node.destroy_subscription(subscription)
        except Exception:  # pragma: no cover - best effort during teardown
            logger.debug("destroy ROS subscription failed", exc_info=True)

    def _add_fanout_route(self, msg_type, topic, cache, message_filter, accept) -> None:
        """Route one shared subscription to every filtered cache on ``topic``."""
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

        fanouts = getattr(self, "_fanouts", None)
        if fanouts is None:
            fanouts = self._fanouts = {}
        key = (msg_type, topic)
        entry = fanouts.get(key)
        if entry is not None:
            entry[0][id(cache)] = (message_filter, accept)
            return
        routes = {id(cache): (message_filter, accept)}

        def _cb(msg: Any) -> None:
            received_ns, received_monotonic = time.time_ns(), time.monotonic()
            for route_filter, route_accept in list(routes.values()):
                if route_filter(msg):
                    route_accept(msg, received_ns, received_monotonic)

        subscription = self.node.create_subscription(
            msg_type,
            topic,
            _cb,
            self.sensor_qos(),
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        fanouts[key] = (routes, subscription)

    def publisher(self, msg_type: type, topic: str, latched: bool = False, depth: int = 10) -> Any:
        qos = self.latched_qos() if latched else depth
        return self.node.create_publisher(msg_type, topic, qos)

    def add_node(self, node, *, isolated: bool = False) -> None:
        """Spin an additional rclpy node (e.g. the MCAP recorder).

        ``isolated`` gives the node its own single-threaded executor so a high-rate
        subscriber cannot occupy the shared pool that serves policy sensors. The
        recorder's callbacks share the node's default mutually exclusive group, so
        one thread is all it ever used.
        """
        if not isolated:
            self._executor.add_node(node)
            return
        from rclpy.executors import SingleThreadedExecutor

        executor = SingleThreadedExecutor()
        executor.add_node(node)
        stop = threading.Event()
        thread = threading.Thread(
            target=self._spin_isolated,
            args=(executor, stop),
            name=f"linker-ros2-executor:{node.get_name()}",
            daemon=True,
        )
        isolated_nodes = getattr(self, "_isolated", None)
        if isolated_nodes is None:
            isolated_nodes = self._isolated = {}
        isolated_nodes[id(node)] = (executor, stop, thread)
        thread.start()

    def _spin_isolated(self, executor, stop) -> None:
        while not stop.is_set() and not self._stop.is_set() and self._rclpy.ok():
            try:
                executor.spin_once(timeout_sec=0.1)
                time.sleep(0)
            except Exception:  # pragma: no cover - keep the executor alive
                logger.exception("isolated rclpy executor error")

    def _stop_isolated(self, entry) -> None:
        executor, stop, thread = entry
        stop.set()
        thread.join(timeout=2.0)
        try:
            executor.shutdown(timeout_sec=1.0)
        except Exception:  # pragma: no cover - best effort
            logger.debug("isolated executor shutdown raised", exc_info=True)

    def remove_node(self, node) -> None:
        entry = getattr(self, "_isolated", {}).pop(id(node), None)
        if entry is not None:
            self._stop_isolated(entry)
            return
        try:
            self._executor.remove_node(node)
        except Exception:  # pragma: no cover
            logger.debug("remove_node failed", exc_info=True)

    def topics(self) -> dict[str, list[str]]:
        """Currently discovered topics -> message types."""
        return dict(self.node.get_topic_names_and_types())

    def now_msg(self):
        return self.node.get_clock().now().to_msg()
