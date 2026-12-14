import math
import os
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from roboteleop_msgs.msg import PicoState
from std_msgs.msg import String


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


class PicoConnectionQuality(Node):
    """Observe Pico ROS output quality without modifying the teleop data path."""

    def __init__(self):
        super().__init__("pico_connection_quality")

        self.declare_parameter("topic", "/pico/state")
        self.declare_parameter("status_topic", "pico/connection_quality")
        self.declare_parameter("duration_s", 120.0)
        self.declare_parameter("report_interval_s", 1.0)
        self.declare_parameter("expected_hz", 100.0)
        self.declare_parameter("warn_gap_ms", 80.0)
        self.declare_parameter("bad_gap_ms", 200.0)
        self.declare_parameter("warn_stale_ms", 150.0)
        self.declare_parameter("bad_stale_ms", 500.0)
        self.declare_parameter("qos_depth", 100)
        self.declare_parameter("output_dir", str(Path.home() / "linker-lerobot" / "pico"))
        self.declare_parameter("run_name", "")
        self.declare_parameter("plot_png", True)

        self.topic = self.get_parameter("topic").value
        self.status_topic = self.get_parameter("status_topic").value
        self.duration_s = max(1.0, _safe_float(self.get_parameter("duration_s").value))
        self.report_interval_s = max(0.1, _safe_float(self.get_parameter("report_interval_s").value))
        self.expected_hz = max(0.0, _safe_float(self.get_parameter("expected_hz").value))
        self.warn_gap_ms = max(0.0, _safe_float(self.get_parameter("warn_gap_ms").value))
        self.bad_gap_ms = max(self.warn_gap_ms, _safe_float(self.get_parameter("bad_gap_ms").value))
        self.warn_stale_ms = max(0.0, _safe_float(self.get_parameter("warn_stale_ms").value))
        self.bad_stale_ms = max(self.warn_stale_ms, _safe_float(self.get_parameter("bad_stale_ms").value))
        qos_depth = max(1, int(self.get_parameter("qos_depth").value))
        self.output_dir = Path(str(self.get_parameter("output_dir").value)).expanduser()
        self.run_name = str(self.get_parameter("run_name").value).strip()
        self.plot_png = bool(self.get_parameter("plot_png").value)

        if not self.run_name:
            self.run_name = datetime.now().strftime("pico_link_%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.start_s = time.monotonic()
        self.finished = False
        self.lock = threading.Lock()

        self.last_ros_rx_s = None
        self.last_header_age_ms = math.nan
        self.total_ros_count = 0
        self.report_rows = []
        self._reset_window()

        self.subscription = self.create_subscription(PicoState, self.topic, self._on_state_msg, qos_depth)
        self.status_pub = None
        if self.status_topic:
            self.status_pub = self.create_publisher(String, self.status_topic, 10)

        self.timer = self.create_timer(self.report_interval_s, self._report)

        self.get_logger().info(
            f"recording topic='{self.topic}' duration={self.duration_s:.1f}s expected_hz={self.expected_hz:.1f} output='{self.run_dir}'"
        )

    def _reset_window(self):
        self.window_start_s = time.monotonic()
        self.ros_window_count = 0
        self.ros_gaps_ms = []
        self.ros_warn_gap_count = 0
        self.ros_bad_gap_count = 0
        self.ros_missed_est = 0

    def _on_state_msg(self, msg):
        now_s = time.monotonic()
        header_age_ms = self._header_age_ms(msg)

        with self.lock:
            self.total_ros_count += 1
            self.ros_window_count += 1
            self.last_header_age_ms = header_age_ms

            if self.last_ros_rx_s is not None:
                gap_ms = (now_s - self.last_ros_rx_s) * 1000.0
                self.ros_gaps_ms.append(gap_ms)
                if gap_ms >= self.warn_gap_ms:
                    self.ros_warn_gap_count += 1
                if gap_ms >= self.bad_gap_ms:
                    self.ros_bad_gap_count += 1
                self.ros_missed_est += self._estimate_missed_frames(gap_ms)
            self.last_ros_rx_s = now_s

    def _estimate_missed_frames(self, gap_ms):
        if self.expected_hz <= 0.0 or math.isnan(gap_ms):
            return 0
        expected_period_ms = 1000.0 / self.expected_hz
        if gap_ms <= expected_period_ms * 1.5:
            return 0
        return max(0, int(round(gap_ms / expected_period_ms)) - 1)

    def _header_age_ms(self, msg):
        stamp = msg.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            return math.nan
        try:
            age_ns = (self.get_clock().now() - Time.from_msg(stamp)).nanoseconds
        except Exception:
            return math.nan
        return max(0.0, age_ns / 1_000_000.0)

    def _percentile(self, values, percentile):
        values = [v for v in values if not math.isnan(v)]
        if not values:
            return math.nan
        ordered = sorted(values)
        index = int(math.ceil(percentile / 100.0 * len(ordered))) - 1
        index = min(max(index, 0), len(ordered) - 1)
        return ordered[index]

    def _report(self):
        now_s = time.monotonic()
        elapsed_s = now_s - self.start_s
        with self.lock:
            row = self._snapshot_locked(now_s)
            self.report_rows.append(row)
            self._reset_window()

        line = self._format_report_line(row)
        if row["status"] == "BAD":
            self.get_logger().error(line)
        elif row["status"] == "WARN":
            self.get_logger().warn(line)
        else:
            self.get_logger().info(line)

        if self.status_pub is not None:
            self.status_pub.publish(String(data=line))

        if elapsed_s >= self.duration_s and not self.finished:
            self.finish()

    def _snapshot_locked(self, now_s):
        window_s = max(1e-6, now_s - self.window_start_s)
        ros_hz = self.ros_window_count / window_s
        ros_stale_ms = math.inf
        if self.last_ros_rx_s is not None:
            ros_stale_ms = max(0.0, (now_s - self.last_ros_rx_s) * 1000.0)

        gap_avg_ms = statistics.fmean(self.ros_gaps_ms) if self.ros_gaps_ms else math.nan
        gap_max_ms = max(self.ros_gaps_ms) if self.ros_gaps_ms else math.nan
        gap_p95_ms = self._percentile(self.ros_gaps_ms, 95.0)

        status = self._status(ros_hz, ros_stale_ms, gap_p95_ms)
        return {
            "elapsed_s": now_s - self.start_s,
            "status": status,
            "ros_hz": ros_hz,
            "ros_stale_ms": ros_stale_ms,
            "ros_gap_avg_ms": gap_avg_ms,
            "ros_gap_p95_ms": gap_p95_ms,
            "ros_gap_max_ms": gap_max_ms,
            "ros_warn_gaps": self.ros_warn_gap_count,
            "ros_bad_gaps": self.ros_bad_gap_count,
            "ros_missed_est": self.ros_missed_est,
            "ros_header_age_ms": self.last_header_age_ms,
            "total_ros_frames": self.total_ros_count,
        }

    def _status(self, hz, stale_ms, p95_gap_ms):
        if self.last_ros_rx_s is None:
            return "BAD"
        if stale_ms >= self.bad_stale_ms:
            return "BAD"
        if not math.isnan(p95_gap_ms) and p95_gap_ms >= self.bad_gap_ms:
            return "BAD"
        if self.expected_hz > 0.0 and hz < self.expected_hz * 0.5:
            return "BAD"
        if stale_ms >= self.warn_stale_ms:
            return "WARN"
        if not math.isnan(p95_gap_ms) and p95_gap_ms >= self.warn_gap_ms:
            return "WARN"
        if self.expected_hz > 0.0 and hz < self.expected_hz * 0.8:
            return "WARN"
        return "OK"

    def _format_report_line(self, row):
        return (
            "pico_link status={} t={:.1f}s hz={:.1f} stale={} gap_avg={} "
            "gap_p95={} gap_max={} warn_gaps={:d} bad_gaps={:d} missed_est={:d} total_ros={:d}"
        ).format(
            row["status"],
            row["elapsed_s"],
            row["ros_hz"],
            self._fmt_ms(row["ros_stale_ms"]),
            self._fmt_ms(row["ros_gap_avg_ms"]),
            self._fmt_ms(row["ros_gap_p95_ms"]),
            self._fmt_ms(row["ros_gap_max_ms"]),
            row["ros_warn_gaps"],
            row["ros_bad_gaps"],
            row["ros_missed_est"],
            row["total_ros_frames"],
        )

    def _fmt_ms(self, value):
        if math.isinf(value):
            return "inf"
        if math.isnan(value):
            return "nan"
        return f"{value:.1f}ms"

    def finish(self):
        if self.finished:
            return
        self.finished = True
        try:
            self.timer.cancel()
        except Exception:
            pass
        self.get_logger().info(f"recording complete, writing results to {self.run_dir}")
        if self.plot_png:
            self._write_plot()

    def _write_plot(self):
        try:
            os.environ.setdefault("MPLCONFIGDIR", str(self.run_dir / ".matplotlib"))
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            self.get_logger().warn(f"matplotlib unavailable, skip plot: {exc}")
            return

        if not self.report_rows:
            return

        t = [row["elapsed_s"] * 1000.0 for row in self.report_rows]

        fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
        fig.suptitle(self.run_name)

        axes[0].plot(t, [row["ros_stale_ms"] for row in self.report_rows], label="ros stale")
        axes[0].plot(
            t,
            [row["ros_header_age_ms"] for row in self.report_rows],
            label="header age",
        )
        axes[0].axhline(self.warn_stale_ms, color="orange", linestyle=":", label="warn")
        axes[0].axhline(self.bad_stale_ms, color="red", linestyle="--", label="bad")
        axes[0].set_ylabel("staleness ms")
        axes[0].legend(loc="best")
        axes[0].grid(True)

        axes[1].plot(t, [row["ros_hz"] for row in self.report_rows], label="ROS topic hz")
        if self.expected_hz > 0:
            axes[1].axhline(self.expected_hz, color="gray", linestyle="--", label="expected")
            axes[1].axhline(self.expected_hz * 0.8, color="orange", linestyle=":", label="warn")
        axes[1].set_ylabel("Hz")
        axes[1].legend(loc="best")
        axes[1].grid(True)

        axes[2].plot(t, [row["ros_gap_p95_ms"] for row in self.report_rows], label="gap p95")
        axes[2].plot(t, [row["ros_gap_max_ms"] for row in self.report_rows], label="gap max")
        axes[2].axhline(self.warn_gap_ms, color="orange", linestyle=":", label="warn")
        axes[2].axhline(self.bad_gap_ms, color="red", linestyle="--", label="bad")
        axes[2].set_ylabel("ROS gap ms")
        axes[2].legend(loc="best")
        axes[2].grid(True)

        axes[3].plot(t, [row["ros_missed_est"] for row in self.report_rows], label="missed est")
        axes[3].plot(t, [row["ros_warn_gaps"] for row in self.report_rows], label="warn gaps")
        axes[3].plot(t, [row["ros_bad_gaps"] for row in self.report_rows], label="bad gaps")
        axes[3].set_ylabel("count / window")
        axes[3].set_xlabel("Elapsed ms")
        axes[3].legend(loc="best")
        axes[3].grid(True)

        fig.tight_layout()
        plot_path = self.run_dir / f"{self.run_name}.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        self.get_logger().info(f"plot: {plot_path}")


def main(args=None):
    rclpy.init(args=args)
    node = PicoConnectionQuality()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        if not node.finished:
            node.finish()
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
