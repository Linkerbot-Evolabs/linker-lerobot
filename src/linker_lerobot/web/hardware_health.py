"""Read-only host, build and ROS diagnostics. Never instantiate hardware backends."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _tail(path: Path, limit=5000) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - limit))
            return stream.read(limit).decode(errors="replace")
    except OSError:
        return ""


def _links() -> list[dict]:
    result = subprocess.run(
        ["ip", "-json", "-details", "-statistics", "link", "show"],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )
    return json.loads(result.stdout)


def aggregate_status(rows):
    statuses = {row.get("status", "unknown") for row in rows}
    return next((s for s in ("error", "warn", "unknown", "ok") if s in statuses), "unknown")


def can_report() -> dict:
    """Observe kernel counters twice; do not open a CAN socket or transmit a query."""
    try:
        first = {item["ifindex"]: item for item in _links()}
        start = time.monotonic()
        time.sleep(0.25)
        latest = _links()
        elapsed = time.monotonic() - start
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"status": "unknown", "interfaces": [], "error": str(exc)}
    rows = []
    for item in latest:
        link = item.get("linkinfo", {})
        kind = link.get("info_kind")
        if kind not in {"can", "vcan"} and item.get("link_type") != "can":
            continue
        info, stats = link.get("info_data", {}), item.get("stats64", item.get("stats", {}))
        old = first.get(item["ifindex"], {})
        old_stats = old.get("stats64", old.get("stats", {}))
        rx, tx = stats.get("rx", {}), stats.get("tx", {})
        up = "UP" in item.get("flags", [])
        state = info.get("state", "UNKNOWN")
        status = (
            "error"
            if not up or state in {"BUS-OFF", "STOPPED"}
            else "warn"
            if state in {"ERROR-PASSIVE", "ERROR-WARNING"}
            else "ok"
            if state == "ERROR-ACTIVE"
            else "unknown"
        )
        if kind == "vcan":
            status = "unknown"
        deltas = {}
        for direction, counters in [("rx", rx), ("tx", tx)]:
            before = old_stats.get(direction, {}).get("packets")
            after = counters.get("packets")
            deltas[direction] = (
                after - before if before is not None and after is not None and after >= before else None
            )
        driver = Path("/sys/class/net") / item["ifname"] / "device/driver"
        rows.append(
            {
                "name": item["ifname"],
                "kind": kind or "can",
                "status": status,
                "up": up,
                "operstate": item.get("operstate"),
                "can_state": state,
                "bitrate": info.get("bittiming", {}).get("bitrate"),
                "driver": driver.resolve().name
                if driver.exists()
                else info.get("bittiming_const", {}).get("name"),
                "device": item.get("parentdev"),
                "rx": rx,
                "tx": tx,
                "delta": deltas,
                "sample_seconds": round(elapsed, 3),
                "bus_errors": info.get("berr_counter", {}),
                "events": link.get("info_xstats", {}),
                "message": "虚拟 CAN，不能证明真实硬件在线"
                if kind == "vcan"
                else "接口未启用"
                if not up
                else "接口已启用，CAN 控制器状态未确认"
                if status == "unknown"
                else "CAN 总线异常"
                if status != "ok"
                else "采样窗口内收到新帧；需结合对应手部反馈判断"
                if (deltas["rx"] or 0) > 0
                else "接口已启用，本次采样未见新接收帧",
            }
        )
    return {"status": aggregate_status(rows), "interfaces": rows, "error": None}


def package_report(package: str, workspace: Path | None = None, executable: str | None = None) -> dict:
    prefixes = [Path(p) for p in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep) if p]

    def indexed(prefix):
        return (prefix / "share/ament_index/resource_index/packages" / package).is_file()

    loaded = next((p for p in prefixes if indexed(p)), None)
    candidates = [workspace / "install" / package, workspace / "install"] if workspace else []
    workspace_install = next((p for p in candidates if indexed(p)), None)
    installed = workspace_install or loaded
    xml = installed / "share" / package / "package.xml" if installed else None
    version = None
    manifest_valid = False
    try:
        if xml and xml.is_file():
            manifest = ET.fromstring(xml.read_text())
            version = manifest.findtext("version")
            manifest_valid = manifest.tag == "package" and manifest.findtext("name") == package
    except (OSError, ET.ParseError):
        pass
    program = installed / "lib" / package / executable if installed and executable else None
    artifact_ready = bool(
        installed and manifest_valid and (not executable or program.is_file() and os.access(program, os.X_OK))
    )
    marker = workspace / "build" / package / "colcon_build.rc" if workspace else None
    result, built_at = None, None
    if marker and marker.is_file():
        try:
            result = int(marker.read_text().strip())
            built_at = marker.stat().st_mtime
        except (OSError, ValueError):
            pass
    log = workspace / "log/latest_build" / package / "stderr.log" if workspace else None
    status = "error" if result not in (None, 0) else "ok" if artifact_ready else "warn"
    message = (
        "最近编译失败，旧产物可能仍在"
        if result not in (None, 0)
        else "最近编译成功，安装产物就绪"
        if artifact_ready and result == 0
        else "安装产物就绪，未找到本机编译记录"
        if artifact_ready
        else "未找到完整安装产物"
    )
    if workspace and not workspace_install and loaded and result in (None, 0):
        status, message = "warn", "指定工作空间未安装此包，发现了其他安装位置"
    environment_matches = bool(installed and loaded and installed.resolve() == loaded.resolve())
    source_newer = False
    if workspace and built_at:
        source = workspace / "src"
        candidates = [source / package]
        if not candidates[0].exists() and source.exists():
            candidates = [
                p.parent
                for p in source.glob("*/package.xml")
                if f"<name>{package}</name>" in p.read_text(errors="replace")
            ]
        source_newer = any(
            p.stat().st_mtime > built_at
            for folder in candidates
            if folder.exists()
            for p in folder.rglob("*")
            if p.is_file()
            and not any(part in {".git", "__pycache__", "build", "install", "log"} for part in p.parts)
        )
    if status != "error" and artifact_ready and not environment_matches:
        status, message = "warn", message + "；当前环境未加载对应安装位置"
    if status != "error" and source_newer:
        status, message = "warn", message + "；源码晚于最近编译记录，需要重新编译"
    return {
        "source_newer_than_build": source_newer,
        "package": package,
        "status": status,
        "workspace": str(workspace) if workspace else None,
        "prefix": str(installed) if installed else None,
        "loaded_prefix": str(loaded) if loaded else None,
        "environment_matches": bool(installed and loaded and installed.resolve() == loaded.resolve()),
        "version": version,
        "artifacts_ready": artifact_ready,
        "executable": str(program) if program else None,
        "build_exit_code": result,
        "built_at": built_at,
        "build_log": str(log) if log and log.is_file() else None,
        "build_log_tail": _tail(log) if log else "",
        "message": message,
    }


_IMPORT_CACHE: dict = {}
_IMPORT_LOCK = threading.Lock()
_MODULES = {
    "rclpy": None,
    "cv2": None,
    "mcap_ros2": None,
    "hand_force_msg.msg": "HandForce",
    "hand_gesture_primitives": None,
}


def import_report(name: str, symbol: str | None) -> dict:
    # These are fixed library/message modules. Never import an SDK entry point or run a driver.
    code = """
import importlib, json, sys
m = importlib.import_module(sys.argv[1])
if sys.argv[2]:
    from rclpy.type_support import check_for_type_support
    check_for_type_support(getattr(m, sys.argv[2]))
print(json.dumps({'path': getattr(m, '__file__', ''), 'version': getattr(m, '__version__', '')}))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, name, symbol or ""], capture_output=True, text=True, timeout=5
        )
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout)[-1500:])
        details = json.loads(result.stdout.strip().splitlines()[-1])
        return {"module": name, "status": "ok", "message": "导入与消息类型支持通过", **details}
    except (OSError, ValueError, IndexError, RuntimeError, subprocess.SubprocessError) as exc:
        return {"module": name, "status": "error", "message": str(exc)[-1500:]}


def software_report(sdk_workspace: Path, robot_workspace: Path, devices=None) -> dict:
    modules_needed = {"rclpy": None, "mcap_ros2": None}
    if any(d["kind"] == "camera" for d in devices or []):
        modules_needed["cv2"] = None
    if any(d["kind"] == "hand" for d in devices or []):
        modules_needed["hand_gesture_primitives"] = None
    if any(d["backend"] == "linkerhand_cb" for d in devices or []):
        modules_needed["hand_force_msg.msg"] = "HandForce"
    with _IMPORT_LOCK:
        key = (
            sys.executable,
            os.environ.get("PYTHONPATH", ""),
            os.environ.get("AMENT_PREFIX_PATH", ""),
            tuple(modules_needed),
        )
        entry = _IMPORT_CACHE.get(key)
        if not entry or time.monotonic() - entry[0] > 30:
            with ThreadPoolExecutor(max_workers=3) as pool:
                modules = list(pool.map(lambda item: import_report(*item), modules_needed.items()))
            entry = (time.monotonic(), time.time(), modules)
            _IMPORT_CACHE[key] = entry
    return {
        "modules": entry[2],
        "modules_checked_at": entry[1],
        "drivers": driver_reports(devices or [], sdk_workspace, robot_workspace),
    }


def driver_reports(devices, sdk_workspace, robot_workspace):
    checks = {}
    for device in devices:
        backend = device["backend"]
        if backend == "linkerhand_cb":
            checks["linker_hand_ros2_sdk"] = (sdk_workspace, "linker_hand_sdk")
        elif device["kind"] == "camera" and backend == "ros2_image":
            package = device.get("driver_package")
            if package:
                checks[package] = (None, "usb_cam_node_exe" if package == "usb_cam" else None)
        elif backend in {"ros2_control_forward", "ros2_joint_trajectory", "ros2_pico_servo"}:
            checks["controller_manager"] = (None, None)
    if any(d["backend"] == "ros2_pico_servo" for d in devices):
        checks["linker_pico_servo"] = (robot_workspace, None)
    if any(d["backend"] == "linkerhand_cb" for d in devices):
        checks["hand_force_msg"] = (robot_workspace, None)
    if any(d["kind"] == "hand" for d in devices):
        checks["hand_gesture_primitives_msgs"] = (robot_workspace, None)
    reports = [
        package_report(name, workspace, executable) for name, (workspace, executable) in checks.items()
    ]
    for device in devices:
        if (
            device["kind"] == "camera"
            and device["backend"] == "ros2_image"
            and not device.get("driver_package")
        ):
            reports.append(
                {
                    "package": f"camera:{device['name']}",
                    "status": "unknown",
                    "message": "ROS graph 不包含驱动包名；请在相机配置填写 driver_package",
                    "environment_matches": False,
                }
            )
        if device["backend"] == "intelrealsense":
            reports.append(
                {
                    "package": "pyrealsense2",
                    **import_report("pyrealsense2", None),
                    "environment_matches": True,
                }
            )
    return reports


def _node_parameters(ctx, node_name: str) -> dict:
    from rcl_interfaces.srv import GetParameters
    from rclpy.parameter import parameter_value_to_python

    client = ctx.node.create_client(GetParameters, node_name.rstrip("/") + "/get_parameters")
    future = None
    try:
        if not client.wait_for_service(timeout_sec=0.15):
            return {"node": node_name, "values": {}, "error": "驱动未提供参数查询服务"}
        names = ["can", "hand_type", "hand_joint", "is_touch"]
        future = client.call_async(GetParameters.Request(names=names))
        deadline = time.monotonic() + 0.8
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            raise TimeoutError("驱动参数查询超时")
        values = {
            key: parameter_value_to_python(value)
            for key, value in zip(names, future.result().values, strict=True)
        }
        return {"node": node_name, "values": values, "error": None}
    except Exception as exc:
        return {"node": node_name, "values": {}, "error": str(exc)}
    finally:
        if future is not None and not future.done():
            future.cancel()
        ctx.node.destroy_client(client)


def expected_devices(robot) -> list[dict]:
    if robot is None:
        return []
    rows = []
    for side in robot.sides:
        arm, hand = robot.arm_for(side), robot.hand_for(side)
        for group, cfg in [(f"{side}_arm", arm), (f"{side}_hand", hand)]:
            if cfg.type == "none":
                continue
            topic = getattr(cfg, "state_topic", None)
            if cfg.type == "linkerhand_cb":
                topic = topic or f"/cb_{side}_hand_state"
            names = list(cfg.joint_names or [])
            if cfg.type == "ros2_control_forward":
                from linker_lerobot.robots.hand.joint_tables import joint_names

                names = names or joint_names(cfg.model)
                prefix = cfg.joint_prefix if cfg.joint_prefix is not None else f"{side[0]}_hand_"
                names = [prefix + name for name in names]
            rows.append(
                {
                    "name": group,
                    "kind": "hand" if group.endswith("hand") else "arm",
                    "backend": cfg.type,
                    "topic": topic,
                    "model": getattr(cfg, "model", None),
                    "joint_names": names,
                    "port": getattr(cfg, "port", None),
                }
            )
    for name, camera in robot.cameras.items():
        rows.append(
            {
                "name": name,
                "kind": "camera",
                "backend": camera.type,
                "driver_package": getattr(camera, "driver_package", None),
                "topic": getattr(camera, "topic", None),
                "model": None,
                "port": str(getattr(camera, "index_or_path", "")) or None,
            }
        )
    return rows


def ros_report(devices: list[dict], probe: bool = True) -> dict:
    from linker_lerobot.ros2.context import Ros2Context

    ctx = None
    try:
        ctx = Ros2Context.acquire()
        time.sleep(0.3)
        topics = ctx.topics()
        endpoints = {}
        parameters = {}
        for device in devices:
            topic = device.get("topic")
            if not topic:
                continue
            resolved = ctx.node.resolve_topic_name(topic)
            publishers = ctx.node.get_publishers_info_by_topic(resolved)
            endpoints[topic] = {
                "types": topics.get(resolved, []),
                "publishers": len(publishers),
                "nodes": sorted({f"{p.node_namespace.rstrip('/')}/{p.node_name}" for p in publishers}),
            }
            if device["backend"] == "linkerhand_cb":
                for node in endpoints[topic]["nodes"][:4]:
                    if node not in parameters:
                        parameters[node] = _node_parameters(ctx, node)
        from linker_lerobot.web.health_probe import sample_feedback

        samples = sample_feedback(ctx, devices) if probe else {}
        return {
            "samples": samples,
            "status": "ok",
            "domain_id": ctx.node.context.get_domain_id(),
            "nodes": sorted(
                {f"{ns.rstrip('/')}/{name}" for name, ns in ctx.node.get_node_names_and_namespaces()}
            ),
            "topic_count": len(topics),
            "endpoints": endpoints,
            "driver_parameters": parameters,
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "unknown",
            "domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
            "nodes": [],
            "topic_count": 0,
            "endpoints": {},
            "driver_parameters": {},
            "error": str(exc),
        }
    finally:
        if ctx is not None:
            ctx.release()


def device_health(devices: list[dict], ros: dict, session=None, can=None) -> list[dict]:
    active = session is not None and session.status.state in {"teleop", "recording"}
    samples = dict(getattr(session, "_health_samples", {})) if active else ros.get("samples", {})
    validity = (
        dict(getattr(getattr(session, "robot", None), "last_capture", {}).get("validity", {}))
        if active
        else {}
    )
    timeout_ms = session.config.robot.stale_timeout_s * 1000 if active else 500
    now = time.monotonic_ns()
    result = []
    for device in devices:
        name, backend, topic = device["name"], device["backend"], device.get("topic")
        endpoint = ros.get("endpoints", {}).get(topic, {})
        sample = samples.get(name, {})
        received = sample.get("receive_monotonic_ns")
        age = max(0, now - received) / 1e6 if received else None
        keys = [key for key in validity if key.startswith(name + ".") and key.endswith(".pos")]
        invalid = [key for key in keys if not validity[key]]
        parameters = [
            ros["driver_parameters"][node]
            for node in endpoint.get("nodes", [])
            if node in ros.get("driver_parameters", {})
        ]
        status, message = "unknown", "未连接此配置，尚未验证实时反馈"
        if backend == "mock":
            status, message = "unknown", "软件模拟设备，不代表真实硬件在线"
        elif active:
            fresh = age is not None and age <= timeout_ms and not sample.get("timestamp_regressed", False)
            valid = fresh and (bool(keys) and not invalid if device["kind"] != "camera" else True)
            status, message = ("ok", "已收到新鲜反馈") if valid else ("error", "反馈缺失、过期或关节位置无效")
        elif sample:
            fresh = age is not None and age <= timeout_ms and not sample.get("timestamp_regressed")
            status, message = (
                ("ok", "只读探测已收到新鲜有效反馈")
                if fresh and sample.get("valid")
                else ("error", "只读反馈过期、无效或时间戳回退")
            )
            invalid = sample.get("invalid_positions", [])
            if sample.get("error"):
                message += ": " + sample["error"]
        elif topic and endpoint.get("publishers", 0) == 0:
            status, message = "warn", "未发现状态话题发布者，检查驱动、Domain 与网络"
        elif topic:
            message = "状态话题已发布，实时反馈尚未验证"
        if backend == "linkerhand_cb" and any(
            p["values"].get("hand_type") not in (None, "", name.split("_")[0])
            or str(p["values"].get("hand_joint") or device["model"]).lower() != device["model"]
            for p in parameters
        ):
            mismatch = "驱动左右手或型号与配置不一致，请核对"
            status, message = ("error", f"{message}；{mismatch}") if status == "error" else ("warn", mismatch)
        can_names = sorted({p["values"].get("can") for p in parameters if p["values"].get("can")})
        can_checks = []
        if backend == "linkerhand_cb" and can is not None:
            for interface in can_names:
                row = next((r for r in can.get("interfaces", []) if r["name"] == interface), None)
                check = row or {
                    "name": interface,
                    "status": "unknown" if can.get("error") else "error",
                    "message": "CAN 查询失败" if can.get("error") else "驱动配置的 CAN 接口不存在",
                }
                can_checks.append(check)
            if not can_names:
                can_checks.append({"name": None, "status": "unknown", "message": "未查询到驱动 CAN 参数"})
            can_status = aggregate_status(can_checks)
            status = aggregate_status([{"status": status}, {"status": can_status}])
            if can_status != "ok":
                message += "；" + "；".join(f"{c['name'] or 'CAN'}: {c['message']}" for c in can_checks)
        result.append(
            {
                **device,
                "can_interfaces": can_checks,
                "status": status,
                "message": message,
                "age_ms": round(age, 1) if age is not None else None,
                "invalid_positions": invalid,
                "endpoint": endpoint,
                "driver_parameters": parameters,
            }
        )
    return result


def build_report(
    *, robot=None, session=None, source="本机概览", sdk_workspace=None, robot_workspace=None
) -> dict:
    sdk = (
        Path(sdk_workspace or os.environ.get("O6_SDK_WS") or Path.home() / "linker_hand_ros2_sdk")
        .expanduser()
        .resolve()
    )
    workspace = (
        Path(robot_workspace or Path(__file__).resolve().parents[3] / "ros2_ws").expanduser().resolve()
    )
    devices = expected_devices(robot)
    with ThreadPoolExecutor(max_workers=3) as pool:
        can_future = pool.submit(can_report)
        software_future = pool.submit(software_report, sdk, workspace, devices)
        ros_future = pool.submit(
            ros_report, devices, not (session and session.status.state in {"teleop", "recording"})
        )
        can, software, ros = can_future.result(), software_future.result(), ros_future.result()
    rows = device_health(devices, ros, session, can)
    checks = (
        rows + can["interfaces"] + software["modules"] + software["drivers"] + [{"status": ros["status"]}]
    )
    if not can["interfaces"]:
        checks.append({"status": can["status"]})
    return {
        "status": aggregate_status(checks),
        "device_counts": {
            state: sum(row["status"] == state for row in rows) for state in ["ok", "warn", "error", "unknown"]
        },
        "checked_at": time.time(),
        "source": source,
        "read_only": True,
        "host": {
            "hostname": platform.node(),
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "ros_distro": os.environ.get("ROS_DISTRO"),
            "rmw": os.environ.get("RMW_IMPLEMENTATION", "默认"),
            "sdk_workspace": str(sdk),
            "robot_workspace": str(workspace),
        },
        "can": can,
        "software": software,
        "ros": ros,
        "devices": rows,
        "session": {
            "state": session.status.state,
            "error": session.status.error,
            "health": session.snapshot().get("health", {}),
        }
        if session
        else {"state": "idle", "error": None, "health": {}},
        "counts": {
            state: sum(row["status"] == state for row in checks)
            for state in ["ok", "warn", "error", "unknown"]
        },
    }
