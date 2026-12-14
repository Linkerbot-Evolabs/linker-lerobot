#!/usr/bin/env python3
"""Read-only Pico/native-arm pose capture with offline, clutch-segment comparisons.

No command publisher, service client, controller activation, or configuration write.
ROS imports are confined to capture(); --input can analyze a recording offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import time
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

AXES = "XYZ"


def pose(position, quaternion):
    p, q = np.asarray(position, float), np.asarray(quaternion, float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all():
        raise ValueError("Pose must contain finite XYZ and XYZW values")
    if np.linalg.norm(q) < 1e-9:
        raise ValueError("Zero pose quaternion")
    return {"position_m": p.tolist(), "quaternion_xyzw": (q / np.linalg.norm(q)).tolist()}


def ros_pose(value):
    p, q = value.position, value.orientation
    return pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])


def delta(first, last, kind):
    if kind == "translation":
        return np.asarray(last["position_m"]) - first["position_m"]
    # Spatial rotation vector: expressed in the source/base frame, not local tool axes.
    return (
        Rotation.from_quat(last["quaternion_xyzw"]) * Rotation.from_quat(first["quaternion_xyzw"]).inv()
    ).as_rotvec()


def angle_degrees(expected, observed, minimum):
    if np.linalg.norm(expected) < minimum or np.linalg.norm(observed) < minimum:
        return None
    cosine = np.dot(expected, observed) / (np.linalg.norm(expected) * np.linalg.norm(observed))
    return round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), 2)


class Pairer:
    """Match an acknowledgement's exact controller timestamp, including reordered delivery."""

    def __init__(self, emit, max_wait_s=0.5, capacity=512):
        self.emit = emit
        self.max_wait_ns = int(max_wait_s * 1e9)
        self.capacity = capacity
        self.inputs = OrderedDict()
        self.pending = OrderedDict()
        self.seen = OrderedDict()
        self.counts = Counter()
        self.epoch = "unknown"
        self.generation = 0
        self.last_stamp = 0

    def reset(self):
        self.counts["unpaired_at_reset"] += len(self.pending)
        self.inputs.clear()
        self.pending.clear()
        self.last_stamp = 0
        self.generation += 1

    def diagnostics(self, value):
        epoch = value.get("connection_epoch")
        if epoch and epoch != self.epoch:
            self.reset()
            self.epoch = epoch
            self.counts["connection_epochs"] += 1

    def pico(self, value, now):
        stamp = value["source_timestamp_ns"]
        if stamp <= 0:
            self.counts["invalid_input_stamp"] += 1
            return
        if stamp < self.last_stamp:
            self.reset()
            self.counts["input_clock_rollbacks"] += 1
        self.last_stamp = stamp
        if stamp not in self.inputs:
            self.inputs[stamp] = {
                **value,
                "received_monotonic_ns": now,
                "epoch": self.epoch,
                "generation": self.generation,
            }
            self.counts["pico_inputs"] += 1
        while len(self.inputs) > self.capacity:
            self.inputs.popitem(last=False)
        self.drain(now)

    def accepted(self, value, now):
        stamp = value.get("header", {}).get("stamp", {})
        published = (stamp.get("sec"), stamp.get("nanosec")) if stamp else (now,)
        # A held command can have the same sequence while measured joints keep moving.
        key = (value["session_id"], value["sequence"], *published)
        if key in self.seen:
            self.counts["duplicate_acknowledgements"] += 1
            return
        self.seen[key] = None
        if len(self.seen) > self.capacity * 4:
            self.seen.popitem(last=False)
        self.counts["acknowledgements"] += 1
        self.pending[key] = {**value, "received_monotonic_ns": now}
        while len(self.pending) > self.capacity:
            self.pending.popitem(last=False)
            self.counts["pending_overflow"] += 1
        self.drain(now)

    def drain(self, now):
        for key, accepted in list(self.pending.items()):
            pico = self.inputs.get(accepted["input_timestamp_ns"])
            if pico is not None:
                del self.pending[key]
                gap = abs(accepted["received_monotonic_ns"] - pico["received_monotonic_ns"])
                if gap <= self.max_wait_ns:
                    self.emit(pico, accepted)
                    self.counts["matched"] += 1
                else:
                    self.counts["stale_pair"] += 1
            elif now - accepted["received_monotonic_ns"] > self.max_wait_ns:
                del self.pending[key]
                self.counts["missing_input"] += 1


def local_delta(first, last):
    """Rotation vector in the first pose's own axes (controller/TCP body frame)."""
    return (
        Rotation.from_quat(first["quaternion_xyzw"]).inv() * Rotation.from_quat(last["quaternion_xyzw"])
    ).as_rotvec()


def pose_gap_deg(a, b):
    return math.degrees(
        (
            Rotation.from_quat(a["quaternion_xyzw"]).inv() * Rotation.from_quat(b["quaternion_xyzw"])
        ).magnitude()
    )


def half_peak_time(rows, get, kind):
    """First time the motion reaches half of its own segment peak; used as a lag estimate."""
    norms = [np.linalg.norm(delta(get(rows[0]), get(r), kind)) for r in rows]
    peak = max(norms)
    return next(r["t_s"] for r, n in zip(rows, norms, strict=True) if n >= 0.5 * peak) if peak > 0 else None


def describe_motion(rows, mapping, kind):
    first = rows[0]
    peak = max(rows, key=lambda r: np.linalg.norm(delta(first["pico"]["pose"], r["pico"]["pose"], kind)))
    raw = delta(first["pico"]["pose"], peak["pico"]["pose"], kind)
    threshold = 0.005 if kind == "translation" else math.radians(3)
    if np.linalg.norm(raw) < threshold:
        return None
    expected = mapping @ raw
    measured = delta(first["measured_pose"], peak["measured_pose"], kind)
    commanded = delta(first["commanded_pose"], peak["commanded_pose"], kind)
    scale = 1000 if kind == "translation" else 180 / math.pi
    minimum = 0.001 if kind == "translation" else math.radians(0.5)
    last = rows[-1]
    # Held end pose is less affected by tracking lag than the input peak.
    end_raw = delta(first["pico"]["pose"], last["pico"]["pose"], kind)
    use_end = np.linalg.norm(end_raw) >= threshold
    fit_row = last if use_end else peak
    lag = None
    pico_half = half_peak_time(rows, lambda r: r["pico"]["pose"], kind)
    measured_half = half_peak_time(rows, lambda r: r["measured_pose"], kind)
    if pico_half is not None and measured_half is not None and np.linalg.norm(measured) >= minimum:
        lag = round(measured_half - pico_half, 3)
    item = {
        "unit": "mm" if kind == "translation" else "deg",
        "pico_xyz": (raw * scale).round(4).tolist(),
        "reference_robot_xyz": (expected * scale).round(4).tolist(),
        "measured_robot_xyz": (measured * scale).round(4).tolist(),
        "commanded_robot_xyz": (commanded * scale).round(4).tolist(),
        "measured_direction_error_deg": angle_degrees(expected, measured, minimum),
        "commanded_direction_error_deg": angle_degrees(expected, commanded, minimum),
        "measured_to_pico_ratio": round(float(np.linalg.norm(measured) / np.linalg.norm(raw)), 4),
        "commanded_to_pico_ratio": round(float(np.linalg.norm(commanded) / np.linalg.norm(raw)), 4),
        "half_peak_lag_s": lag,
        "peak_t_s": peak["t_s"],
        "fit_sample": "end" if use_end else "peak",
        "fit_pico_xyz": delta(first["pico"]["pose"], fit_row["pico"]["pose"], kind).tolist(),
        "fit_measured_xyz": delta(first["measured_pose"], fit_row["measured_pose"], kind).tolist(),
        "fit_commanded_xyz": delta(first["commanded_pose"], fit_row["commanded_pose"], kind).tolist(),
    }
    if kind == "rotation":
        item["dominant_pico_axis"] = AXES[int(np.argmax(np.abs(raw)))]
        item["fit_pico_local_xyz"] = local_delta(first["pico"]["pose"], fit_row["pico"]["pose"]).tolist()
        item["fit_measured_local_xyz"] = local_delta(
            first["measured_pose"], fit_row["measured_pose"]
        ).tolist()
    return item


def fit_axes(pairs, minimum):
    """Best orthogonal map source->target over unit directions; proper (det +1) and improper (det -1)."""
    pairs = [(np.asarray(s, float), np.asarray(t, float)) for s, t in pairs]
    pairs = [
        (s / np.linalg.norm(s), t / np.linalg.norm(t))
        for s, t in pairs
        if np.linalg.norm(s) >= minimum and np.linalg.norm(t) >= minimum
    ]
    if len(pairs) < 2:
        return None
    source = np.array([s for s, _ in pairs])
    target = np.array([t for _, t in pairs])
    spread = np.linalg.svd(source, compute_uv=False)
    if spread[1] < 0.3:
        return None
    u, _, vt = np.linalg.svd(source.T @ target)
    sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    result = {"pairs": len(pairs), "axes_covered": 3 if spread[2] >= 0.3 else 2}
    for name, d in (("proper", sign), ("improper", -sign)):
        matrix = vt.T @ np.diag([1, 1, d]) @ u.T
        errors = [math.degrees(math.acos(np.clip(np.dot(matrix @ s, t), -1, 1))) for s, t in pairs]
        result[name] = {
            "matrix": matrix.round(3).tolist(),
            "nearest_signed_axes": np.round(matrix).astype(int).tolist(),
            "mean_error_deg": round(float(np.mean(errors)), 2),
            "max_error_deg": round(float(np.max(errors)), 2),
        }
    return result


def mapping_error(matrix, pairs, minimum):
    errors = [angle_degrees(np.asarray(matrix) @ s, t, minimum) for s, t in pairs]
    errors = [e for e in errors if e is not None]
    return (
        {"mean_error_deg": round(float(np.mean(errors)), 2), "max_error_deg": round(float(np.max(errors)), 2)}
        if errors
        else None
    )


def percentile(values, q):
    return round(float(np.percentile(values, q)), 3) if values else None


def tracking(group, lead_rad):
    gaps = [pose_gap_deg(r["commanded_pose"], r["measured_pose"]) for r in group]
    goal = [
        math.degrees(v)
        for r in group
        if isinstance(v := r["control"].get("rotation_error_rad"), (int, float))
    ]
    requested = [
        math.degrees(v)
        for r in group
        if isinstance(v := r["control"].get("requested_angular_speed_rad_s"), (int, float))
    ]
    commanded = [
        math.degrees(v)
        for r in group
        if isinstance(v := r["control"].get("commanded_angular_speed_rad_s"), (int, float))
    ]
    lead = math.degrees(lead_rad) if lead_rad else None
    return {
        "command_measured_gap_deg_p95": percentile(gaps, 95),
        "command_measured_gap_deg_max": round(max(gaps), 3) if gaps else None,
        "gap_over_rotation_lead_fraction": (
            round(sum(g > lead for g in gaps) / len(gaps), 3) if gaps and lead else None
        ),
        "goal_measured_error_deg_p95": percentile(goal, 95),
        "requested_angular_speed_deg_s_max": round(max(requested), 2) if requested else None,
        "commanded_angular_speed_deg_s_max": round(max(commanded), 2) if commanded else None,
    }


def preset_parameters(metadata):
    """Rotation-relevant values from the saved preset, with the side override applied."""
    preset = metadata.get("preset") or {}
    teleop, arm_root = preset.get("teleop", {}), preset.get("robot", {})
    side = metadata.get("side", "right")
    arm = arm_root.get("arm", {}) if "arm" in arm_root else arm_root.get(f"{side}_arm", {})
    motion = {
        **teleop,
        **{k: v for k, v in teleop.get("side_overrides", {}).get(side, {}).items() if v is not None},
    }
    keys = (
        "position_scale",
        "rotation_scale",
        "rotation_kp",
        "angular_speed_rad_s",
        "max_step_rad",
        "linear_speed_m_s",
        "max_step_m",
        "fine_scale",
        "follow_orientation",
        "yaw_offset_deg",
        "xr_to_robot",
        "max_tracking_jump_rad",
    )
    result = {key: motion.get(key) for key in keys}
    result.update(
        reference_mapping=metadata.get("reference_mapping"),
        ee_frame=metadata.get("ee_frame") or arm.get("ee_frame"),
        urdf_path=arm.get("urdf_path"),
        urdf_sha256=metadata.get("urdf_sha256"),
        control_mode=arm.get("control_mode"),
        max_ee_rotation_lead_rad=arm.get("max_ee_rotation_lead_rad"),
        max_ee_position_lead_m=arm.get("max_ee_position_lead_m"),
        impedance_profile=arm.get("impedance_profile"),
    )
    return result


def rotation_analysis(segments, mapping, parameters):
    """Fit how Pico rotations actually turned into TCP rotations, then rank likely causes."""
    minimum = math.radians(1)
    rotations = [s["rotation"] for s in segments if s["rotation"]]
    translations = [s["translation"] for s in segments if s["translation"]]
    spatial = [(r["fit_pico_xyz"], r["fit_measured_xyz"]) for r in rotations]
    commanded = [(r["fit_pico_xyz"], r["fit_commanded_xyz"]) for r in rotations]
    local = [(r["fit_pico_local_xyz"], r["fit_measured_local_xyz"]) for r in rotations]
    moves = [(t["fit_pico_xyz"], t["fit_measured_xyz"]) for t in translations]
    by_axis = {}
    for r in rotations:
        by_axis.setdefault(r["dominant_pico_axis"], []).append(r)
    axes = {
        axis: {
            "segments": len(items),
            "measured_direction_error_deg": [r["measured_direction_error_deg"] for r in items],
            "commanded_direction_error_deg": [r["commanded_direction_error_deg"] for r in items],
            "measured_to_pico_ratio": [r["measured_to_pico_ratio"] for r in items],
            "half_peak_lag_s": [r["half_peak_lag_s"] for r in items],
        }
        for axis, items in sorted(by_axis.items())
    }
    result = {
        "rotation_segments": len(rotations),
        "pico_axes_exercised": sorted(by_axis),
        "per_pico_axis": axes,
        "reference_mapping_error": {
            "spatial_measured": mapping_error(mapping, spatial, minimum),
            "spatial_commanded": mapping_error(mapping, commanded, minimum),
            "translation_measured": mapping_error(mapping, moves, 0.001),
        },
        "fit_spatial_pico_to_measured": fit_axes(spatial, minimum),
        "fit_spatial_pico_to_commanded": fit_axes(commanded, minimum),
        "fit_local_pico_to_tcp": fit_axes(local, minimum),
        "fit_translation_pico_to_measured": fit_axes(moves, 0.001),
    }
    fit = result["fit_spatial_pico_to_measured"]
    # ω_robot = M · C · ω_pico; C is what the Pico rotation input would need before the shared mapping.
    result["input_rotation_correction"] = (
        np.round(mapping.T @ np.asarray(fit["proper"]["matrix"])).astype(int).tolist() if fit else None
    )
    result["findings"] = rotation_findings(result, rotations, segments, parameters)
    return result


def rotation_findings(result, rotations, segments, parameters):
    findings = []
    if len(result["pico_axes_exercised"]) < 3:
        findings.append(
            f"只覆盖了手柄 {''.join(result['pico_axes_exercised']) or '无'} 轴的转动；"
            "需要分别单独做三个方向的转动（每次握 Grip、转约 20–30°、停住、松开）才能拟合完整映射。"
        )
    ref = result["reference_mapping_error"]
    spatial, cmd = ref["spatial_measured"], ref["spatial_commanded"]
    fit = result["fit_spatial_pico_to_measured"]
    reference = np.round(np.asarray(parameters.get("reference_mapping") or np.eye(3))).astype(int).tolist()
    if fit and fit["proper"]["nearest_signed_axes"] == reference:
        findings.append(
            "最佳拟合矩阵与预设 xr_to_robot 相同、手柄输入侧修正为单位阵：旋转映射与平移一致，"
            "方向偏差来自幅度不足、多轴混合动作和限幅，而非映射。"
        )
    elif cmd and cmd["mean_error_deg"] > 30:
        findings.append(
            f"控制器接受的目标姿态已偏离预设映射（平均 {cmd['mean_error_deg']}°）：问题在映射/输入坐标，而非机械跟随。"
        )
    elif cmd and spatial and spatial["mean_error_deg"] - cmd["mean_error_deg"] > 20:
        findings.append(
            f"目标姿态方向正确（{cmd['mean_error_deg']}°）但实测偏离（{spatial['mean_error_deg']}°）："
            "问题在跟随/限幅/阻抗，而非映射。"
        )
    correction = result.get("input_rotation_correction")
    if fit and fit["improper"]["mean_error_deg"] + 15 < fit["proper"]["mean_error_deg"]:
        findings.append(
            "旋转只能用 det=-1 矩阵拟合：至少有一个轴的转动方向被整体反向（如四元数取了共轭/逆，"
            "或 rotation_error 的先后顺序颠倒），这不能靠 xr_to_robot 修正。"
        )
    elif fit and spatial and spatial["mean_error_deg"] > 30 and fit["proper"]["mean_error_deg"] < 15:
        findings.append(
            f"实测旋转与另一个正交矩阵吻合（{fit['proper']['nearest_signed_axes']}），与平移使用的映射不同。"
            f"折算到手柄输入侧的修正 C={correction}：若 C 是对角阵且两个 -1，"
            "说明四元数与位置的手性不一致（例如 Unity 左手系四元数只转换了位置），需在桥接层转换四元数。"
        )
    local = result["fit_local_pico_to_tcp"]
    if local and fit and local["proper"]["mean_error_deg"] + 15 < fit["proper"]["mean_error_deg"]:
        findings.append(
            "手柄自身轴转动与 TCP 自身轴转动的对应更一致：期望的可能是工具坐标系跟随，而当前控制器按基座坐标映射旋转。"
        )
    ratios = [r["measured_to_pico_ratio"] for r in rotations]
    scale = parameters.get("rotation_scale")
    if ratios and scale:
        median = float(np.median(ratios))
        if median < 0.6 * scale:
            findings.append(f"转动幅度不足：TCP/手柄 中位比 {median:.2f}，配置 rotation_scale={scale}。")
    limited = Counter()
    total = 0
    for s in segments:
        if s["rotation"]:
            total += s["samples"]
            limited.update(s["limits"])
    if total:
        for name, count in limited.items():
            if count / total > 0.2:
                findings.append(f"{name} 在旋转分段中占 {count / total:.0%} 样本，限幅主导了跟随。")
    lags = [r["half_peak_lag_s"] for r in rotations if r["half_peak_lag_s"] is not None]
    if lags and float(np.median(lags)) > 0.3:
        findings.append(f"转动跟随中位滞后约 {float(np.median(lags)):.2f} s。")
    lead = parameters.get("max_ee_rotation_lead_rad")
    if lead is not None and lead < math.radians(5):
        findings.append(
            f"max_ee_rotation_lead_rad={lead}（{math.degrees(lead):.1f}°）：目标最多领先实测这么多，"
            "转动速度与实测跟随能力直接绑定。"
        )
    if not findings:
        findings.append("未发现明确的映射或限幅问题。")
    return findings


def summarize(rows, metadata):
    mapping = np.asarray(metadata["reference_mapping"], float)
    parameters = preset_parameters(metadata)
    lead_rad = parameters.get("max_ee_rotation_lead_rad")
    groups, active, previous_key = [], [], None
    previous_row, partial_start = None, True
    for row in sorted(rows, key=lambda r: r["received_monotonic_ns"]):
        control = row["control"]
        key = (control["session_id"], row["pico"]["epoch"], row["pico"]["generation"])
        engaged = control["ready"] and control["enabled"] and control["engaged"]
        gap = bool(active) and row["t_s"] - active[-1]["t_s"] > 0.5
        if active and (not engaged or key != previous_key or gap):
            groups.append((active, partial_start, bool(engaged or key != previous_key or gap)))
            active = []
        if engaged:
            if not active:
                partial_start = not (
                    previous_row is not None
                    and not previous_row["control"]["engaged"]
                    and key == previous_key
                    and row["t_s"] - previous_row["t_s"] <= 0.5
                )
            active.append(row)
        previous_key, previous_row = key, row
    if active:
        groups.append((active, partial_start, True))
    segments = []
    for group, partial_start, partial_end in groups:
        item = {
            "segment": len(segments) + 1,
            "start_s": group[0]["t_s"],
            "duration_s": round(group[-1]["t_s"] - group[0]["t_s"], 3),
            "samples": len(group),
            "partial_start": partial_start,
            "partial_end": partial_end,
            "session_id": group[0]["control"]["session_id"],
            "pico_epoch": group[0]["pico"]["epoch"],
            "translation": describe_motion(group, mapping, "translation"),
            "rotation": describe_motion(group, mapping, "rotation"),
            "limits": {
                name: sum(bool(r["control"].get(name)) for r in group)
                for name in (
                    "rotation_speed_limited",
                    "rotation_lead_limited",
                    "rotation_gain_limited",
                    "joint_limited",
                )
            },
        }
        item["tracking"] = tracking(group, lead_rad)
        segments.append(item)
    analysis = rotation_analysis(segments, mapping, parameters)
    return {
        "samples": len(rows),
        "statuses": dict(Counter(r["control"]["status"] for r in rows)),
        "parameters": parameters,
        "rotation_analysis": analysis,
        "segments": segments,
        "meaningful_segments": sum(bool(s["translation"] or s["rotation"]) for s in segments),
        "reference_note": "Saved preset reference only; not a readback of the native controller mapping.",
        "comparison_note": "Same input timestamp; physical response still has lag and constraints. "
        "Reference vectors omit position/rotation/fine scaling; compare directions only.",
    }


def vector_text(values):
    return ", ".join(f"{axis}:{value:+.2f}" for axis, value in zip(AXES, values, strict=True))


def write_report(directory, rows, metadata, counts):
    result = {**summarize(rows, metadata), "capture_counts": dict(counts)}
    (directory / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "# Pico 与机械臂位姿监控",
        "",
        f"配对样本：{len(rows)}；Grip 分段：{len(result['segments'])}；"
        f"有效运动分段：{result['meaningful_segments']}。",
        "",
        "实测末端位姿由控制器 measured 关节反馈与保存的 URDF 计算；目标位姿由接受的 positions 计算。",
        "参考方向来自保存的预设，并非控制器矩阵回读。按输入时间戳配对仍包含机械跟随滞后。",
        "表内参考向量未乘比例或精调倍率，只用于比较方向；位移单位 mm，旋转向量单位 °。",
        "不足 5 mm / 3° 的手柄运动不判方向；末端不足 1 mm / 0.5° 时夹角标记为 —。",
        "",
        "| 段/起始秒 | 动作 | 手柄 XR | 配置参考机器人方向 | 实测机器人 | 接受的目标 | 实测/目标夹角 |",
        "|---|---|---|---|---|---|---|",
    ]
    for segment in result["segments"]:
        for kind, label in (("translation", "平移 mm"), ("rotation", "旋转 °")):
            motion = segment[kind]
            if not motion:
                continue
            angles = [
                "—" if motion[key] is None else f"{motion[key]:.1f}°"
                for key in ("measured_direction_error_deg", "commanded_direction_error_deg")
            ]
            vectors = [
                vector_text(motion[key])
                for key in ("pico_xyz", "reference_robot_xyz", "measured_robot_xyz", "commanded_robot_xyz")
            ]
            lines.append(
                f"| {segment['segment']} / {segment['start_s']:.1f} | {label} | "
                + " | ".join(vectors)
                + " | "
                + " / ".join(angles)
                + " |"
            )
    analysis = result["rotation_analysis"]
    lines += ["", "## 转动诊断结论", ""]
    lines += [f"- {text}" for text in analysis["findings"]]
    lines += ["", "## 转动映射拟合（单位方向向量，取每段松手前停住的姿态）", ""]
    for key, label in (
        ("fit_spatial_pico_to_measured", "手柄基座系 → TCP 基座系（实测）"),
        ("fit_spatial_pico_to_commanded", "手柄基座系 → TCP 基座系（接受的目标）"),
        ("fit_local_pico_to_tcp", "手柄自身轴 → TCP 自身轴（实测）"),
        ("fit_translation_pico_to_measured", "平移：手柄 → TCP（实测，对照）"),
    ):
        fit = analysis[key]
        if not fit:
            lines.append(f"- {label}：数据不足（需至少两个不同方向的有效动作）")
            continue
        lines.append(
            f"- {label}：{fit['pairs']} 段、覆盖 {fit['axes_covered']} 轴；"
            f"det+1 最近矩阵 {fit['proper']['nearest_signed_axes']}（平均误差 {fit['proper']['mean_error_deg']}°）；"
            f"det-1 最近矩阵 {fit['improper']['nearest_signed_axes']}（{fit['improper']['mean_error_deg']}°）"
        )
    errors = analysis["reference_mapping_error"]
    lines.append(
        f"- 预设 xr_to_robot 的预测误差：旋转实测 {errors['spatial_measured']}，"
        f"旋转目标 {errors['spatial_commanded']}，平移实测 {errors['translation_measured']}"
    )
    lines.append(
        f"- 折算到手柄旋转输入侧的修正 C（ω_robot = M·C·ω_pico）：{analysis['input_rotation_correction']}"
    )
    lines += ["", "按手柄主转轴汇总（方向误差 / 幅度比 / 半峰滞后 s）：", ""]
    for axis, item in analysis["per_pico_axis"].items():
        lines.append(
            f"- 手柄 {axis} 轴：{item['segments']} 段；实测误差 {item['measured_direction_error_deg']}；"
            f"目标误差 {item['commanded_direction_error_deg']}；比 {item['measured_to_pico_ratio']}；"
            f"滞后 {item['half_peak_lag_s']}"
        )
    lines += [
        "",
        "## 生效的预设参数（含 side_overrides）",
        "",
        "```json",
        json.dumps(result["parameters"], ensure_ascii=False, indent=2),
        "```",
    ]
    lines += ["", "## 跟随质量", ""]
    for segment in result["segments"]:
        if segment["rotation"]:
            lines.append(f"- 段 {segment['segment']}: {segment['tracking']}")
    lines += ["", "分段质量（true 表示未观察到完整握持边界）："]
    for segment in result["segments"]:
        lines.append(
            f"- 段 {segment['segment']}: 起点截断={segment['partial_start']}, "
            f"终点截断={segment['partial_end']}, 限幅样本={segment['limits']}"
        )
    if not result["meaningful_segments"]:
        lines += ["", "没有足够的有效握持运动数据，不能据此判断映射是否正确。"]
    lines += [
        "",
        "0° 表示方向接近，90° 表示近似串轴，180° 表示近似反向。夹角只是诊断线索，不能据此自动修改真机映射。",
        "",
        "samples.jsonl 保留逐帧手柄/头显位姿、实测与目标关节、FK 位姿、时间戳和限幅状态；"
        "metadata.json 保存本次参考预设与模型摘要。",
    ]
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    return result


def load_reference(data_root, preset_name, side):
    import draccus

    from lerobot.robots.config import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig
    from linker_lerobot.kinematics.robot_model import RobotModel
    from linker_lerobot.pico.servo_config import model_fingerprint, validate_servo_session
    from linker_lerobot.robots import LinkerArmHandRobotConfig  # noqa: F401
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig  # noqa: F401

    path = data_root / "presets.json"
    preset = next((p for p in json.loads(path.read_text()) if p["name"] == preset_name), None)
    if preset is None:
        raise ValueError(f"Preset not found in {path}: {preset_name}")
    robot = draccus.decode(RobotConfig, preset["robot"])
    teleop = draccus.decode(TeleoperatorConfig, preset["teleop"])
    validate_servo_session(robot, teleop)
    if side not in teleop.sides:
        raise ValueError(f"Preset does not control {side}")
    arm, motion = robot.arm_for(side), teleop.side_config(side)
    yaw = Rotation.from_euler("z", motion.yaw_offset_deg, degrees=True).as_matrix()
    matrix = yaw @ np.asarray(motion.xr_to_robot)
    model = RobotModel(arm.urdf_path, arm.ee_frame, arm.joint_names)
    metadata = {
        "started_at": datetime.now().astimezone().isoformat(),
        "side": side,
        "preset": preset,
        "preset_file": str(path.resolve()),
        "reference_mapping": matrix.tolist(),
        "urdf_sha256": hashlib.sha256(Path(arm.urdf_path).read_bytes()).hexdigest(),
        "model_fingerprint": model_fingerprint(arm.urdf_path, arm.ee_frame, arm.joint_names),
        "ee_frame": arm.ee_frame,
        "joint_names": arm.joint_names,
        "state_topic": teleop.state_topic,
        "diagnostics_topic": teleop.diagnostics_topic,
        "accepted_topic": f"/{arm.controller_name or side + '_arm_controller'}/accepted",
    }
    return metadata, model


def capture(args):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from roboteleop_msgs.msg import PicoState
    from rokae_control_msgs.msg import PicoServoState
    from rosidl_runtime_py.convert import message_to_ordereddict
    from std_msgs.msg import String

    metadata, model = load_reference(args.data_root, args.preset, args.side)
    directory = args.output_dir or args.data_root / "diagnostics" / datetime.now().strftime(
        "pico-pose-%Y%m%d-%H%M%S-%f"
    )
    directory.mkdir(parents=True, exist_ok=False)
    metadata.update(ros_domain_id=args.domain_id, max_pair_wait_s=args.max_pair_wait)
    (directory / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    # Background diagnostic work should not compete with the native control loop.
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    rows, stop = [], False
    started = time.monotonic_ns()

    def request_stop(*_):
        nonlocal stop
        stop = True

    old_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    rclpy.init(args=[], domain_id=args.domain_id, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node(
        f"pico_pose_monitor_{os.getpid()}", enable_rosout=False, start_parameter_services=False
    )
    qos = QoSProfile(
        depth=200, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE
    )
    with (directory / "samples.jsonl").open("x", buffering=1) as stream:

        def emit(pico, accepted):
            try:
                measured, commanded = accepted["measured"], accepted["positions"]
                if not all(len(q) == 7 and np.isfinite(q).all() for q in (measured, commanded)):
                    raise ValueError("Invalid joint feedback")
                row = {
                    "t_s": round((accepted["received_monotonic_ns"] - started) / 1e9, 6),
                    "received_monotonic_ns": accepted["received_monotonic_ns"],
                    "pico": pico,
                    "control": accepted,
                    "measured_pose": pose(*model.fk(measured)),
                    "commanded_pose": pose(*model.fk(commanded)),
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows.append(row)
            except (ValueError, TypeError) as exc:
                pairer.counts["invalid_pose_or_feedback"] += 1
                if pairer.counts["invalid_pose_or_feedback"] == 1:
                    print(f"[invalid sample] {exc}", flush=True)

        pairer = Pairer(emit, args.max_pair_wait)

        def receive_pico(msg):
            try:
                ctrl = getattr(msg, args.side + "_controller")
                item = {
                    "source_timestamp_ns": int(msg.controller_timestamp_ns),
                    "pose": ros_pose(getattr(msg, args.side + "_controller_pose")),
                    "grip": float(ctrl.grip),
                    "trigger": float(ctrl.trigger),
                }
                try:
                    item["head_pose"] = ros_pose(msg.head_pose)
                except ValueError:
                    item["head_pose"] = None
                    pairer.counts["invalid_head_pose"] += 1
                pairer.pico(item, time.monotonic_ns())
            except (ValueError, TypeError):
                pairer.counts["invalid_pico_pose"] += 1

        def receive_diagnostics(msg):
            try:
                pairer.diagnostics(json.loads(msg.data))
            except (ValueError, TypeError, AttributeError):
                pairer.counts["invalid_diagnostics"] += 1

        node.create_subscription(PicoState, metadata["state_topic"], receive_pico, qos)
        node.create_subscription(String, metadata["diagnostics_topic"], receive_diagnostics, qos)
        node.create_subscription(
            PicoServoState,
            metadata["accepted_topic"],
            lambda msg: pairer.accepted(dict(message_to_ordereddict(msg)), time.monotonic_ns()),
            qos,
        )
        print(f"只读监控已启动；ROS domain={args.domain_id}；输出：{directory}", flush=True)
        print("记录手柄、实测末端、接受的目标；松开 Grip 会分段。Ctrl+C 保存报告。", flush=True)
        next_print = time.monotonic()
        try:
            while not stop and rclpy.ok() and (time.monotonic_ns() - started) / 1e9 < args.seconds:
                rclpy.spin_once(node, timeout_sec=0.05)
                pairer.drain(time.monotonic_ns())
                if time.monotonic() >= next_print:
                    next_print = time.monotonic() + 2
                    if rows:
                        last = rows[-1]
                        age = (time.monotonic_ns() - last["received_monotonic_ns"]) / 1e9
                        print(
                            f"[{last['t_s']:6.1f}s] samples={len(rows)} age={age:.2f}s "
                            f"{last['control']['status']} grip={last['pico']['grip']:.2f} "
                            f"Pico(mm)={vector_text(np.asarray(last['pico']['pose']['position_m']) * 1000)} "
                            f"TCP(mm)={vector_text(np.asarray(last['measured_pose']['position_m']) * 1000)}",
                            flush=True,
                        )
                    else:
                        print(f"等待配对数据：{dict(pairer.counts)}", flush=True)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
    pairer.counts["unpaired_at_end"] = len(pairer.pending)
    result = write_report(directory, rows, metadata, pairer.counts)
    print(f"已保存 {len(rows)} 帧，{result['meaningful_segments']} 个有效运动分段：{directory / 'report.md'}")
    return 0 if rows else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Analyze an existing capture directory, without ROS")
    parser.add_argument("--data-root", type=Path, default=Path.home() / "linker-lerobot" / "data")
    parser.add_argument("--preset", help="Saved native Pico preset used as the comparison reference")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--domain-id", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", "0")))
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--max-pair-wait", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, help="New directory; existing data is never replaced")
    args = parser.parse_args()
    if args.input:
        metadata = json.loads((args.input / "metadata.json").read_text())
        rows = [json.loads(line) for line in (args.input / "samples.jsonl").read_text().splitlines() if line]
        old = args.input / "summary.json"
        counts = json.loads(old.read_text()).get("capture_counts", {}) if old.exists() else {}
        result = write_report(args.input, rows, metadata, counts)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not args.preset:
        parser.error("capture requires --preset")
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 3600:
        parser.error("--seconds must be in (0, 3600]")
    if not math.isfinite(args.max_pair_wait) or not 0 < args.max_pair_wait <= 2:
        parser.error("--max-pair-wait must be in (0, 2]")
    if not 0 <= args.domain_id <= 232:
        parser.error("--domain-id must be in [0, 232]")
    return capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
