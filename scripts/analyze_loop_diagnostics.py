#!/usr/bin/env python3
"""Compare policy-rollout smoothness while recording vs not recording.

Reads ``<data_root>/loop_diagnostics.jsonl`` (written by the workbench session)
and uses its once-per-second ``tick_window`` lines. Only seconds in which rollout
was on for every tick are compared; seconds that straddle a recording start/stop
are reported as mixed and left out.

A stall is a run of policy ticks that published nothing between two published
policy ticks: what an operator sees as "moves a little, then pauses".

    python scripts/analyze_loop_diagnostics.py <data_root>/loop_diagnostics.jsonl --since 15:20
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


def load(path, since_ns):
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("wall_ns", 0) >= since_ns:
            rows.append(row)
    return rows


def since_ns(text):
    if not text:
        return 0
    today = datetime.now().date()
    clock = datetime.strptime(text, "%H:%M:%S" if text.count(":") == 2 else "%H:%M").time()
    return int(datetime.combine(today, clock).timestamp() * 1e9)


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarize(windows, freezes):
    seconds = sum(w["window_s"] for w in windows)
    counts, pending = Counter(), Counter()
    stalls = []
    for w in windows:
        counts.update(w["counts"])
        pending.update(w["pending"])
        stalls.extend(w["stalls"])
    minutes = seconds / 60 or 1
    policy = [w["policy"] for w in windows if w.get("policy")]
    latency = [p["observation_to_result_ms_max"] for p in policy if p.get("observation_to_result_ms_max")]
    worst = sorted(windows, key=lambda w: w["counts"].get("policy_starved", 0), reverse=True)[:5]
    return {
        "inference_per_s": round(sum(p["completed"] for p in policy) / seconds, 2) if policy else None,
        "expired_chunks": sum(p["expired_chunks"] for p in policy) if policy else None,
        "expired_inputs": sum(p["expired_inputs"] for p in policy) if policy else None,
        "invalidations": sum(p.get("invalidations", 0) for p in policy) if policy else None,
        "invalid_observations": sum(p.get("invalid_observations", 0) for p in policy) if policy else None,
        "superseded": sum(p.get("superseded", 0) for p in policy) if policy else None,
        "discarded_stale_guidance": sum(p.get("discarded_stale_guidance", 0) for p in policy)
        if policy
        else None,
        "obs_to_result_ms_p50": pct(latency, 0.5),
        "obs_to_result_ms_max": max(latency, default=None),
        "worst_seconds": [
            {
                "time": datetime.fromtimestamp(w["wall_ns"] / 1e9).strftime("%H:%M:%S"),
                "starved": w["counts"].get("policy_starved", 0),
                "published": w["counts"].get("policy_published", 0),
                **{
                    k: w.get("policy", {}).get(k)
                    for k in (
                        "completed",
                        "expired_chunks",
                        "superseded",
                        "discarded_stale_guidance",
                        "invalidations",
                        "invalid_observations",
                        "observation_to_result_ms_max",
                        "inference_ms_max",
                        "image_prepare_ms_max",
                        "queue_wait_ms_max",
                    )
                },
            }
            for w in worst
            if w["counts"].get("policy_starved", 0)
        ],
        "seconds": round(seconds, 1),
        "published": counts["policy_published"],
        "stalls": len(stalls),
        "stalls_per_min": round(len(stalls) / minutes, 1),
        "stall_ticks_p50": pct(stalls, 0.5),
        "stall_ticks_max": max(stalls, default=None),
        "starved_ticks": counts["policy_starved"],
        "pending": dict(pending.most_common()),
        "period_ms_max_p95": pct([w["period_ms_max"] for w in windows], 0.95),
        "gc_max_ms": max((w.get("gc_window_max_ms", 0) for w in windows), default=None),
        "gc_gen2": sum(w.get("gc_window_gen2", 0) for w in windows),
        "gc_total_ms": round(sum(w.get("gc_window_total_ms", 0) for w in windows), 1),
        "gc_slowest": sorted(
            (
                {
                    "time": datetime.fromtimestamp(w["wall_ns"] / 1e9).strftime("%H:%M:%S"),
                    **w["gc_window_slowest"],
                }
                for w in windows
                if w.get("gc_window_slowest")
            ),
            key=lambda g: g["ms"],
            reverse=True,
        )[:5],
        "loop_freezes": len(freezes),
        "freeze_ms_max": max((f["period_ms"] for f in freezes), default=None),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("log", type=Path, help="loop_diagnostics.jsonl")
    parser.add_argument("--since", help="only rows after this local time today, HH:MM[:SS]")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)

    rows = load(args.log, since_ns(args.since))
    windows = [r for r in rows if r.get("kind") == "tick_window"]
    if not windows:
        print("No tick_window rows: run the workbench with this checkout first.", file=sys.stderr)
        return 1
    groups = {"recording": [], "not_recording": []}
    spans = {"recording": [], "not_recording": []}
    mixed = 0
    for w in windows:
        if w["rollout_ticks"] != w["ticks"]:
            continue
        if 0 < w["recording_ticks"] < w["ticks"]:
            mixed += 1
            continue
        key = "recording" if w["recording_ticks"] else "not_recording"
        groups[key].append(w)
        spans[key].append((w["wall_ns"] - int(w["window_s"] * 1e9), w["wall_ns"]))
    freezes = {key: [] for key in groups}
    for row in rows:
        if row.get("kind") != "loop_freeze":
            continue
        for key, ranges in spans.items():
            if any(lo <= row["wall_ns"] <= hi for lo, hi in ranges):
                freezes[key].append(row)
    report = {key: summarize(groups[key], freezes[key]) for key in groups}
    report["mixed_seconds_skipped"] = mixed

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    labels = {"recording": "录制中", "not_recording": "未录制"}
    for key, label in labels.items():
        s = report[key]
        print(f"== {label}: {s['seconds']} s rollout ==")
        if not s["seconds"]:
            print("   (没有这一段数据)")
            continue
        print(f"   发布策略周期 {s['published']}，停顿 {s['stalls']} 次（{s['stalls_per_min']}/分钟）")
        print(
            f"   停顿长度（周期）p50={s['stall_ticks_p50']} max={s['stall_ticks_max']}，无提案周期 {s['starved_ticks']}"
        )
        print(f"   未发布原因 {s['pending']}")
        print(
            f"   周期间隔 p95(每秒最大值)={s['period_ms_max_p95']} ms，loop_freeze {s['loop_freezes']} 次，最长 {s['freeze_ms_max']} ms"
        )
        print(f"   GC 最长 {s['gc_max_ms']} ms，gen2 {s['gc_gen2']} 次，合计 {s['gc_total_ms']} ms")
        for g in s["gc_slowest"]:
            print(
                f"     GC {g['time']} gen{g['generation']} {g['ms']} ms（CPU {g['cpu_ms']} ms），"
                f"年轻代 {g['young']} 个对象，回收 {g['collected']}，线程 {g['thread']}"
            )
            for frame in g.get("stack") or []:
                print(f"       {frame}")
        if s["inference_per_s"] is not None:
            print(
                f"   推理 {s['inference_per_s']} 次/秒，过期 chunk {s['expired_chunks']}，过期输入 {s['expired_inputs']}，"
                f"观测→结果 每秒最大值 p50={s['obs_to_result_ms_p50']} max={s['obs_to_result_ms_max']} ms"
            )
            print(
                f"   策略作废 {s['invalidations']} 次，观测无效（只跳过推理请求）{s['invalid_observations']} 次；"
                f"结果被取代 {s['superseded']} 次，RTC 丢弃排队 chunk {s['discarded_stale_guidance']} 次"
            )
        for w in s["worst_seconds"]:
            print(f"     {w}")
    print(f"跨越录制开始/结束的秒数（未计入）: {mixed}")
    rec, idle = report["recording"], report["not_recording"]
    if rec["seconds"] and idle["seconds"]:
        print(f"停顿频率 录制/未录制 = {rec['stalls_per_min']} / {idle['stalls_per_min']} 次每分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
