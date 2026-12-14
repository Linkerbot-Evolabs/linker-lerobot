# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""Legacy FFMPEGPacket extraction, CFR sampling and lossless video trimming."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import numpy as np

from linker_lerobot.convert.legacy_progress import (
    _BAG_PROGRESS_TIME_SEC,
    _FFMPEG_PACKET_LOG_INTERVAL,
)
from linker_lerobot.convert.mcap_reader import (
    _get_cv2,
    mcap_paths_for_bag,
    topic_name_matches,
)
from linker_lerobot.runtime_resources import inherited_fds

logger = logging.getLogger(__name__)


def _normalize_mp4_output_path(path: str) -> str:
    return path if path.endswith(".mp4") else f"{path}.mp4"


def _codec_from_ffmpeg_packet_encoding(encoding: str) -> str:
    text = (encoding or "").strip().lower()
    if not text:
        raise ValueError("FFMPEGPacket.encoding is missing; cannot determine raw codec")
    primary = text.split(";")[0].strip()
    if not primary:
        primary = text
    primary = re.split(r"[\s,]+", primary)[0]
    if not primary:
        raise ValueError(f"Invalid FFMPEGPacket.encoding value: {encoding!r}")
    return primary


def _optional_epoch_sec_to_ns(sec: float | None, default: int) -> int:
    if sec is None:
        return default
    return int(sec * 1e9)


def _ffmpeg_input_demux_args_for_raw_bitstream(raw_path: str) -> list[str]:
    """
    FFMPEGPacket payloads are raw elementary streams (Annex B). Without an explicit bitstream
    demuxer, ffmpeg can mis-detect the format and write an invalid MP4 (players fail to open).

    - ``.hevc`` / ``.h265``: ``-f hevc`` (H.265/HEVC)
    - ``.h264`` / ``.avc``: ``-f h264`` (H.264/AVC)
    """
    ext = os.path.splitext(raw_path)[1].lower()
    if ext in (".hevc", ".h265", ".265"):
        return ["-f", "hevc"]
    if ext in (".h264", ".avc", ".264", ".h26l"):
        return ["-f", "h264"]
    return []


def _mux_raw_video_stream_to_mp4_cfr(raw_file: str, mp4_file: str, rate: float) -> int:
    """
    Mux a raw H.26x file written by FFMPEGPacket extraction into a CFR MP4 with stream copy.

    ``-f hevc`` / ``-f h264`` before ``-i`` is required for reliable HEVC/H.264 Annex B -> MP4;
    without it, ffmpeg may guess wrong and produce an unplayable file.
    ``rate`` is the per-topic container CFR (usually FFMPEGPacket.fps), not necessarily the dataset
    alignment tick rate.
    ``+faststart`` moves the moov atom for better player compatibility.
    """
    demux = _ffmpeg_input_demux_args_for_raw_bitstream(raw_file)
    cmd = [
        "ffmpeg",
        "-y",
        "-fflags",
        "+genpts+igndts",
        "-avoid_negative_ts",
        "make_zero",
        *demux,
        "-r",
        str(rate),
        "-i",
        raw_file,
        "-c:v",
        "copy",
        "-fps_mode",
        "cfr",
        "-movflags",
        "+faststart",
        mp4_file,
    ]
    logger.info("Running: %s", " ".join(cmd))
    proc = subprocess.run(cmd, pass_fds=inherited_fds(), check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        logger.error("ffmpeg failed with code %s", proc.returncode)
        if proc.stdout:
            logger.error("ffmpeg stdout:\n%s", proc.stdout.strip())
        if proc.stderr:
            logger.error("ffmpeg stderr:\n%s", proc.stderr.strip())
        return proc.returncode

    if os.path.exists(mp4_file):
        logger.info(
            "MP4 created: %s (size=%s bytes)",
            os.path.abspath(mp4_file),
            os.path.getsize(mp4_file),
        )
    else:
        logger.warning("MP4 missing after ffmpeg: %s", os.path.abspath(mp4_file))
        return 2
    return 0


def _assert_mp4_has_video_stream(mp4_path: Path, *, context: str) -> None:
    """Fail close to the ffmpeg operation if an MP4 is empty or has no video stream."""
    if not mp4_path.is_file():
        raise RuntimeError(f"{context}: MP4 missing: {mp4_path}")
    size = mp4_path.stat().st_size
    if size <= 0:
        raise RuntimeError(f"{context}: MP4 is empty: {mp4_path}")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, pass_fds=inherited_fds(), check=False, capture_output=True, text=True)
    if proc.returncode != 0 or "video" not in (proc.stdout or ""):
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"{context}: MP4 has no readable video stream: {mp4_path}"
            + (f"\nffprobe: {detail[:2000]}" if detail else "")
        )


_FFMPEG_ALLOWED_SNAP_FPS: tuple[int, ...] = (10, 15, 30)


_FFMPEG_MIN_VALID_FRAME_INTERVAL_NS = 5_000


_FFMPEG_MAX_TIMESTAMP_ESTIMATE_HZ = 240.0


_FFMPEG_MIN_REASONABLE_HZ = 0.2


_FFMPEG_MAX_REASONABLE_MSG_FPS = 120.0


_FFMPEG_MAX_REASONABLE_RECV_HZ = 200.0


_FFMPEG_FPS_MISMATCH_WARN_REL = 0.25


def _snap_hz_to_10_15_30(hz: float) -> int:
    """Map a measured rate to the nearest of {10, 15, 30}."""
    return min(_FFMPEG_ALLOWED_SNAP_FPS, key=lambda c: abs(float(c) - float(hz)))


def _estimate_fps_from_frame_timestamps_ns(topic: str, timestamps_ns: list[int]) -> tuple[int, float] | None:
    """
    Median inter-frame interval from up to 10 frame timestamps; return (snapped, raw_hz) with
    snapped in {10, 15, 30}. Use one **consistent** time base (all header stamps or all log recv in
    stream order); length >= 2.
    """
    if len(timestamps_ns) < 2:
        return None
    ts = [int(x) for x in timestamps_ns]
    deltas: list[int] = []
    for a, b in zip(ts, ts[1:], strict=False):
        d = b - a
        if d > 0:
            deltas.append(d)
    if not deltas:
        logger.warning(
            "Topic %r: no positive deltas between first frame timestamps; cannot estimate fps", topic
        )
        return None
    deltas.sort()
    med = deltas[len(deltas) // 2]
    # nanosecond stamps: absurdly small med implies bad/mixed time bases or corrupt data
    if med < _FFMPEG_MIN_VALID_FRAME_INTERVAL_NS:
        logger.warning(
            "Topic %r: median frame interval %d ns is too small (need consistent monotonic timestamps); skip estimate",
            topic,
            med,
        )
        return None
    raw_hz = 1e9 / float(med)
    if raw_hz > _FFMPEG_MAX_TIMESTAMP_ESTIMATE_HZ:
        logger.warning(
            "Topic %r: median-implied rate %.1f Hz > %.1f; timestamps may be mixed (header vs recv); skip estimate",
            topic,
            raw_hz,
            _FFMPEG_MAX_TIMESTAMP_ESTIMATE_HZ,
        )
        return None
    snapped = _snap_hz_to_10_15_30(raw_hz)
    return snapped, raw_hz


def _resolve_ffmpeg_cfr_r(
    topic: str,
    policy_rate: float,
    fps_per_msg: Counter,
    first_frame_timestamps_ns: list[int],
    emp_recv_hz: float | None,
) -> tuple[float, str]:
    """
    Per-camera ffmpeg ``-r``:

    1. **FFMPEGPacket.fps** (non-zero) — true fps from the message.
    2. If none / all zero — **old-format** warning, estimate from the first up to 10 frame
       timestamps, snap to **{10, 15, 30}**, log raw estimate and choice.
    3. Otherwise snap ``emp_recv`` to {10, 15, 30}, or snap ``policy_rate`` the same, with warnings.
    """
    if not fps_per_msg:
        logger.warning(
            "FFMPEGPacket has no `fps` in deserialized messages for %r (old-format / missing field). "
            "Will estimate from the first up to 10 frame timestamps, snapped to {10, 15, 30} for -r, or use fallbacks.",
            topic,
        )
    if fps_per_msg:
        positive = {k: v for k, v in fps_per_msg.items() if k is not None and int(k) > 0}
        if positive:
            mode_k, n_mode = max(positive.items(), key=lambda kv: kv[1])
            n_pos = sum(positive.values())
            if len(positive) > 1 or n_mode < n_pos * 0.99:
                logger.warning(
                    "FFMPEGPacket.fps not uniform on %r: %s; using %d for most packets (%d/%d)",
                    topic,
                    dict(fps_per_msg),
                    int(mode_k),
                    n_mode,
                    n_pos,
                )
            f = float(int(mode_k))
            if _FFMPEG_MIN_REASONABLE_HZ <= f <= _FFMPEG_MAX_REASONABLE_MSG_FPS:
                if (
                    emp_recv_hz is not None
                    and _FFMPEG_MIN_REASONABLE_HZ <= emp_recv_hz <= _FFMPEG_MAX_REASONABLE_RECV_HZ
                ):
                    rel = abs(emp_recv_hz - f) / max(f, 0.1)
                    if rel > _FFMPEG_FPS_MISMATCH_WARN_REL:
                        logger.warning(
                            "FFMPEGPacket.fps=%.2f vs recv-empirical=%.2f (rel=%.0f%%) for %r; using message fps",
                            f,
                            emp_recv_hz,
                            rel * 100.0,
                            topic,
                        )
                return f, "FFMPEGPacket.fps"
            logger.warning(
                "FFMPEGPacket.fps=%.2f not in [%.1f,%.1f] for %r; will try old-bag timestamp estimate or fallbacks",
                f,
                _FFMPEG_MIN_REASONABLE_HZ,
                _FFMPEG_MAX_REASONABLE_MSG_FPS,
                topic,
            )
        else:
            logger.warning(
                "FFMPEGPacket has no usable `fps` for topic %r (old-format / pre-fps field, or all zeros). "
                "Will estimate from the first up to 10 frame timestamps, snapped to {10, 15, 30}.",
                topic,
            )

    est = _estimate_fps_from_frame_timestamps_ns(topic, first_frame_timestamps_ns)
    if est is not None:
        snapped, raw_hz = est
        if len(first_frame_timestamps_ns) < 10:
            logger.info(
                "Topic %r: only %d frame timestamps available; median rate ≈ %.2f Hz → ffmpeg -r %d (chose from %s)",
                topic,
                len(first_frame_timestamps_ns),
                raw_hz,
                snapped,
                _FFMPEG_ALLOWED_SNAP_FPS,
            )
        else:
            logger.info(
                "Topic %r: from first 10 frame timestamps, median rate ≈ %.2f Hz → ffmpeg -r %d (chose from %s)",
                topic,
                raw_hz,
                snapped,
                _FFMPEG_ALLOWED_SNAP_FPS,
            )
        return float(snapped), "mcap_first_frames_10_15_30"

    if emp_recv_hz is not None and _FFMPEG_MIN_REASONABLE_HZ <= emp_recv_hz <= _FFMPEG_MAX_REASONABLE_RECV_HZ:
        s = _snap_hz_to_10_15_30(emp_recv_hz)
        logger.warning(
            "Topic %r: using recv-empirical %.2f Hz → ffmpeg -r %d (snapped to %s; fallback, no message fps and insufficient timestamps)",
            topic,
            emp_recv_hz,
            s,
            _FFMPEG_ALLOWED_SNAP_FPS,
        )
        return float(s), "recv_snapped_10_15_30"
    if emp_recv_hz is not None:
        logger.warning(
            "Topic %r: recv-empirical %.2f Hz implausible; using policy and snapping to %s",
            topic,
            emp_recv_hz,
            _FFMPEG_ALLOWED_SNAP_FPS,
        )
    s_pol = _snap_hz_to_10_15_30(float(policy_rate))
    logger.warning(
        "Topic %r: ffmpeg -r = %d (snapped from policy rate %.4f; last-resort)",
        topic,
        s_pol,
        float(policy_rate),
    )
    return float(s_pol), "policy_snapped_10_15_30"


def extract_ffmpeg_topic_to_mp4(
    bag_path: str | Path,
    topic: str,
    output_mp4: str | Path,
    rate: float,
    *,
    timestamp_file: str | Path | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    cleanup_raw: bool = True,
) -> tuple[int, float]:
    """
    Compatibility wrapper around :func:`extract_ffmpeg_topics_to_mp4` for callers that extract one topic.

    Keeping single-topic extraction as a thin wrapper prevents fps/timestamp/sidecar behavior from
    drifting away from the multi-topic path used by the main converter.
    """
    out_mp4 = _normalize_mp4_output_path(str(output_mp4))
    ts_path = Path(timestamp_file) if timestamp_file is not None else Path(out_mp4[:-4] + ".timestamps.txt")
    result = extract_ffmpeg_topics_to_mp4(
        bag_path,
        {topic: (Path(out_mp4), ts_path)},
        rate,
        start_time=start_time,
        end_time=end_time,
        cleanup_raw=cleanup_raw,
    )
    return result.get(topic, (4, 0.0))


@dataclass
class _FfmpegTopicExtractState:
    topic: str
    output_mp4: Path
    timestamp_file: Path
    out_base: str
    packet_count: int = 0
    first_recv_ns: int | None = None
    last_recv_ns: int | None = None
    first_frame_recv_ns: list[int] = field(default_factory=list)
    first_frame_header_ns: list[int] = field(default_factory=list)
    fps_per_msg: Counter = field(default_factory=Counter)
    raw_file: str = ""
    raw_fp: BinaryIO | None = None
    ts_fp: TextIO | None = None

    def close(self) -> None:
        if self.raw_fp is not None:
            self.raw_fp.close()
            self.raw_fp = None
        if self.ts_fp is not None:
            self.ts_fp.close()
            self.ts_fp = None


def _first_frame_timestamps_for_fps_estimate(state: _FfmpegTopicExtractState) -> list[int]:
    n_head = len(state.first_frame_header_ns)
    n_recv = len(state.first_frame_recv_ns)
    if n_recv >= 2 and n_head == n_recv and all(state.first_frame_header_ns[i] > 0 for i in range(n_recv)):
        return list(state.first_frame_header_ns)
    if n_recv >= 2 and n_head == n_recv and any(state.first_frame_header_ns[i] <= 0 for i in range(n_recv)):
        logger.info(
            "Topic %r: some of the first %d frames have header.stamp=0; using MCAP log time for fps estimate (not mixed with header).",
            state.topic,
            n_recv,
        )
    return list(state.first_frame_recv_ns)


def _finalize_ffmpeg_topic_extract_state(
    state: _FfmpegTopicExtractState,
    *,
    rate: float,
    cleanup_raw: bool,
) -> tuple[int, float]:
    logger.info("Processed %d FFMPEGPacket messages from bag for topic %r", state.packet_count, state.topic)
    if state.packet_count == 0 or not state.raw_file:
        logger.warning("No FFMPEGPacket data for topic %r; no MP4 created.", state.topic)
        return 4, 0.0

    span_s = 0.0
    emp_recv: float | None = None
    if state.packet_count >= 2 and state.first_recv_ns is not None and state.last_recv_ns is not None:
        span_s = (state.last_recv_ns - state.first_recv_ns) * 1e-9
        if span_s > 1e-6:
            emp_recv = float(state.packet_count) / span_s
        else:
            logger.warning(
                "FFMPEG recv span too small (%.4fs) for %r; will fall back to message fps or policy",
                span_s,
                state.topic,
            )

    cfr_mux_fps, cfr_source = _resolve_ffmpeg_cfr_r(
        state.topic,
        float(rate),
        state.fps_per_msg,
        _first_frame_timestamps_for_fps_estimate(state),
        emp_recv,
    )

    logger.info(
        "FFMPEG CFR -r: %.4f Hz (source=%s) for %r (packets=%d, recv span=%.4fs, policy=%.4f)",
        cfr_mux_fps,
        cfr_source,
        state.topic,
        state.packet_count,
        span_s,
        float(rate),
    )

    rc = _mux_raw_video_stream_to_mp4_cfr(state.raw_file, str(state.output_mp4), cfr_mux_fps)
    if rc != 0:
        return rc, 0.0
    _assert_mp4_has_video_stream(state.output_mp4, context=f"ffmpeg mux {state.topic}")

    if cleanup_raw:
        try:
            os.remove(state.raw_file)
        except OSError:
            logger.warning("Failed to remove temporary raw file: %s", state.raw_file)
    try:  # noqa: SIM105 - preserve legacy best-effort sidecar semantics
        Path(state.out_base + ".cfr_mux_fps.txt").write_text(f"{cfr_mux_fps:.12g}\n", encoding="utf-8")
    except OSError:
        pass
    return 0, cfr_mux_fps


def extract_ffmpeg_topics_to_mp4(
    bag_path: str | Path,
    topic_outputs: dict[str, tuple[Path, Path]],
    rate: float,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    cleanup_raw: bool = True,
) -> dict[str, tuple[int, float]]:
    """
    Extract multiple FFMPEGPacket topics in one MCAP pass.

    ``topic_outputs`` maps ROS topic -> (output_mp4, timestamp_sidecar). Each topic is muxed with
    its own resolved CFR ``-r`` (from FFMPEGPacket.fps or fallbacks) and an on-disk timestamp
    sidecar used later for frame-index based episode trims.
    """
    if rate <= 0:
        raise ValueError("rate must be > 0")

    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise ImportError("FFMPEGPacket extraction requires rosbags (pip install rosbags).") from exc

    if not topic_outputs:
        return {}

    start_ns = _optional_epoch_sec_to_ns(start_time, -sys.maxsize)
    end_ns = _optional_epoch_sec_to_ns(end_time, sys.maxsize)
    paths = mcap_paths_for_bag(bag_path)
    results: dict[str, tuple[int, float]] = {}
    states: dict[str, _FfmpegTopicExtractState] = {}

    logger.info("FFMPEG multi-extract bag=%s topics=%d rate_hint=%s", bag_path, len(topic_outputs), rate)
    try:
        with AnyReader(paths) as reader:
            conn_to_topic: dict[int, str] = {}
            conns: list[Any] = []
            matched_topics: set[str] = set()
            for conn in reader.connections:
                for topic in topic_outputs:
                    if topic_name_matches(conn.topic, topic):
                        conn_to_topic[id(conn)] = topic
                        conns.append(conn)
                        matched_topics.add(topic)
                        break

            missing = [topic for topic in topic_outputs if topic not in matched_topics]
            if missing:
                listed = sorted({c.topic for c in reader.connections})
                preview = listed[:20]
                more = f" ... (+{len(listed) - 20} more)" if len(listed) > 20 else ""
                logger.warning("FFMPEG topic(s) not found in bag: %s", missing)
                if listed:
                    logger.info("Bag has %d topic(s), e.g.: %s%s", len(listed), preview, more)
                for topic in missing:
                    results[topic] = (3, 0.0)

            if not conns:
                return results

            for topic in sorted(matched_topics):
                output_mp4, timestamp_file = topic_outputs[topic]
                out_mp4 = Path(_normalize_mp4_output_path(str(output_mp4)))
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                ts_path = Path(timestamp_file)
                ts_path.parent.mkdir(parents=True, exist_ok=True)
                st = _FfmpegTopicExtractState(
                    topic=topic,
                    output_mp4=out_mp4,
                    timestamp_file=ts_path,
                    out_base=str(out_mp4)[:-4],
                )
                st.ts_fp = open(ts_path, "w", encoding="utf-8")  # noqa: SIM115 - closed by per-topic state
                states[topic] = st

            t_ff0 = time.perf_counter()
            t_ff_log = t_ff0
            total_packets = 0
            for conn, t_recv_ns, rawdata in reader.messages(connections=conns):
                topic = conn_to_topic.get(id(conn))
                if topic is None:
                    # Defensive fallback for rosbags versions that may yield equivalent but non-identical objects.
                    topic = next((t for t in states if topic_name_matches(conn.topic, t)), None)
                if topic is None or topic not in states:
                    continue
                if t_recv_ns < start_ns or t_recv_ns > end_ns:
                    continue

                st = states[topic]
                if st.first_recv_ns is None:
                    st.first_recv_ns = int(t_recv_ns)
                st.last_recv_ns = int(t_recv_ns)
                msg = reader.deserialize(rawdata, conn.msgtype)
                stamp = getattr(getattr(msg, "header", None), "stamp", None)
                t_header_ns = (
                    int(getattr(stamp, "sec", 0)) * 1_000_000_000 + int(getattr(stamp, "nanosec", 0))
                    if stamp is not None
                    else 0
                )
                if len(st.first_frame_recv_ns) < 10:
                    st.first_frame_recv_ns.append(int(t_recv_ns))
                    st.first_frame_header_ns.append(int(t_header_ns))
                f_dec = getattr(msg, "fps", None)
                if f_dec is not None:
                    try:  # noqa: SIM105 - ignore malformed optional FPS hints
                        st.fps_per_msg[int(f_dec)] += 1
                    except (TypeError, ValueError):
                        pass
                if st.raw_fp is None:
                    codec = _codec_from_ffmpeg_packet_encoding(getattr(msg, "encoding", ""))
                    st.raw_file = f"{st.out_base}.{codec}"
                    logger.info("Writing raw elementary stream for %r: %s", topic, st.raw_file)
                    st.raw_fp = open(st.raw_file, "wb")  # noqa: SIM115 - closed by per-topic state

                payload = bytes(getattr(msg, "data", b""))
                st.raw_fp.write(payload)
                pts = int(getattr(msg, "pts", 0))
                if st.ts_fp is None:
                    raise RuntimeError(
                        f"Internal error: timestamp sidecar is not open for FFMPEG topic {topic!r}."
                    )
                st.ts_fp.write(f"{st.packet_count} {pts} {t_header_ns} {int(t_recv_ns)}\n")
                st.packet_count += 1
                total_packets += 1
                now_ff = time.perf_counter()
                if (
                    total_packets % _FFMPEG_PACKET_LOG_INTERVAL == 0
                    or (now_ff - t_ff_log) >= _BAG_PROGRESS_TIME_SEC
                ):
                    logger.info(
                        "  FFMPEG multi-extract: packets=%d elapsed=%.1fs per-topic=%s",
                        total_packets,
                        now_ff - t_ff0,
                        {k: v.packet_count for k, v in states.items()},
                    )
                    t_ff_log = now_ff
    finally:
        for st in states.values():
            st.close()

    for topic, st in states.items():
        if topic not in results:
            results[topic] = _finalize_ffmpeg_topic_extract_state(
                st, rate=float(rate), cleanup_raw=cleanup_raw
            )
    return results


class Mp4RgbFrameCache:
    """Sample RGB frames from a CFR mp4 produced by FFMPEGPacket extract + ffmpeg mux (in this module)."""

    def __init__(
        self,
        mp4_path: Path,
        fps: float,
        t0_ns: int,
        *,
        timestamp_rows: Sequence[tuple[int, int, int, int]] | None = None,
        alignment_clock: str = "receive",
    ):
        cv2 = _get_cv2()
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(str(mp4_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video for frame sampling: {mp4_path}")
        self._fps = float(fps)
        self._t0_ns = int(t0_ns)
        if alignment_clock not in {"receive", "source"}:
            raise ValueError("alignment_clock must be 'receive' or 'source'")
        self._timestamps_ns: list[int] = []
        if timestamp_rows:
            column = 3 if alignment_clock == "receive" else 2
            fallback = 2 if column == 3 else 3
            for row in timestamp_rows:
                value = int(row[column])
                if value <= 0:
                    value = int(row[fallback])
                if value > 0:
                    self._timestamps_ns.append(value)
            if self._timestamps_ns and any(
                current < previous
                for previous, current in zip(self._timestamps_ns, self._timestamps_ns[1:], strict=False)
            ):
                raise ValueError("FFMPEG camera timestamps must be monotonic for causal alignment")
        self._frame_count = max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self._last_idx: int | None = None
        self._last_rgb: np.ndarray | None = None

    def frame_rgb_at(self, tick_ns: int) -> np.ndarray:
        if self._frame_count <= 0:
            raise RuntimeError("Video has no frames.")
        if self._timestamps_ns:
            import bisect

            idx = bisect.bisect_right(self._timestamps_ns, int(tick_ns)) - 1
            idx = max(0, idx)
        else:
            idx = int(np.floor((int(tick_ns) - self._t0_ns) * self._fps / 1e9))
        idx = max(0, min(idx, self._frame_count - 1))
        if self._last_idx == idx and self._last_rgb is not None:
            return self._last_rgb
        if self._last_idx is None or idx != self._last_idx + 1:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame index {idx} from mp4")
        self._last_idx = idx
        self._last_rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        return self._last_rgb

    def age_ns_at(self, tick_ns: int) -> int:
        """Age of the causal source frame selected for ``tick_ns``."""
        if self._timestamps_ns:
            import bisect

            idx = bisect.bisect_right(self._timestamps_ns, int(tick_ns)) - 1
            return -1 if idx < 0 else int(tick_ns) - self._timestamps_ns[idx]
        idx = int(np.floor((int(tick_ns) - self._t0_ns) * self._fps / 1e9))
        return -1 if idx < 0 else max(0, int(tick_ns) - (self._t0_ns + int(idx * 1e9 / self._fps)))

    def close(self) -> None:
        self._cap.release()


def probe_mp4_first_frame_shape(mp4_path: Path) -> tuple[int, int, int]:
    cv2 = _get_cv2()
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {mp4_path} for shape probe")
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"No frames readable from {mp4_path}")
        h, w = frame.shape[:2]
        return (int(h), int(w), 3)
    finally:
        cap.release()


def _read_ffmpeg_extraction_timestamp_rows(
    ts_path: Path,
) -> list[tuple[int, int, int, int]]:
    """
    Lines from extract_ffmpeg_topic_to_mp4: ``<packet_idx> <pts> <t_header_ns> <t_recv_ns>``.
    """
    if not ts_path.is_file():
        logger.warning("FFMPEG timestamp sidecar missing: %s", ts_path)
        return []
    rows: list[tuple[int, int, int, int]] = []
    try:
        with ts_path.open("r", encoding="utf-8", errors="replace") as handle:
            bad_lines = 0
            for line in handle:
                parts = line.split()
                if len(parts) < 4:
                    bad_lines += 1
                    continue
                try:
                    rows.append(
                        (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])),
                    )
                except ValueError:
                    bad_lines += 1
                    continue
    except OSError as exc:
        logger.warning("Failed to read FFMPEG timestamp sidecar %s: %s", ts_path, exc)
        return []
    if bad_lines:
        logger.warning("Ignored %d malformed row(s) in FFMPEG timestamp sidecar %s", bad_lines, ts_path)
    return rows


def _cfr_mp4_inclusive_index_range_for_episode(
    rows: list[tuple[int, int, int, int]],
    ep_start_ns: int,
    ep_end_ns: int,
    alignment_clock: str = "receive",
) -> tuple[int, int] | None:
    """
    CFR remux N packets into an MP4 of duration N/fps; container time is *not* the ROS stamp span.
    So we must trim by the packet (frame) index range whose timestamps fall in the episode window,
    not by ``(ep_start - t0) / 1e9`` (that can be orders of magnitude larger than the file duration).

    Packets that overlap the window use the same clock as frame alignment.
    """
    if not rows or ep_end_ns < ep_start_ns:
        return None

    def _span(field: int) -> tuple[int, int]:
        times = [r[field] for r in rows]
        return (min(times), max(times)) if times else (0, 0)

    if alignment_clock not in {"receive", "source"}:
        raise ValueError("alignment_clock must be 'receive' or 'source'")
    h_min, h_max = _span(2)
    receive_min, receive_max = _span(3)
    source_available = h_max > 0 or h_min > 0
    receive_available = receive_max > 0 or receive_min > 0
    preferred = 3 if alignment_clock == "receive" else 2
    fallback = 2 if preferred == 3 else 3
    columns = [preferred, fallback]
    if not (receive_available if preferred == 3 else source_available):
        columns = [fallback]
    for col in columns:
        idxs: list[int] = []
        for r in rows:
            t = int(r[col])
            if ep_start_ns <= t <= ep_end_ns:
                idxs.append(int(r[0]))
        if idxs:
            return (min(idxs), max(idxs))
    return None


def trim_mp4_segment_stream_copy(
    src_mp4: Path,
    dst_mp4: Path,
    *,
    stream_t0_ns: int,
    ep_start_ns: int,
    ep_end_ns: int,
    fps: float,
    packet_timestamp_file: Path | None = None,
    packet_timestamp_rows: Sequence[tuple[int, int, int, int]] | None = None,
    alignment_clock: str = "receive",
) -> None:
    """
    Cut a time slice for episode ``[ep_start_ns, ep_end_ns]`` out of a CFR MP4 from FFMPEGPacket extract.

    ``fps`` is the **container CFR** of ``src`` (``-r`` used at mux for that topic), not necessarily the
    dataset / policy control frequency.

    When ``packet_timestamp_rows`` (preferred) or ``packet_timestamp_file`` (``*_timestamps.txt``)
    is available, trim uses **inclusive frame indices** derived from per-packet times. The CFR mux is
    **not** a wall-clock remapping of the bag, so do **not** seek by ``(ep_start - stream_t0) / 1e9``
    in the container; that can seek past the end of a short N/fps file and produce an MP4 with no
    video stream.

    Without a timestamp file, the legacy (wall-clock) formula is used (best-effort for old caches).
    """
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    ss: float
    dur: float
    rows: list[tuple[int, int, int, int]] = []
    if packet_timestamp_rows is not None:
        rows = list(packet_timestamp_rows)
    elif packet_timestamp_file is not None:
        rows = _read_ffmpeg_extraction_timestamp_rows(packet_timestamp_file)
    idx_range = None
    if rows:
        idx_range = _cfr_mp4_inclusive_index_range_for_episode(
            rows, ep_start_ns, ep_end_ns, alignment_clock=alignment_clock
        )
    if idx_range is not None and rows:
        i0, i1 = idx_range
        rel0 = int(i0) - int(rows[0][0])
        rel1 = int(i1) - int(rows[0][0])
        if rel0 < 0 or rel1 < 0:
            logger.warning(
                "CFR trim: unexpected idx range vs file (i0=%s i1=%s first_row_idx=%s); clamping",
                i0,
                i1,
                rows[0][0],
            )
            rel0 = max(0, rel0)
            rel1 = max(rel0, rel1)
        n_frames = max(0, rel1 - rel0 + 1)
        ss = max(0.0, float(rel0)) / max(fps, 1e-6)
        dur = n_frames / max(fps, 1e-6)
        n_pk = int(rows[-1][0]) - int(rows[0][0]) + 1
        logger.info(
            "CFR trim from timestamp index: frames [%d, %d] in file range [%d, %d] (t=%.4fs) (~%d pkts)",
            i0,
            i1,
            int(rows[0][0]),
            int(rows[-1][0]),
            dur,
            n_pk,
        )
    else:
        if packet_timestamp_file is not None and not rows:
            logger.warning(
                "Missing or empty packet timestamp file %s; using wall-clock trim (may be wrong for CFR mux).",
                packet_timestamp_file,
            )
        elif packet_timestamp_file is not None and rows and idx_range is None:
            raise RuntimeError(
                f"Episode [{ep_start_ns}, {ep_end_ns}] (ns) does not overlap any FFMPEG packet in "
                f"{packet_timestamp_file} (tried header and receive time). Check bag / alignment time bases."
            )
        # Legacy: wall-clock from stream_t0 (fragile for CFR; kept for old caches with no .timestamps.txt).
        ss = max(0.0, (ep_start_ns - stream_t0_ns) / 1e9)
        dur = max(0.0, (ep_end_ns - ep_start_ns) / 1e9) + 1.0 / max(fps, 1e-6)
        n_frames = len(rows) if rows else 0
        if n_frames > 0:
            file_dur = n_frames / max(fps, 1e-6)
            if ss >= file_dur - 1e-9:
                raise RuntimeError(
                    f"Trim start {ss:.3f}s is past CFR file duration {file_dur:.3f}s (from {packet_timestamp_file}); "
                    "wall-clock seek does not match CFR remux. Regenerate with per-packet timestamp sidecar."
                )
            if ss + dur > file_dur + 1e-6:
                dur = max(0.0, file_dur - ss)
                logger.info("Clamped trim duration to end of file (CFR), dur=%.6f", dur)
    # Seek *after* -i: more reliable timestamps for HEVC stream-copy than -ss before -i.
    cmd = [
        "ffmpeg",
        "-y",
        "-fflags",
        "+genpts",
        "-i",
        str(src_mp4),
        "-ss",
        f"{ss:.6f}",
        "-t",
        f"{dur:.6f}",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    logger.info("Trim episode segment (stream copy): %s", " ".join(cmd))
    proc = subprocess.run(cmd, pass_fds=inherited_fds(), check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        logger.error("ffmpeg trim failed (%s): %s", proc.returncode, (proc.stderr or "").strip()[:2000])
        raise RuntimeError(f"ffmpeg trim failed for {src_mp4}")
    _assert_mp4_has_video_stream(dst_mp4, context=f"ffmpeg trim {src_mp4.name}")
