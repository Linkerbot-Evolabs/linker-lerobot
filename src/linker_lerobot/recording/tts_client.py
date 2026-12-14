#!/usr/bin/env python3
"""tts_client.py — 复用 tools/local_tts 语音播报 (POST /v1/tts, ffplay 播放)。

后台线程执行, 失败只经 on_error 报警, 绝不阻塞或抛出到调用方 (录制主流程不应被语音功能拖垮)。
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

_PLAYBACK_LOCK = threading.Lock()


def _synthesize_and_play(text: str, base_url: str, timeout: float, on_error) -> None:
    try:
        body = json.dumps({"text": text, "format": "wav"}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/tts", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            audio_bytes = resp.read()
    except Exception as e:
        on_error(f"tts synthesis failed: {e}")
        return

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        with _PLAYBACK_LOCK:
            proc = subprocess.run(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", tmp_path],
                capture_output=True,
            )
        if proc.returncode != 0:
            on_error(f"ffplay playback failed: {proc.stderr.decode(errors='replace')[:200]}")
    except Exception as e:
        on_error(f"tts playback failed: {e}")
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)


def announce_async(
    text: str,
    base_url: str,
    timeout: float = 5.0,
    on_error=lambda msg: None,
) -> None:
    """后台线程合成并播放 text, 立即返回。"""
    threading.Thread(
        target=_synthesize_and_play, args=(text, base_url, timeout, on_error), daemon=True
    ).start()
