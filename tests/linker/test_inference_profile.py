"""Accounting tests: profiling must not double-count nested work or GPU overlap."""

import pytest

from linker_lerobot.inference_profile import interval_union_us, summarize_spans, summarize_trace


def test_nested_spans_subtract_only_direct_children():
    spans = [
        {"id": 0, "parent": None, "name": "model", "cpu_ms": 100, "stream_ms": 90},
        {"id": 1, "parent": 0, "name": "loop", "cpu_ms": 80, "stream_ms": 70},
        {"id": 2, "parent": 1, "name": "vjp", "cpu_ms": 20, "stream_ms": 15},
        {"id": 3, "parent": 1, "name": "vjp", "cpu_ms": 25, "stream_ms": 20},
    ]
    result = summarize_spans(spans)
    assert result["model"]["self_stream_ms"] == 20
    assert result["loop"]["self_stream_ms"] == 35
    assert result["vjp"]["stream_ms"] == 35
    assert result["vjp"]["count"] == 2
    assert sum(row["self_stream_ms"] for row in result.values()) == 90


def test_invalid_span_hierarchy_fails():
    with pytest.raises(ValueError, match="Missing"):
        summarize_spans([{"id": 0, "parent": 99, "name": "model", "cpu_ms": 1, "stream_ms": 1}])
    with pytest.raises(ValueError, match="exceed"):
        summarize_spans(
            [
                {"id": 0, "parent": None, "name": "model", "cpu_ms": 1, "stream_ms": 1},
                {"id": 1, "parent": 0, "name": "child", "cpu_ms": 2, "stream_ms": 2},
            ]
        )


def test_device_activity_uses_union_not_sum():
    assert interval_union_us([(0, 10), (5, 15), (6, 7), (20, 25)]) == 20
    result = summarize_trace(
        [
            {"ph": "X", "cat": "kernel", "name": "gemm", "ts": 0, "dur": 10, "args": {"device": 0}},
            {"ph": "X", "cat": "kernel", "name": "gemm", "ts": 5, "dur": 10, "args": {"device": 0}},
            {"ph": "X", "cat": "gpu_memcpy", "name": "copy", "ts": 20, "dur": 5},
            {"ph": "X", "cat": "cpu_op", "name": "wait", "ts": 0, "dur": 100},
        ]
    )
    assert result["activity_fraction"] == 0.8
    assert result["activity_union_ms"] == 0.02
    assert result["envelope_without_recorded_activity_ms"] == 0.005
    assert result["top_kernels"][0]["duration_ms"] == 0.02


def test_empty_and_multiple_device_traces():
    assert summarize_trace([])["activity_fraction"] is None
    with pytest.raises(ValueError, match="one CUDA device"):
        summarize_trace(
            [
                {"ph": "X", "cat": "kernel", "name": "gemm", "ts": 0, "dur": 10, "args": {"device": d}}
                for d in [0, 1]
            ]
        )
