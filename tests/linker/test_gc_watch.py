"""GC collection diagnostics: CPU vs wall time, freed objects and the triggering stack."""

import gc

from linker_lerobot import gc_watch


def _make_cycles(n):
    for _ in range(n):
        node = {}
        node["self"] = node


def test_window_reports_slowest_collection_with_cpu_time_and_trigger_stack():
    gc_watch.install()
    gc_watch.take_window()
    _make_cycles(100)
    gc.collect(0)

    window = gc_watch.take_window()
    slowest = window["gc_window_slowest"]
    assert window["gc_window_count"] >= 1 and window["gc_window_total_ms"] >= slowest["ms"]
    assert slowest["generation"] == 0 and slowest["collected"] >= 100
    assert slowest["cpu_ms"] >= 0 and slowest["thread"] == "MainThread"
    assert any("test_window_reports_slowest_collection" in frame for frame in slowest["stack"])
    assert gc_watch.take_window()["gc_window_slowest"] is None  # reset per window

    evidence = gc_watch.evidence()
    assert evidence["gc_last_cpu_ms"] is not None and evidence["gc_last_collected"] is not None
