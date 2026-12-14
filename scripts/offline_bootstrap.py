"""Load this checkout's stdlib guard before importing a baseline or ML libraries."""

import importlib.util
import sys
from pathlib import Path


def offline_guard(label):
    name = "linker_lerobot.runtime_resources"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "src/linker_lerobot/runtime_resources.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    module = sys.modules[name]
    lease = module.compute_lease(label)
    try:
        module.lower_worker_priority()
    except BaseException:
        lease.release()
        raise
    return lease
