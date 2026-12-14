"""Pure helpers for Recorder output paths."""

import os
from datetime import datetime
from pathlib import Path


def generate_output_dir(base_dir=None, name_suffix=None):
    base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parents[3] / "data"
    now = datetime.now()
    recording_date = now.strftime("%Y%m%d")
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    dir_name = f"{timestamp}_{os.uname().nodename}"
    if name_suffix:
        dir_name += f"_{name_suffix}"
    return str(base_dir / recording_date / dir_name)
