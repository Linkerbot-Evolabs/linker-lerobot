"""Validate a mock hardware identity without importing device or model libraries."""

from __future__ import annotations

import importlib.util
from pathlib import Path

source = Path(__file__).resolve().parents[2] / "src/linker_lerobot/hardware_contract.py"
spec = importlib.util.spec_from_file_location("hardware_contract_example", source)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)

hardware = {
    "sides": ["right"],
    "arms": {"right": {"joint_names": ["joint_1", "joint_2"], "mock": True}},
    "hands": {},
}
assert contract.validate_hardware(hardware) == ["right_arm.joint_1.pos", "right_arm.joint_2.pos"]
assert contract.digest(hardware) == contract.digest(dict(reversed(list(hardware.items()))))
try:
    contract.validate_hardware({**hardware, "sides": ["left"]})
except ValueError:
    pass
else:
    raise AssertionError("A mismatched side must be rejected")
print("Mock hardware contract accepted; mismatched side rejected.")
