"""Packaged fixtures for hardware-free operation."""

from importlib.resources import files


def mock_arm_urdf() -> str:
    return str(files(__package__).joinpath("arm7.urdf"))


def ar507_right_tcp_urdf() -> str:
    """Manufacturer AR5_07 FK/IK with right-arm-base coordinates and native TCP."""
    return str(files(__package__).joinpath("ar507_right_tcp.urdf"))


def ar507_left_tcp_urdf() -> str:
    """Manufacturer AR5_07 FK/IK with left-arm-base coordinates and native TCP."""
    return str(files(__package__).joinpath("ar507_left_tcp.urdf"))


def ar507_dual_driver_urdf() -> str:
    """Both native joint chains with nominal workcell mounts; use per-side models for IK."""
    return str(files(__package__).joinpath("ar507_dual_driver.urdf"))
