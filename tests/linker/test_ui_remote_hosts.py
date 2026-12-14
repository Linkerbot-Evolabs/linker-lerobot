"""Remote bindings must name the Host headers they accept."""

from linker_lerobot.scripts.ui import remote_allowed_hosts


def test_concrete_remote_bind_adds_its_own_host():
    assert remote_allowed_hosts("203.0.113.10") == ["203.0.113.10"]


def test_concrete_ipv6_bind_is_bracketed():
    assert remote_allowed_hosts("2001:db8::1") == ["[2001:db8::1]"]


def test_explicit_ipv6_hosts_are_bracketed():
    assert remote_allowed_hosts("0.0.0.0", ["2001:db8::1"], "[2001:db8::2]") == [
        "[2001:db8::1]",
        "[2001:db8::2]",
    ]


def test_wildcard_bind_requires_explicit_hosts():
    assert remote_allowed_hosts("0.0.0.0") == []
    assert remote_allowed_hosts("::") == []


def test_explicit_and_environment_hosts_are_merged():
    assert remote_allowed_hosts("0.0.0.0", ["robot-workstation.example"], "robot.example,203.0.113.10") == [
        "robot-workstation.example",
        "robot.example",
        "203.0.113.10",
    ]


def test_duplicate_hosts_are_removed_in_order():
    assert remote_allowed_hosts("robot.example", ["robot.example"], "robot.example") == ["robot.example"]
