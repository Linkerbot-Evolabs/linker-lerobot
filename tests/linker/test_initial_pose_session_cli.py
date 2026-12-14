"""CLI ownership routing must never fall back to direct control after delegation."""

import io
import json
from urllib.error import URLError

import pytest

from linker_lerobot.scripts import right_initial_pose as initial


def setup_cli(tmp_path):
    (tmp_path / "station.json").write_text(json.dumps({"ui_port": 18899}))
    path = tmp_path / "right_initial_pose.json"
    args = initial.build_parser().parse_args(["restore", "--station", str(tmp_path)])
    state = {
        "state": "teleop",
        "session_id": "session-a",
        "initial_pose": {"station": str(tmp_path), "path": str(path), "operation_id": "", "busy": False},
    }
    return args, path, state


def test_cli_delegates_station_and_waits_for_own_result(tmp_path, monkeypatch, capsys):
    args, path, state = setup_cli(tmp_path)
    requests = []

    def urlopen(request, timeout):
        if request.data:
            body = json.loads(request.data)
            requests.append(body)
            assert body["expected_session_id"] == "session-a"
            assert body["operation"] == "restore"
            state["initial_pose"].update(operation_id="operation-a", message="实测反馈确认", stage="idle")
            value = state["initial_pose"]
        else:
            value = state
        return io.BytesIO(json.dumps(value).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    assert initial.session_operation(args, tmp_path, path)
    assert len(requests) == 1
    assert requests[0]["velocity_scale"] == 0.2
    assert requests[0]["acceleration_scale"] == 0.5
    assert "实测反馈确认" in capsys.readouterr().out


@pytest.mark.parametrize("change", ["station", "path", "old_server"])
def test_cli_refuses_wrong_station_file_or_old_service(tmp_path, monkeypatch, change):
    args, path, state = setup_cli(tmp_path)
    if change == "old_server":
        state.pop("initial_pose")
    else:
        state["initial_pose"][change] = "/other"

    def urlopen(request, timeout):
        assert request.data is None, "must not send a motion request"
        return io.BytesIO(json.dumps(state).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises((ValueError, RuntimeError)):
        initial.session_operation(args, tmp_path, path)


def test_cli_network_loss_after_acceptance_does_not_fall_back(tmp_path, monkeypatch):
    args, path, state = setup_cli(tmp_path)
    accepted = []

    def urlopen(request, timeout):
        if request.data:
            body = json.loads(request.data)
            accepted.append(body)
            if body["operation"] == "cancel":
                assert body["expected_operation_id"] == "operation-a"
                return io.BytesIO(b"{}")
            return io.BytesIO(b'{"operation_id": "operation-a"}')
        if accepted:
            raise URLError("lost service")
        return io.BytesIO(json.dumps(state).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(URLError):
        initial.session_operation(args, tmp_path, path)
    assert [body["operation"] for body in accepted] == ["restore", "cancel"]


def test_right_cli_selects_right_file_after_left_operation(tmp_path, monkeypatch):
    args, path, state = setup_cli(tmp_path)
    state["initial_pose"].update(
        side="left",
        path=str(tmp_path / "left_initial_pose.json"),
        sides={"right": {"path": str(path)}},
    )

    def urlopen(request, timeout):
        if request.data:
            body = json.loads(request.data)
            assert body["side"] == "right" and body["operation"] == "restore"
            state["initial_pose"].update(side="right", operation_id="right-operation", stage="idle")
            value = state["initial_pose"]
        else:
            value = state
        return io.BytesIO(json.dumps(value).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    assert initial.session_operation(args, tmp_path, path)
