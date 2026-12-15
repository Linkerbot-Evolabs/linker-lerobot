"""The unified station namespaces the simulator API and streams existing replay files."""

import json

import pytest

from linker_lerobot.web.app import create_app


def test_simulation_tools_share_the_station_origin(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "simulation.toml"
    keys = [
        "urdf",
        "data_root",
        "output_root",
        "base_checkpoint",
        "tuned_checkpoint",
        "dataset_info",
        "tokenizer",
    ]
    old_runs = tmp_path / "ball" / "runs"
    old_runs.mkdir(parents=True)
    external = tmp_path / "external"
    info = external / "o6_demos" / "meta"
    info.mkdir(parents=True)
    (info / "info.json").write_text(
        json.dumps({"total_episodes": 51, "total_frames": 18870, "fps": 30, "features": {}})
    )
    (old_runs / "data_locations.json").write_text(json.dumps({"saved": str(external)}))
    cfg.write_text(
        'scene = "durian_in_box"\nhistory_roots = ["ball/runs"]\n'
        + "".join(f'{key} = "{key}"\n' for key in keys)
    )
    monkeypatch.setenv("LINKER_SIM_CONFIG", str(cfg))
    folder = tmp_path / "output_root" / ("a" * 32)
    folder.mkdir(parents=True)
    (folder / "job.json").write_text('{"status":"completed","created_at":"0"}')
    (folder / "replay.mp4").write_bytes(bytes(range(32)))
    for _ in range(2):
        with TestClient(create_app(data_root=tmp_path / "station", mock=True)) as client:
            assert client.get("/api/status").json()["data_root"] == str(tmp_path / "station")
            assert client.get("/simulation-tools/api/session").json()["scene"] == "durian_in_box"
            assert 'src="/simulation-tools/ui/' in client.get("/simulation-tools/").text
            video = client.get(
                f"/simulation-tools/api/jobs/{folder.name}/replay.mp4", headers={"Range": "bytes=3-9"}
            )
            assert video.status_code == 206 and video.content == bytes(range(3, 10))
            locations = client.get("/simulation-tools/api/data-locations").json()["locations"]
            assert {"id": "saved", "path": str(external)} in locations
            datasets = client.get("/simulation-tools/api/datasets?location_id=saved").json()
            assert datasets[0]["name"] == "o6_demos" and datasets[0]["episodes"] == 51
            assert client.post("/simulation-tools/api/session/connect", json={}).status_code == 404
            rejected = client.post(
                "/simulation-tools/api/session/reset", json={}, headers={"Origin": "https://invalid.example"}
            )
            assert rejected.status_code == 403
