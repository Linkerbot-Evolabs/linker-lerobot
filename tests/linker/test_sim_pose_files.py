"""Check the simulation import against both station initial-pose formats."""

import json

import pytest

from linker_lerobot.robots.dual_o6_mujoco import _joint_mapping
from linker_lerobot.sim_workbench.poses import PoseStore, load_pose_file, pose_positions


def station_groups(side):
    groups = {}
    for kind in ("arm", "hand"):
        key = f"{side}_{kind}"
        # Reverse the order so an import based on array index would put angles on the wrong joint.
        names = [name.split(".")[1] for name in reversed(_joint_mapping()) if name.startswith(key + ".")]
        groups[key] = {"joint_names": names, "positions": [i / 10 for i in range(len(names))]}
    groups[f"{side}_hand"]["model"] = "o6"
    return groups


@pytest.mark.parametrize("side", ["left", "right"])
def test_station_single_side(tmp_path, side):
    groups = station_groups(side)
    pose = {
        "schema": "linker_side_initial_pose_v1" if side == "left" else "linker_right_initial_pose_v1",
        "units": "rad",
        "side": side,
        "robot_id": "station",
        "arm": groups[f"{side}_arm"],
        "hand": groups[f"{side}_hand"],
    }
    path = tmp_path / f"{side}_initial_pose.json"
    path.write_text(json.dumps(pose))
    imported = load_pose_file(path)
    assert imported["name"] == path.stem
    assert len(imported["positions"]) == 13
    assert imported["positions"][f"{side}_arm.{side[0]}_joint_1.pos"] == 0.6
    assert imported["positions"][f"{side}_hand.thumb_cmc_pitch.pos"] == 0.5


def test_v2_bimanual_and_persistence(tmp_path):
    groups = {**station_groups("left"), **station_groups("right")}
    doc = {
        "schema": "linker_initial_pose_v2",
        "units": "rad",
        "positions": {group: info.pop("positions") for group, info in groups.items()},
        "hardware": groups,
    }
    store = PoseStore(tmp_path, None)
    saved = store.add("双侧", doc)
    assert len(saved["positions"]) == 26
    assert saved["positions"]["right_arm.r_joint_7.pos"] == 0
    assert saved["positions"]["left_arm.l_joint_1.pos"] == 0.6
    assert PoseStore(tmp_path, None).get(saved["id"]) == saved
    with pytest.raises(ValueError, match="名称"):
        store.add("双侧", doc)
    groups["right_hand"]["model"] = "l6"
    with pytest.raises(ValueError, match="O6"):
        pose_positions(doc)
    groups["right_hand"]["model"] = "o6"
    groups["right_arm"]["joint_names"][-1] = "l_joint_1"
    with pytest.raises(ValueError, match="关节名称"):
        pose_positions(doc)


@pytest.mark.parametrize("value", [None, True, float("nan"), float("inf"), "0.1"])
def test_native_invalid_values(value):
    with pytest.raises(ValueError, match="弧度值"):
        pose_positions({"positions": {"right_arm.r_joint_1.pos": value}})


def test_builtin_durian_pose_in_clean_store(tmp_path):
    store = PoseStore(tmp_path, None)
    pose = store.get("durian-episode0-frame0")
    assert pose in store.list()
    assert not store.path.exists()
    assert pose["name"] == "榴莲示教 · 回合 0 首帧（右侧）"
    assert set(pose["positions"]) == {key for key in _joint_mapping() if key.startswith("right_")}
    assert pose["positions"]["right_arm.r_joint_1.pos"] == 1.810464859008789
    assert pose["positions"]["right_hand.thumb_cmc_yaw.pos"] == 1.0399999618530273
    with pytest.raises(ValueError, match="名称"):
        store.add(pose["name"], pose)


@pytest.mark.parametrize("changed", [True, False])
def test_preexisting_durian_pose_keeps_id(tmp_path, changed):
    store = PoseStore(tmp_path, None)
    builtin = store.get("durian-episode0-frame0")
    saved = {**builtin, "id": "previous-uuid", "positions": builtin["positions"].copy()}
    if changed:
        saved["positions"]["right_arm.r_joint_1.pos"] = 0.5
    store.path.write_text(json.dumps([saved]))
    assert store.get(saved["id"]) == saved
    listed = store.list()
    assert builtin in listed
    assert len({p["name"] for p in listed}) == len(listed)
    assert (saved["id"] in [p["id"] for p in listed]) == changed
