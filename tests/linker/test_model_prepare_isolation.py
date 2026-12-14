"""Execute model preparation in a fresh process that cannot import hardware code."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from tests.linker.test_rpc_checkpoint_contract import bound_export  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
GUARD = r"""
import importlib.abc, sys
blocked = ('rclpy', 'pinocchio', 'hand_gesture_primitives', 'linker_hand_sdk',
           'linker_hand_ros2_sdk', 'rokae', 'rokae_control_msgs',
           'linker_lerobot.robots', 'linker_lerobot.ros2', 'linker_lerobot.hands')
class NoHardware(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError('Model preparation imported hardware: ' + fullname)
sys.meta_path.insert(0, NoHardware())
"""


def child(program, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    completed = subprocess.run(
        [sys.executable, "-c", GUARD + program, *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout


def test_actual_bound_prepare_never_imports_capture_backends(bound_export, tmp_path):  # noqa: F811
    fixture = bound_export
    settings = tmp_path / "service.json"
    settings.write_text(json.dumps(asdict(fixture.cfg)))
    child(
        r"""
import json, numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from linker_lerobot.scripts import pi05_service
from linker_lerobot.scripts.pi05_inference import Settings
from linker_lerobot.hardware_contract import load_checkpoint_contract
cfg = Settings(**json.loads(Path(sys.argv[1]).read_text()))
pi05_service.ROOT = Path(sys.argv[2])
samples = {'observation.state': np.zeros((1,2),np.float32),
           'observation.images.head': np.zeros((1,3,8,8),np.float32),
           'task': np.asarray(['fixture task'])}
with patch('lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained', return_value=SimpleNamespace()):
    session, service = pi05_service.prepare_session_config(
        cfg, Path(cfg.checkpoint_path), Path(cfg.tokenizer_path), samples, {})
exported = Path(json.loads(session.read_text())['policy']['checkpoint'])
assert load_checkpoint_contract(exported) is not None
assert json.loads(service.read_text())['session_config'] == str(session)
assert not any(name.startswith(blocked) for name in sys.modules)
""",
        settings,
        tmp_path / "isolated",
    )


@pytest.fixture
def o6_files(tmp_path):
    arm = [f"r_joint_{i}" for i in range(1, 8)]
    hand = [
        "thumb_cmc_pitch",
        "thumb_cmc_yaw",
        "index_mcp_pitch",
        "middle_mcp_pitch",
        "ring_mcp_pitch",
        "pinky_mcp_pitch",
    ]
    names = [f"right_arm.{name}.pos" for name in arm] + [f"right_hand.{name}.pos" for name in hand]
    features = {key: {"names": names, "shape": [13]} for key in ("observation.state", "action")}
    features.update(
        {f"observation.images.{key}": {"shape": [32, 32, 3]} for key in ("head_left", "right_left")}
    )
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text(json.dumps({"fps": 30, "features": features}))
    preset = {
        "name": "real-o6",
        "fps": 30,
        "robot": {
            "type": "linker_arm_hand",
            "side": "right",
            "arm": {"type": "ros2_joint_trajectory", "driver_kind": "rokae", "joint_names": arm},
            "hand": {"type": "ros2_control_forward", "model": "o6"},
            "cameras": {
                key: {"type": "ros2_image", "width": 640, "height": 480}
                for key in ("head_left", "right_left")
            },
        },
    }
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps(preset))
    model = tmp_path / "checkpoint"
    model.mkdir()
    session = {
        "capture_config": str(capture),
        "policy": {
            "backend": "rpc",
            "checkpoint": str(model),
            "dataset_info": str(dataset / "meta/info.json"),
            "task": "fixture task",
            "device": "cpu",
            "dtype": "float32",
            "chunk_steps": 5,
            "image_resize_mode": "letterbox",
        },
    }
    (tmp_path / "session.json").write_text(json.dumps(session))
    return tmp_path


@pytest.mark.parametrize(
    "scenario", ["valid", "no_session", "fps", "camera", "shape", "duplicate", "actions", "chunk", "rtc"]
)
def test_real_o6_schema_is_validated_without_loading_the_hand_library(o6_files, scenario):
    child(
        r"""
import json, numpy as np
from pathlib import Path
from types import SimpleNamespace
from linker_lerobot.scripts.pi05_service import policy_setup
root = Path(sys.argv[1]); scenario = sys.argv[2]
meta = root / 'dataset/meta/info.json'
info = json.loads(meta.read_text())
session_path = root / 'session.json'
session = json.loads(session_path.read_text())
config = SimpleNamespace(type='pi05', input_features={'observation.state':SimpleNamespace(shape=(13,))},
    output_features={'action':SimpleNamespace(shape=(13,))},
    image_features={key:SimpleNamespace(shape=(3,32,32)) for key in info['features'] if key.startswith('observation.images.')},
    chunk_size=5, rtc_training_max_delay=0)
samples = {'observation.state':np.zeros((1,13),np.float32), 'task':np.asarray(['fixture task']),
           **{key:np.zeros((1,3,32,32),np.float32) for key in config.image_features}}
if scenario == 'fps': info['fps'] = 15
if scenario == 'camera': session['policy']['image_map'] = {'observation.images.head_left':'missing'}
if scenario == 'shape': info['features']['observation.images.head_left']['shape'] = [16,16,3]
if scenario == 'duplicate': info['features']['observation.state']['names'][0] = info['features']['observation.state']['names'][1]
if scenario == 'actions': config.output_features['action'].shape = (12,)
if scenario == 'chunk': session['policy']['chunk_steps'] = 6
if scenario == 'rtc': session['policy'].update(rtc=True, rtc_mode='trained', rtc_horizon=4)
meta.write_text(json.dumps(info)); session_path.write_text(json.dumps(session))
cfg = SimpleNamespace(session_config=None if scenario == 'no_session' else str(session_path),
                      dataset_root=str(root/'dataset'), service_fps=30, device='cpu', dtype='float32')
if scenario in ('valid', 'no_session'):
    setup = policy_setup(cfg, root/'checkpoint', config, samples)
    assert setup.lerobot_features['observation.state']['names'] == info['features']['observation.state']['names']
    assert setup.lerobot_features['observation.images.head_left']['shape'] == (32,32,3)
else:
    try: policy_setup(cfg, root/'checkpoint', config, samples)
    except ValueError: pass
    else: raise AssertionError('Invalid deployment accepted: '+scenario)
assert not any(name.startswith(blocked) for name in sys.modules)
""",
        o6_files,
        scenario,
    )
