"""Real mock capture -> training view -> PI05 new training/resume -> deployment contract.

Only the transformer dimensions and tokenizer vocabulary are tiny. Session,
MCAP, conversion, preprocessing, dataset loading, processors and checkpoint IO
use their normal implementations. No physical driver, CUDA or remote asset is used.
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import modeling_pi05 as pi05
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor import NormalizerProcessorStep
from lerobot.processor.tokenizer_processor import TokenizerProcessorStep
from lerobot.scripts import lerobot_train
from linker_lerobot.assets import mock_arm_urdf
from linker_lerobot.cameras.synthetic import SyntheticCameraConfig
from linker_lerobot.convert.task_collection import generate_collection
from linker_lerobot.data import DataRoot, Task
from linker_lerobot.data.collections import configure_collection
from linker_lerobot.data.dataset_reader import DatasetReader
from linker_lerobot.hardware_contract import assert_matching, load_checkpoint_contract, load_dataset_contract
from linker_lerobot.process.ops import crop_resize
from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.recording.control_stream import read_control_stream
from linker_lerobot.recording.policy import PolicyConfig, PolicyContract
from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig
from linker_lerobot.teleoperators.keyboard_arm_hand import LinkerKeyboardTeleopConfig
from tests.linker.conftest import requires_hand, requires_pin, requires_rclpy
from tests.linker.test_pi05_capacity import target_config
from tests.linker.test_pi05_native_alignment import TinyPaliGemmaWithExpert, tiny_variant
from tests.linker.test_session import wait_for

pytestmark = [requires_hand, requires_pin, requires_rclpy]


def _capture_dual_o30_task(tmp_path):
    """Record one actual software Session, including keyboard demonstration provenance."""
    data = DataRoot(tmp_path / "workbench")
    task = configure_collection(
        data,
        Task(id="TASK-0001", name="mock dual o30", description="move"),
        str(tmp_path / "collection"),
        1,
    )
    robot_config = LinkerArmHandRobotConfig(
        side="both",
        left_arm=MockArmConfig(n_joints=7, urdf_path=mock_arm_urdf(), ee_frame="ee_link"),
        right_arm=MockArmConfig(n_joints=7, urdf_path=mock_arm_urdf(), ee_frame="ee_link"),
        left_hand=MockHandConfig(model="o30"),
        right_hand=MockHandConfig(model="o30"),
        cameras={"head": SyntheticCameraConfig(width=16, height=12, fps=30)},
        publish_descriptor=False,
        publish_unified_joint_topics=False,
    )
    session = Session(
        SessionConfig(
            robot=robot_config,
            teleop=LinkerKeyboardTeleopConfig(
                sides=["right"], hand_model="o30", mock_events=True, require_clutch=True
            ),
            mode="mcap",
            fps=30,
            hand_mode="inprocess",
        ),
        data_root=data,
    )
    try:
        session.start()
        wait_for(lambda: session.status.state != "connecting")
        assert session.status.state == "teleop", session.status.error
        session.teleop.press("space")
        session.teleop.press("w")
        session.start_episode(task).result(5)
        episode_id = session.status.episode_id
        wait_for(lambda: session.status.episode_frames >= 12 or session.status.state == "error")
        assert session.status.state == "recording", session.status.error
        session.stop_episode(valid=True, outcome="success").result(5)
        session.teleop.release("w")
        session.teleop.release("space")
    finally:
        session.stop()
    episode = data.episodes.get(episode_id)
    assert episode.save_status == "saved", episode.save_error
    control_file = data.episodes.dir_for(episode_id) / "control.mcap"
    frames = list(read_control_stream(control_file))
    assert len(session.robot.action_features) == 54
    assert any(row["transition_valid"] and row["action_source"] == "demo" for row, _ in frames)
    return data, task, session.robot, control_file, frames


def test_dual_o30_session_collection_processed_pi05_training_resume_and_contract(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr("torch.cuda._lazy_init", lambda: pytest.fail("CPU pipeline initialized CUDA"))
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("socket.socket.connect", lambda *args: pytest.fail("Unexpected network asset access"))
    data, task, robot, control_file, frames = _capture_dual_o30_task(tmp_path)
    source_sha = hashlib.sha256(control_file.read_bytes()).hexdigest()
    collected = Path(task.storage_dir) / "datasets/training"
    result = generate_collection(data, task.id, collected, image_size=64)
    assert result["verify"]["ok"] and result["frames"] >= 2
    collection_binding = load_dataset_contract(collected)
    assert collection_binding["semantics"]["preprocessing"]["source_images"] == {
        "observation.images.head": [12, 16, 3]
    }
    assert len(collection_binding["semantics"]["action_names"]) == 54
    processed = crop_resize(collected, tmp_path / "processed", (4, 4, 56, 56), (64, 64))
    stats = json.loads((processed / "meta/stats.json").read_text())
    for key in ("observation.state", "action"):
        assert set(stats[key]) >= {"q01", "q99"}, (
            "Image preprocessing must retain target QUANTILES statistics"
        )
        assert len(stats[key]["q01"]) == len(stats[key]["q99"]) == 54
        assert np.isfinite(stats[key]["q01"]).all() and np.isfinite(stats[key]["q99"]).all()
    assert hashlib.sha256(control_file.read_bytes()).hexdigest() == source_sha

    tokenizer_root = tmp_path / "tokenizer"
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "move": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]").save_pretrained(
        tokenizer_root
    )
    source = tmp_path / "base"
    policy_config = target_config(13)
    policy_config.training_initialization_path = str(source)
    policy_config.tokenizer_name = str(tokenizer_root)
    policy_config.push_to_hub = False
    policy_config.scheduler_warmup_steps = 1
    policy_config.scheduler_decay_steps = 3
    policy_config.rtc_training_max_delay = 1
    output = tmp_path / "train"
    config = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="local/pi05-hardware-pipeline",
            root=str(processed),
            video_backend="pyav",
            use_imagenet_stats=False,
        ),
        policy=policy_config,
        output_dir=output,
        batch_size=1,
        num_workers=0,
        steps=1,
        eval_freq=0,
        save_freq=1,
        save_best_checkpoint=False,
        metrics_jsonl=tmp_path / "metrics.jsonl",
    )
    with (
        patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
        patch.object(pi05, "get_gemma_config", tiny_variant),
    ):
        pi05.PI05Policy(target_config(13)).save_pretrained(source)
        # Deliberately use the actual make_dataset: no synthetic Dataset or stats override.
        lerobot_train.train(config, accelerator=Accelerator(cpu=True))
        checkpoint = output / "checkpoints/last/pretrained_model"
        resumed = TrainPipelineConfig.from_pretrained(checkpoint)
        resumed.resume, resumed.steps = True, 2
        lerobot_train.train(resumed, accelerator=Accelerator(cpu=True))
        restored = pi05.PI05Policy.from_pretrained(checkpoint, local_files_only=True, strict=True)
        assert restored.config.max_state_dim == restored.config.max_action_dim == 64
        assert restored.config.tokenizer_max_length == 512
        assert restored.config.initialization_metadata["training_updates"] == 2
        assert restored.config.input_features["observation.images.head"].shape == (3, 64, 64)
        assert restored.config.image_resolution == (
            8,
            8,
        )  # Tiny vision model; its own resize is shared by train/inference.
        pre, post = make_pre_post_processors(restored.config, pretrained_path=str(checkpoint))
        prepare = next(step for step in pre.steps if isinstance(step, Pi05PrepareStateTokenizerProcessorStep))
        tokenize = next(step for step in pre.steps if isinstance(step, TokenizerProcessorStep))
        assert prepare.max_state_dim == 64
        assert tokenize.max_length == 512 and tokenize.reject_overflow and not tokenize.truncation
        normalizer = next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))
        saved_stats = normalizer.state_dict()
        for key in ("observation.state", "action"):
            for quantile in ("q01", "q99"):
                torch.testing.assert_close(
                    saved_stats[f"{key}.{quantile}"],
                    torch.tensor(stats[key][quantile], dtype=torch.float32),
                    rtol=0,
                    atol=0,
                )
        assert_matching(
            load_checkpoint_contract(checkpoint), load_dataset_contract(processed), statistics=True
        )
        deployment = PolicyConfig(
            checkpoint=str(checkpoint),
            dataset_info=str(processed / "meta/info.json"),
            image_resize_mode="letterbox",
            chunk_steps=2,
            rtc=True,
            rtc_mode="trained",
        )
        contract = PolicyContract.build(deployment, robot, 30)
        contract.validate_checkpoint(restored.config, deployment)
        prepared_image = contract._prepare_image(
            "observation.images.head", frames[0][1]["head"], {}, deployment
        )
        assert prepared_image.shape == (64, 64, 3)
        reader = DatasetReader(repo_id="local/pi05-hardware-pipeline", root=processed)
        batch = pre(reader[0])
        prediction = restored.predict_action_chunk(batch)
        assert prediction.shape == (1, 2, 54) and torch.isfinite(prediction).all()
        assert torch.isfinite(post(prediction)).all()
    metrics = [json.loads(line) for line in config.metrics_jsonl.read_text().splitlines()]
    assert [record["step"] for record in metrics] == [1, 2]
    assert all(record["real_action_dim"] == 54 and record["padded_action_dim"] == 10 for record in metrics)
