"""Trained prefix selection, delay bounds and actual RPC negotiation without hardware."""

from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import grpc
import pytest
import torch

from lerobot.policies.rtc.protocol import RTCOptions, RTCRequest, RTCResult
from lerobot.policies.rtc.session import RTCSession, configure_policy_rtc
from lerobot.policies.rtc.warmup import warmup_rtc
from linker_lerobot.recording.policy import PolicyConfig, PolicyRuntime, RpcPredictor
from linker_lerobot.rtc_budget import check_startup_budget
from tests.linker.test_pi05_training_rtc import rtc_batch, rtc_policy
from tests.linker.test_rtc_rpc import context, predict, service, setup as rpc_setup  # noqa: F401


def trained_session():
    policy = SimpleNamespace(
        config=SimpleNamespace(chunk_size=50, rtc_training_max_delay=20),
        requires_grad_=Mock(),
        init_rtc_processor=Mock(),
        reset=Mock(),
    )
    session = RTCSession(30)
    session.configure(policy, RTCOptions(horizon=30, mode="trained"), "client")
    first = RTCRequest("client", "s", 0, 0, 1, 1_000_000_000, 3_000_000_000, 10)
    actions = torch.arange(50 * 3, dtype=torch.float32).reshape(1, 50, 3)
    session.remember(first, actions)
    return session, first, actions


def test_trained_session_keeps_normalized_clock_alignment_and_reports_mode():
    session, first, actions = trained_session()
    observed = first.observed_ns + session.period_ns + session.period_ns // 2
    request = replace(first, observation_id=2, observed_ns=observed, parent_id=first.block_id, parent_start=1)
    kwargs, info = session.kwargs(request, now_ns=observed)
    info.validate(request, 50, mode="trained")
    assert info.applied and info.reason == info.mode == "trained"
    assert kwargs["inference_delay"] == 10
    torch.testing.assert_close(kwargs["prev_chunk_left_over"][:, 0], (actions[:, 1] + actions[:, 2]) / 2)
    with pytest.raises(ValueError, match="mode mismatch"):
        info.validate(request, 50, mode="guided")


@pytest.mark.parametrize("delay", [0, 21, 100])
def test_invalid_trained_delay_bootstraps_without_silently_clipping(delay):
    session, first, _ = trained_session()
    request = replace(first, observation_id=2, delay_steps=delay, parent_id=first.block_id)
    kwargs, info = session.kwargs(request, now_ns=first.observed_ns)
    assert not info.applied
    assert info.reason == ("zero_delay" if delay == 0 else "training_delay_exceeded")
    assert kwargs["prev_chunk_left_over"] is None and kwargs["inference_delay"] == 0
    info.validate(request, 50, mode="trained")
    # The first observation can also carry a conservative delay beyond the cap.
    kwargs, info = session.kwargs(
        replace(request, parent_id=None, reason="bootstrap"), now_ns=first.observed_ns
    )
    assert kwargs["inference_delay"] == 0 and not info.applied


def test_untrained_checkpoint_cannot_enable_trained_sampling():
    policy = SimpleNamespace(config=SimpleNamespace(chunk_size=50), init_rtc_processor=Mock())
    with pytest.raises(ValueError, match="rtc_training_max_delay"):
        configure_policy_rtc(policy, RTCOptions(mode="trained"))
    with pytest.raises(ValueError, match="version"):
        RTCOptions(mode="trained", version=2).validate(50)
    with pytest.raises(ValueError, match="mode"):
        RTCResult(RTCRequest("c", "s", 0, 0, 0, 1, 2, 0), False, "bootstrap", 0, mode="other").validate(
            RTCRequest("c", "s", 0, 0, 0, 1, 2, 0), 50
        )


def test_warmup_exercises_trained_prefix_without_enabling_gradient_guidance():
    policy = rtc_policy(precision="bfloat16")
    batch, _, _, _ = rtc_batch()
    report = warmup_rtc(policy, lambda _: batch, lambda value: value, runs=1, mode="trained")
    assert report["ready"] and report["mode"] == "trained"
    assert report["training_max_delay"] == 2 and report["p95_ms"] > 0
    assert not report["parameters_have_grad"]
    assert policy.config.rtc_config is policy.model.rtc_processor is None


def test_startup_rejects_delay_beyond_training_even_with_larger_horizon():
    policy = {"rtc_mode": "trained", "rtc_horizon": 50, "chunk_steps": 50}
    report = check_startup_budget(policy, 30, 100, training_max_delay=20)
    assert report["sampling_mode"] == "trained" and report["training_max_delay"] == 20
    with pytest.raises(ValueError, match="exceeds rtc_training_max_delay"):
        check_startup_budget(policy, 30, 700, training_max_delay=20)
    with pytest.raises(ValueError, match="positive rtc_training_max_delay"):
        check_startup_budget(policy, 30, 100)


def test_wire_trained_mode_requires_own_warmup_and_keeps_one_resident_model(request):
    case = request.getfixturevalue("service")
    case.policy.config.chunk_size = 4
    case.policy.config.rtc_training_max_delay = 2
    case.setup = replace(case.setup, actions_per_chunk=4)

    def predict_chunk(self, batch, **kwargs):
        self.calls.append(kwargs)
        return batch["observation.state"][:, None].repeat(1, 4, 1)

    case.policy.predict_action_chunk = MethodType(predict_chunk, case.policy)
    with pytest.raises(grpc.RpcError, match="warmup"):
        rpc_setup(case, True, mode="trained")
    case.service.rtc_capabilities = {
        "guided": {"ready": True, "p95_ms": 12.0},
        "trained": {"ready": True, "p95_ms": 7.0},
    }
    metadata = rpc_setup(case, True, mode="trained")
    assert metadata["rtc-sampling-mode"] == "trained"
    assert metadata["rtc-training-max-delay"] == "2"
    assert float(metadata["rtc-warmup-ms"]) == 7.0
    assert case.policy.config.rtc_config.mode == "trained"
    first = context(1, delay_steps=1)
    assert not predict(case, first)[0].rtc_info.applied
    second = context(2, delay_steps=1, parent_id=first.block_id)
    second = replace(
        second, parent_start=(second.observed_ns - first.observed_ns) // case.service.rtc_session.period_ns
    )
    reply = predict(case, second)
    assert reply[0].rtc_info.applied and reply[0].rtc_info.reason == "trained"
    assert case.policy.calls[-1]["inference_delay"] == 1
    metadata = rpc_setup(case, True)
    assert metadata["rtc-sampling-mode"] == "guided" and float(metadata["rtc-warmup-ms"]) == 12.0
    rpc_setup(case, False)
    assert case.policy.config.rtc_config is None
    assert case.service.model_load_count == 1


def test_wire_predictor_passes_negotiated_training_limit_to_runtime(request):
    case = request.getfixturevalue("service")
    case.policy.config.chunk_size = 50
    case.policy.config.rtc_training_max_delay = 20
    case.service.rtc_capabilities = {"trained": {"ready": True, "p95_ms": 304.0}}
    cfg = PolicyConfig(
        backend="rpc",
        checkpoint="fixture",
        dataset_info="fixture/meta/info.json",
        task="test",
        device="cpu",
        rtc=True,
        rtc_mode="trained",
        rtc_horizon=30,
        chunk_steps=50,
        max_observation_age_s=2,
    )
    contract = Mock(fps=30)
    contract.features.return_value = case.setup.lerobot_features
    model = SimpleNamespace(type="pi05", rtc_training_max_delay=20)
    with (
        patch("linker_lerobot.policy_checkpoint.load_config", return_value=model),
        patch("grpc.insecure_channel", return_value=case.channel),
    ):
        predictor = RpcPredictor(cfg, contract, object())
    try:
        assert predictor.rtc_training_max_delay == 20
        runtime = PolicyRuntime(cfg, contract, predictor, 2, start_worker=False)
        assert runtime.rtc_startup_budget["training_max_delay"] == 20
        assert runtime.rtc_startup_budget["delay_steps"] == 13
        assert runtime.rtc_startup_budget["sampling_mode"] == "trained"
        predictor.reset()
        assert predictor.rtc_training_max_delay == 20
    finally:
        predictor.close()


@pytest.mark.parametrize("reported", [None, "", "bad", "1.5", "0", "-1", "21"])
def test_predictor_rejects_missing_invalid_or_mismatched_training_limit(reported):
    predictor = RpcPredictor.__new__(RpcPredictor)
    predictor.rtc, predictor.timeout = True, 1
    predictor.rtc_training_max_delay = 20
    predictor._checkpoint_rtc_training_max_delay = 20
    predictor.setup = SimpleNamespace(client_epoch=None, rtc_options=RTCOptions(mode="trained"))
    predictor.stub = Mock()

    def metadata():
        result = {
            "rtc-protocol": str(predictor.setup.rtc_options.version),
            "rtc-mode": "on",
            "rtc-sampling-mode": "trained",
            "rtc-epoch": predictor.setup.client_epoch,
            "rtc-warmup-ms": "304",
        }
        if reported is not None:
            result["rtc-training-max-delay"] = reported
        return result.items()

    predictor.stub.SendPolicyInstructions.with_call.return_value = (
        None,
        SimpleNamespace(trailing_metadata=metadata),
    )
    with pytest.raises(ValueError, match="training max delay"):
        predictor.reset()
    assert predictor.rtc_training_max_delay is None
