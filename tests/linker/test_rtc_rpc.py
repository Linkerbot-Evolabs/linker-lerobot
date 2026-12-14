"""Actual loopback gRPC negotiation with tiny CPU model; no devices or assets."""

import pickle
import threading
import time
from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import grpc
import pytest
import torch

from lerobot.async_inference.helpers import TimedObservation
from lerobot.policies.rtc.protocol import RTCOptions, RTCRequest
from lerobot.transport import services_pb2 as pb
from lerobot.transport.utils import send_bytes_in_chunks
from linker_lerobot.recording.policy import RpcPredictor
from linker_lerobot.scripts.pi05_service import raw_observation, recorded_rpc_self_test
from tests.linker import test_pi05_service


@pytest.fixture
def service(request):
    case = test_pi05_service.ServiceTests()
    case.policy_type = getattr(request, "param", "pi05")
    case.setUp()
    policy = case.policy
    policy.config.rtc_config = None
    policy.model = SimpleNamespace(rtc_processor=None)
    policy.calls = []

    def init(self):
        self.model.rtc_processor = self.rtc_processor = self.config.rtc_config

    def predict(self, batch, **kwargs):
        self.calls.append(kwargs)
        return batch["observation.state"][:, None, :].repeat(1, self.config.chunk_size, 1)

    policy.init_rtc_processor = MethodType(init, policy)
    policy.predict_action_chunk = MethodType(predict, policy)
    case.service.fixed_policy_setup = True
    case.service.rtc_ready = True
    case.service.rtc_warmup_ms = 12.0
    try:
        yield case
    finally:
        case.tearDown()


def setup(service, enabled, epoch="client", *, mode="guided"):
    spec = replace(
        service.setup,
        rtc_options=RTCOptions(horizon=service.setup.actions_per_chunk, mode=mode) if enabled else None,
        client_epoch=epoch if enabled else None,
    )
    service.stub.Ready(pb.Empty(), timeout=3)
    _, call = service.stub.SendPolicyInstructions.with_call(
        pb.PolicySetup(data=pickle.dumps(spec)), timeout=3
    )
    return dict(call.trailing_metadata())


def predict(service, request):
    obs = TimedObservation(
        time.time(),
        request.observation_id,
        raw_observation(service.samples, 0),
        must_go=True,
        rtc_context=request,
    )
    service.stub.SendObservations(send_bytes_in_chunks(pickle.dumps(obs), pb.Observation), timeout=3)
    response = service.stub.GetActions(pb.Empty(), timeout=3)
    return pickle.loads(response.data)


def context(index, **overrides):
    now = time.monotonic_ns()
    return replace(RTCRequest("client", "s", 0, 0, index, now, now + 1_000_000_000, 0), **overrides)


@pytest.mark.parametrize("service", ["pi05", "sla_pi05"], indirect=True)
def test_rtc_startup_probes_both_modes_and_restores_resident_policy(service):
    case = service
    case.policy.config.chunk_size = 50
    case.policy.config.rtc_training_max_delay = 8
    case.service.rtc_capabilities = {
        "guided": {"ready": True, "p95_ms": 12.0},
        "trained": {"ready": True, "p95_ms": 7.0},
    }
    report = recorded_rpc_self_test(case.service, case.address, case.setup, case.samples, 3)
    assert report["passed"] and report["sampling_modes"] == ["off", "guided", "trained", "off"]
    assert report["guided_requests"] == report["trained_requests"] == 1
    assert case.service.model_load_count == 1
    assert case.service.actions_per_chunk == case.setup.actions_per_chunk
    assert case.service.rtc_session.options is None and not case.service.rtc_session.prefixes


@pytest.mark.parametrize("service", ["pi05", "sla_pi05"], indirect=True)
def test_trained_rtc_requires_training_and_rejects_excess_delay(service):
    case = service
    case.policy.config.chunk_size = 50
    case.setup = replace(case.setup, actions_per_chunk=50)
    case.service.rtc_capabilities = {"trained": {"ready": True, "p95_ms": 7.0}}
    case.policy.config.rtc_training_max_delay = 0
    with pytest.raises(grpc.RpcError, match="rtc_training_max_delay"):
        setup(case, True, mode="trained")

    case.policy.config.rtc_training_max_delay = 8
    metadata = setup(case, True, mode="trained")
    assert metadata["rtc-training-max-delay"] == "8"
    first = context(1, delay_steps=8)
    predict(case, first)
    second = replace(first, observation_id=2, parent_id=first.block_id)
    info = predict(case, second)[0].rtc_info
    assert info.applied and info.mode == "trained"
    assert case.policy.calls[-1]["inference_delay"] == 8
    third = replace(second, observation_id=3, parent_id=second.block_id, delay_steps=9)
    info = predict(case, third)[0].rtc_info
    assert not info.applied and info.reason == "training_delay_exceeded"
    assert case.policy.calls[-1]["inference_delay"] == 0
    assert case.policy.calls[-1]["prev_chunk_left_over"] is None


@pytest.mark.parametrize("service", ["act"], indirect=True)
def test_general_rpc_support_does_not_imply_rtc_support(service):
    with pytest.raises(grpc.RpcError, match="RTC"):
        setup(service, True)


def test_full_wire_mode_switch_capability_cache_and_original_timing(service):
    service.service.postprocessor = lambda value: value * 10
    for _ in range(3):
        metadata = setup(service, True)
        assert metadata["rtc-mode"] == "on" and metadata["rtc-protocol"] == "3"
        assert metadata["rtc-epoch"] == "client" and float(metadata["rtc-warmup-ms"]) == 12
        first = context(1)
        bootstrap = predict(service, first)
        assert not bootstrap[0].rtc_info.applied and bootstrap[0].rtc_info.reason == "bootstrap"
        second = context(2, parent_id=first.block_id)
        guided = predict(service, second)
        assert all(a.rtc_info == guided[0].rtc_info for a in guided)
        assert guided[0].rtc_info.applied and guided[0].rtc_info.request == second
        # Cached conditioning is before unnormalization, never the client-scaled actions.
        torch.testing.assert_close(
            service.policy.calls[-1]["prev_chunk_left_over"][0, 0], torch.tensor([0.2, 0.3])
        )
        torch.testing.assert_close(guided[0].action, torch.tensor([2.0, 3.0]))
        assert guided[1].timestep == 3
        assert guided[1].timestamp - guided[0].timestamp == pytest.approx(1 / 30, abs=1e-5)
        setup(service, False)
        assert service.policy.config.rtc_config is service.policy.model.rtc_processor is None
        assert not service.service.rtc_session.prefixes
        assert all(a.rtc_info is None for a in service.predict()[1])
        assert service.service.model_load_count == 1 and service.service.policy is service.policy


def test_old_unwarmed_service_or_old_client_cannot_claim_effective_rtc(service):
    service.service.rtc_ready = False
    with pytest.raises(grpc.RpcError, match="capability"):
        setup(service, True)
    # Legacy off remains usable when RTC capability did not warm.
    setup(service, False)
    assert len(service.predict()[1]) == 2
    service.service.rtc_ready = True
    setup(service, True)
    with pytest.raises(grpc.RpcError, match="context"):
        service.predict()
    with pytest.raises(grpc.RpcError, match="mismatch"):
        predict(service, context(2, client_epoch="stale"))


def test_ready_and_mode_changes_wait_until_inflight_prediction_finishes(service):
    setup(service, True)
    entered, release = threading.Event(), threading.Event()
    original = service.policy.predict_action_chunk

    def blocked(batch, **kwargs):
        entered.set()
        assert release.wait(3)
        return original(batch, **kwargs)

    service.policy.predict_action_chunk = blocked
    req = context(1)
    obs = TimedObservation(time.time(), 1, raw_observation(service.samples, 0), True, rtc_context=req)
    service.stub.SendObservations(send_bytes_in_chunks(pickle.dumps(obs), pb.Observation), timeout=3)
    pending = service.stub.GetActions.future(pb.Empty(), timeout=3)
    try:
        assert entered.wait(2)
        reset = service.stub.Ready.future(pb.Empty(), timeout=3)
        with pytest.raises(grpc.FutureTimeoutError):
            reset.result(timeout=0.05)
        assert service.service.rtc_session.options is not None
        release.set()
        assert pickle.loads(pending.result(timeout=3).data)[0].rtc_info.request == req
        reset.result(timeout=3)
        assert service.service.rtc_session.options is None and not service.service.rtc_session.prefixes
    finally:
        release.set()


def test_rpc_predictor_rejects_missing_explicit_handshake_from_old_service():
    predictor = RpcPredictor.__new__(RpcPredictor)
    predictor.rtc, predictor.timeout = True, 1
    predictor.setup = SimpleNamespace(client_epoch=None)
    predictor.stub = Mock()
    predictor.stub.SendPolicyInstructions.with_call.return_value = (
        None,
        SimpleNamespace(trailing_metadata=lambda: []),
    )
    with pytest.raises(ValueError, match="negotiate RTC"):
        predictor.reset()
