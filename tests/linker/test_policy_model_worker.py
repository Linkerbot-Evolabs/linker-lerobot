"""CPU-only regressions for startup/live thread affinity and GPU-fault handling.

No CUDA context, full model, recorder or robot driver is started. gRPC uses a
private loopback port with a tiny CPU policy; shadow uses synthetic sensors.
"""

import ctypes
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import grpc
import pytest
import torch

from lerobot.async_inference.model_worker import ModelWorker
from lerobot.policies.pi05.native_alignment.cublas_workspace import CuBLASError, _checked, _Workspace
from lerobot.transport import services_pb2 as pb
from linker_lerobot.recording.policy import FatalPolicyError, PolicyRuntime, RpcPredictor
from linker_lerobot.scripts.pi05_service import recorded_rpc_self_test
from tests.linker import test_rtc_rpc as rtc_tests
from tests.linker.test_policy_latency import setup_input, snapshot, wait_for

service = rtc_tests.service


def test_model_worker_owns_warmup_all_callers_and_reentrant_reset():
    worker = ModelWorker()
    try:
        owner = worker.call(threading.get_ident)
        assert owner != threading.get_ident()
        with ThreadPoolExecutor(max_workers=4) as callers:
            futures = [
                callers.submit(worker.call, lambda: worker.call(threading.get_ident)) for _ in range(12)
            ]
            assert {future.result(timeout=3) for future in futures} == {owner}
        with pytest.raises(ValueError, match="fixture"):
            worker.call(lambda: (_ for _ in ()).throw(ValueError("fixture")))
        assert worker.call(threading.get_ident) == owner
    finally:
        worker.close()
    with pytest.raises(RuntimeError, match="stopped"):
        worker.call(threading.get_ident)


def test_live_rpc_reuses_warmup_thread_local_resources(service):
    """Simulate a GPU budget that allows only the prewarmed thread's handles."""
    resources = set()
    original = service.policy.predict_action_chunk

    def budgeted(batch, **kwargs):
        owner = threading.get_ident()
        if resources and owner not in resources:
            raise CuBLASError(3, "cublasCreate_v2")
        resources.add(owner)
        return original(batch, **kwargs)

    service.policy.predict_action_chunk = budgeted
    # Direct startup call from the main thread must execute on the same worker
    # as later calls from the RPC executor; lock serialization alone cannot do this.
    from lerobot.async_inference.helpers import TimedObservation
    from linker_lerobot.scripts.pi05_service import raw_observation

    service.service._predict_action_chunk(
        TimedObservation(time.time(), 0, raw_observation(service.samples, 0))
    )
    for i in range(6):
        assert len(service.predict(timestep=i)[1]) == 2
    assert resources == {service.service._model_worker.thread_id}
    assert threading.get_ident() not in resources
    assert service.service.model_load_count == 1


def test_recorded_rpc_probe_exercises_on_off_without_reload_or_rng_change(service):
    seen = []
    original = service.policy.predict_action_chunk

    def random_batch(batch, **kwargs):
        torch.rand(8)
        seen.append(threading.get_ident())
        return original(batch, **kwargs)

    service.policy.predict_action_chunk = random_batch
    before = torch.random.get_rng_state().clone()
    report = recorded_rpc_self_test(service.service, service.address, service.setup, service.samples, 3)
    assert report["passed"] and report["modes"] == ["off", "on", "off"]
    assert report["requests"] == 4 and report["guided_requests"] == 1
    assert report["model_load_count"] == 1
    assert set(seen) == {report["model_worker_thread_id"]}
    torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)
    assert service.service.rtc_session.options is None and not service.service.rtc_session.prefixes


def test_resource_failure_is_latched_and_cannot_be_reset_by_reconnecting(service):
    seen, faults = [], []

    def fail(*a, **kw):
        seen.append(threading.get_ident())
        raise CuBLASError(3, "cublasCreate_v2")

    service.policy.predict_action_chunk = fail
    service.service.on_resource_fault = faults.append
    with pytest.raises(grpc.RpcError) as first:
        service.predict()
    assert first.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert "CUBLAS_STATUS_ALLOC_FAILED" in first.value.details()
    assert "cublasCreate_v2" in first.value.details()
    for call in (service.stub.Ready, service.stub.GetActions):
        with pytest.raises(grpc.RpcError) as retry:
            call(pb.Empty(), timeout=3)
        assert retry.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert len(seen) == len(faults) == 1
    predictor = RpcPredictor.__new__(RpcPredictor)
    with pytest.raises(FatalPolicyError, match="Restart the model service"):
        predictor._rpc(service.stub.GetActions, pb.Empty(), timeout=3)


def test_failed_rpc_probe_never_reports_passed(service):
    service.policy.predict_action_chunk = Mock(side_effect=RuntimeError("probe failed"))
    with pytest.raises(grpc.RpcError, match="probe failed"):
        recorded_rpc_self_test(service.service, service.address, service.setup, service.samples, 3)


def test_fatal_runtime_failure_stops_requests_even_after_pause_release():
    cfg, contract = setup_input()
    predictor = Mock()
    predictor.side_effect = FatalPolicyError("resource fault; restart model")
    runtime = PolicyRuntime(cfg, contract, predictor, 1)
    try:
        runtime.step(snapshot(contract, cfg))
        wait_for(lambda: runtime.fatal_error is not None)
        for i in range(2, 8):
            assert runtime.step(snapshot(contract, cfg, i)) is None
        runtime.step(None, paused=True)
        runtime.step(None, paused=False)
        runtime.step(snapshot(contract, cfg, 8))
        assert runtime.stats["started"] == runtime.stats["failures"] == predictor.call_count == 1
        assert runtime.report()["fatal_error"] and runtime._pending is None
    finally:
        runtime.close()


def test_shadow_cli_exits_promptly_on_resource_fault_without_sending(tmp_path, monkeypatch):
    import json

    from linker_lerobot.recording.policy import TestPredictor
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot
    from linker_lerobot.scripts.policy_session import execute
    from tests.linker.test_policy_deployment import shadow_config

    monkeypatch.setattr(TestPredictor, "__call__", Mock(side_effect=FatalPolicyError("GPU resource failure")))
    monkeypatch.setattr(
        LinkerArmHandRobot, "send_action", lambda *a, **kw: pytest.fail("shadow wrote command")
    )
    cfg = shadow_config(tmp_path)
    cfg["duration_s"] = 30
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="GPU resource failure"):
        execute("shadow", cfg)
    assert time.monotonic() - start < 5
    report = json.loads(next((tmp_path / "runs").glob("*/report.json")).read_text())
    assert report["policy_runtime"]["failures"] == 1
    assert report["policy_runtime"]["submitted"] == 0
    assert report["policy_runtime"]["fatal_error"]


def test_cublas_error_names_operation_and_releases_storage_after_failed_create():
    with pytest.raises(CuBLASError, match="cublasCreate_v2: CUBLAS_STATUS_ALLOC_FAILED") as caught:
        _checked(3, "cublasCreate_v2")
    assert caught.value.code == 3
    resource = _Workspace.__new__(_Workspace)
    resource.handle, resource.storage, resource.lib = ctypes.c_void_p(), object(), Mock()
    resource.close()
    assert resource.storage is None
    resource.lib.cublasDestroy_v2.assert_not_called()


def test_exception_formatter_preserves_traceback_and_error_type(tmp_path):
    from lerobot.utils.utils import init_logging

    root = logging.getLogger()
    old_handlers, old_level = list(root.handlers), root.level
    path = tmp_path / "exception.log"
    try:
        init_logging(path)
        try:
            raise CuBLASError(3, "cublasCreate_v2")
        except CuBLASError:
            import sys

            record = logging.LogRecord(
                "fixture", logging.ERROR, __file__, 1, "Policy inference failed", (), sys.exc_info()
            )
            for handler in root.handlers:
                handler.handle(record)
        for handler in root.handlers:
            handler.flush()
        text = path.read_text()
        assert "Traceback (most recent call last)" in text
        assert "cublasCreate_v2" in text and "CUBLAS_STATUS_ALLOC_FAILED" in text
    finally:
        for handler in root.handlers:
            if handler not in old_handlers:
                handler.close()
        root.handlers[:] = old_handlers
        root.setLevel(old_level)


def test_waiting_getactions_does_not_block_observation_transport(service):
    import pickle

    from lerobot.async_inference.helpers import TimedObservation
    from lerobot.transport.utils import send_bytes_in_chunks
    from linker_lerobot.scripts.pi05_service import raw_observation

    service.service.config.obs_queue_timeout = 2
    pending = service.stub.GetActions.future(pb.Empty(), timeout=3)
    observed = TimedObservation(time.time(), 1, raw_observation(service.samples, 0), must_go=True)
    service.stub.SendObservations(send_bytes_in_chunks(pickle.dumps(observed), pb.Observation), timeout=1)
    assert len(pickle.loads(pending.result(timeout=1).data)) == 2


def test_serve_cli_defers_even_hardware_gemm_to_model_owner(monkeypatch):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from linker_lerobot.scripts import pi05_inference, pi05_service

    monkeypatch.setattr(sys, "argv", ["pi05", "serve", "--config", "unused.json", "--offline"])
    monkeypatch.setattr(pi05_inference, "read_settings", lambda path: SimpleNamespace())
    monkeypatch.setattr(pi05_inference, "hardware", lambda *a: pytest.fail("main thread initialized CUDA"))
    monkeypatch.setattr(
        pi05_inference, "prepare", lambda *a: (Path("fixture"), Path("tokens"), Path("data"), {})
    )
    monkeypatch.setattr(pi05_inference, "read_observations", lambda *a: {})
    calls = []
    monkeypatch.setattr(pi05_service, "serve", lambda *args: calls.append(args))
    pi05_inference.main()
    assert len(calls) == 1 and calls[0][-1] is None


def test_worker_shutdown_closes_only_its_private_cublas_handles(monkeypatch):
    from lerobot.policies.pi05.native_alignment import cublas_workspace as pool

    owned, other = Mock(), Mock()
    owner = threading.get_ident()
    entries = {(owner, 0, 0, 1024): owned, (owner + 1, 0, 0, 1024): other}
    monkeypatch.setattr(pool, "_HANDLES", entries)
    pool.close_thread_workspaces()
    owned.close.assert_called_once()
    other.close.assert_not_called()
    assert len(entries) == 1


def test_startup_rpc_failure_persists_failed_state_never_ready(tmp_path, monkeypatch):
    import json
    from dataclasses import dataclass
    from types import SimpleNamespace

    from linker_lerobot.scripts import pi05_service

    @dataclass
    class Config:
        service_host: str = "127.0.0.1"
        service_port: int = 8081
        service_fps: int = 30
        request_timeout_s: float = 3
        device: str = "cpu"

    server = Mock()
    monkeypatch.setattr(pi05_service, "export_checkpoint", lambda *a: (tmp_path, SimpleNamespace()))
    monkeypatch.setattr(pi05_service, "policy_setup", lambda *a: object())
    monkeypatch.setattr(pi05_service, "output_directory", lambda *a: tmp_path)
    monkeypatch.setattr(pi05_service, "initialize_resident_service", lambda *a: {"rtc": {"ready": True}})
    monkeypatch.setattr(pi05_service, "start_server", lambda *a: (server, 8081))
    monkeypatch.setattr(
        pi05_service, "recorded_rpc_self_test", Mock(side_effect=RuntimeError("RPC allocation failed"))
    )
    with pytest.raises(RuntimeError, match="RPC allocation failed"):
        pi05_service.serve(Config(), None, None, {}, {}, None)
    report = json.loads((tmp_path / "server.json").read_text())
    assert report["state"] == "failed" and "RPC allocation failed" in report["error"]
    server.wait_for_termination.assert_not_called()
    server.stop.assert_called_once()


def test_rpc_probe_does_not_reject_or_change_single_step_default(service):
    from dataclasses import replace

    report = recorded_rpc_self_test(
        service.service, service.address, replace(service.setup, actions_per_chunk=1), service.samples, 3
    )
    assert report["passed"] and report["guided_requests"] == 1
    assert report["probe_actions_per_chunk"] == 2
    assert service.service.actions_per_chunk == report["restored_actions_per_chunk"] == 1
