"""Protocol validation, normalized cache lifetime and full-mode resets; CPU only."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.rtc.protocol import RTCOptions, RTCRequest, RTCResult
from lerobot.policies.rtc.session import RTCSession
from lerobot.policies.rtc.warmup import warmup_rtc


def request(index=1, **overrides):
    return replace(RTCRequest("client", "capture", 0, 0, index, 1_000_000_000, 2_000_000_000, 3), **overrides)


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(chunk_size=50, rtc_config=None)
        self.model = SimpleNamespace(rtc_processor=None)
        self.reset_count = 0
        self.fail_guidance = False
        self.fail_off = False

    def init_rtc_processor(self):
        self.rtc_processor = self.config.rtc_config
        self.model.rtc_processor = self.rtc_processor

    def reset(self):
        self.reset_count += 1

    def predict_action_chunk(self, batch, **kwargs):
        if kwargs.get("prev_chunk_left_over") is not None and self.fail_guidance:
            raise RuntimeError("guided failure")
        if self.config.rtc_config is None and self.fail_off:
            return torch.full((1, 50, 2), float("nan"))
        return torch.rand(1, 50, 2)


def test_bounded_raw_cache_is_detached_owned_and_alignment_is_not_skipped_twice():
    policy, session = Policy(), RTCSession(30)
    session.configure(policy, RTCOptions(), "client")
    actions = torch.arange(100.0).reshape(1, 50, 2).requires_grad_()
    initial = request()
    session.remember(initial, actions)
    with torch.no_grad():
        actions.add_(1000)
    current = request(
        2, observed_ns=1_000_000_000 + 3 * session.period_ns, parent_id=initial.block_id, parent_start=3
    )
    kwargs, info = session.kwargs(current, now_ns=1_200_000_000)
    assert info.applied and info.horizon == 20
    # Prefix begins at acknowledged step 3, NOT 3+delay. The runtime alone
    # drops elapsed new-block steps when it chooses the dispatch index.
    torch.testing.assert_close(kwargs["prev_chunk_left_over"][0, 0], torch.tensor([6.0, 7.0]))
    assert not kwargs["prev_chunk_left_over"].requires_grad
    for i in range(2, 7):
        session.remember(request(i), actions)
    assert len(session.prefixes) == 3
    _, info = session.kwargs(current, now_ns=1_200_000_000)
    assert not info.applied and info.reason == "cache_miss"


@pytest.mark.parametrize("kind,reason", [("expired", "prefix_expired"), ("short", "insufficient_rtc_budget")])
def test_unusable_prefix_is_explicit_bootstrap_with_original_observation_deadline(kind, reason):
    session = RTCSession(30)
    session.configure(Policy(), RTCOptions(), "client")
    initial = request(valid_until_ns=1_150_000_000 if kind == "expired" else 4_000_000_000)
    session.remember(initial, torch.zeros(1, 50, 2))
    current = request(
        2,
        observed_ns=1_000_000_000 + (49 if kind == "short" else 3) * session.period_ns,
        valid_until_ns=4_000_000_000,
        parent_id=initial.block_id,
        parent_start=49 if kind == "short" else 3,
    )
    kwargs, info = session.kwargs(current, now_ns=current.observed_ns + 100_000_000)
    assert kwargs["prev_chunk_left_over"] is None
    assert not info.applied and info.reason == reason and info.request.valid_until_ns == 4_000_000_000
    info.validate(current, 50)


@pytest.mark.parametrize(
    "changes",
    [
        {"client_epoch": "wrong"},
        {"version": 1},
        {"delay_steps": -1},
        {"parent_id": "other:0:1"},
        {"parent_start": 50, "parent_id": "capture:0:1"},
        {"observed_ns": 1_900_000_000},
        {"valid_until_ns": 1_010_000_000},
    ],
)
def test_bad_context_fails_instead_of_silently_turning_rtc_off(changes):
    session = RTCSession(30)
    session.configure(Policy(), RTCOptions(), "client")
    session.remember(request(), torch.zeros(1, 50, 2))
    with pytest.raises(ValueError):
        session.kwargs(request(2, **changes), now_ns=1_100_000_000)


def test_mode_reset_clears_both_processor_pointers_history_and_weights_stay_resident():
    policy, session = Policy(), RTCSession(30)
    pointer = policy.weight.data_ptr()
    for _ in range(3):
        session.configure(policy, RTCOptions(), "client")
        assert policy.rtc_processor is policy.model.rtc_processor
        assert not policy.weight.requires_grad
        session.remember(request(), torch.zeros(1, 50, 2))
        session.configure(policy, None, None)
        assert not session.prefixes and session.options is None
        assert policy.config.rtc_config is policy.rtc_processor is policy.model.rtc_processor is None
        assert policy.weight.data_ptr() == pointer


def test_failed_rtc_warmup_requires_valid_off_recovery_and_restores_rng():
    policy = Policy()
    policy.fail_guidance = True
    state = torch.random.get_rng_state().clone()
    report = warmup_rtc(policy, lambda i: {}, lambda action: action)
    assert not report["ready"] and "guided failure" in report["error"]
    torch.testing.assert_close(state, torch.random.get_rng_state(), rtol=0, atol=0)
    assert policy.config.rtc_config is policy.model.rtc_processor is None
    policy.fail_off = True
    with pytest.raises(RuntimeError, match="off-mode recovery"):
        warmup_rtc(policy, lambda i: {}, lambda action: action)


@pytest.mark.parametrize(
    "changes",
    [
        {"applied": "on"},
        {"horizon": True},
        {"reason": ""},
        {"version": 1},
        {"applied": False, "horizon": 4},
        {"applied": True, "horizon": 3},
    ],
)
def test_malformed_result_is_rejected(changes):
    context = request(parent_id="capture:0:0")
    result = RTCResult(context, True, "guided", 20)
    with pytest.raises(ValueError):
        replace(result, **changes).validate(context, 50)


def test_prefix_interpolates_observation_phase_and_uses_complete_deadline_intervals():
    session = RTCSession(30)
    session.configure(Policy(), RTCOptions(), "client")
    initial = request()
    session.remember(initial, torch.arange(50.0).view(1, 50, 1))
    current = request(
        2,
        observed_ns=initial.observed_ns + 7 * session.period_ns + session.period_ns // 2,
        parent_id=initial.block_id,
        parent_start=7,
    )
    kwargs, info = session.kwargs(current, now_ns=current.observed_ns + 1)
    assert info.applied
    assert kwargs["prev_chunk_left_over"][0, 0, 0].item() == pytest.approx(7.5)
    with pytest.raises(ValueError, match="alignment"):
        session.kwargs(replace(current, parent_start=6), now_ns=current.observed_ns + 1)
    # A fractional remaining interval must not be rounded up into usable overlap.
    short = request(
        3,
        observed_ns=initial.valid_until_ns - 5 * session.period_ns + 1,
        parent_id=initial.block_id,
        parent_start=25,
    )
    short = replace(short, parent_start=(short.observed_ns - initial.observed_ns) // session.period_ns)
    _, result = session.kwargs(short, now_ns=short.observed_ns + 1)
    assert not result.applied and result.reason == "insufficient_rtc_budget"
