"""Opt-in production-shape CUDA kernel checks for the aligned RECAP PI05 path.

These tests exercise the actual Triton/cuBLAS paths which reduced CPU models
cannot reach. References use ordinary PyTorch algebra, not JAX traces or recorded
answers. BF16 tolerances are fixed here before running; this is a GPU regression
and layout check, not a new OpenPI/JAX precision-parity claim.
"""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("LINKER_RUN_GPU_TESTS") != "1",
    reason="Set LINKER_RUN_GPU_TESTS=1 to run the bounded CUDA tests explicitly.",
)


@pytest.fixture(autouse=True)
def cuda_math():
    if not torch.cuda.is_available():
        pytest.fail("LINKER_RUN_GPU_TESTS=1 requires an available CUDA device")
    from lerobot.policies.pi05.native_alignment import alignment_math
    from lerobot.policies.pi05.native_alignment.cublas_workspace import close_thread_workspaces

    torch.cuda.reset_peak_memory_stats()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(83)
        with alignment_math("bf16"):
            yield
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    close_thread_workspaces()
    torch.cuda.empty_cache()
    assert peak < 2 * 1024**3, f"Bounded kernel check exceeded 2 GiB allocated: {peak}"


def _finite_close(actual, expected, *, rtol=0.02, atol=0.001):
    """Allow staged BF16 rounding; never ignore nonfinite outputs or gradients."""
    assert actual.is_cuda and expected.is_cuda
    assert torch.isfinite(actual).all()
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol)
    relative_l2 = torch.linalg.vector_norm(actual.float() - expected.float()) / torch.linalg.vector_norm(
        expected.float()
    ).clamp_min(1e-12)
    assert relative_l2.item() < 0.01


def _attention_reference(query, key, value, mask):
    # The implementation scales BF16 Q before the FP32 QK contraction, rounds
    # probabilities to BF16, and computes a BF16 PV product. Preserve those
    # datatype boundaries without reproducing its layouts or Triton reductions.
    scaled = query * 0.0625
    logits = torch.matmul(scaled.float(), key.float().transpose(-1, -2))
    logits = torch.where(mask == 0, logits, -2.3819763e38)
    probability = torch.softmax(logits, dim=-1)
    rounded = probability.to(torch.bfloat16)
    output = torch.matmul(rounded, value.expand(-1, 8, -1, -1))
    return output.transpose(1, 2).contiguous(), rounded


@pytest.mark.parametrize(
    "batch,tokens,keys,backward",
    [(1, 968, 968, False), (1, 50, 968, False), (1, 50, 1018, True), (2, 50, 1018, True)],
)
def test_production_gqa_uses_triton_and_matches_torch(batch, tokens, keys, backward):
    from lerobot.policies.pi05.native_alignment import attention

    q = (torch.randn(batch, 8, tokens, 256, device="cuda") * 0.5).bfloat16().requires_grad_(backward)
    k = (torch.randn(batch, 1, keys, 256, device="cuda") * 0.5).bfloat16().requires_grad_(backward)
    v = (torch.randn(batch, 1, keys, 256, device="cuda") * 0.5).bfloat16().requires_grad_(backward)
    mask = torch.zeros(batch, 1, tokens, keys, device="cuda")
    mask[..., -7:] = -1e30
    if batch > 1:
        mask[1, ..., 17:24] = -1e30
    reference_inputs = [x.detach().clone().requires_grad_(backward) for x in (q, k, v)]
    contraction = attention._BatchedSourceQK if batch > 1 else attention._SourceQK
    with (
        patch.object(attention, "_previous_attention", side_effect=AssertionError("Unexpected fallback")),
        patch.object(contraction, "apply", wraps=contraction.apply) as qk,
        patch.object(attention._Softmax, "apply", wraps=attention._Softmax.apply) as softmax,
        torch.set_grad_enabled(backward),
    ):
        output, probability = attention.aligned_attention(
            SimpleNamespace(training=False), q, k, v, mask, 0.0625
        )
        assert qk.call_count == 1 and softmax.call_count == 1
        assert softmax.call_args.args[1] is backward
        expected_output, expected_probability = _attention_reference(*reference_inputs, mask)
        _finite_close(output, expected_output)
        _finite_close(probability, expected_probability, rtol=0.008, atol=2e-5)
        assert torch.count_nonzero(probability[..., -7:]) == 0
        sums = probability.float().sum(dim=-1)
        torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0, atol=0.004)
        if backward:
            cotangent = torch.randn_like(output) * 0.125
            actual_gradients = torch.autograd.grad(output, (q, k, v), cotangent)
            expected_gradients = torch.autograd.grad(expected_output, reference_inputs, cotangent)
            for actual, expected in zip(actual_gradients, expected_gradients, strict=True):
                _finite_close(actual, expected)


@pytest.mark.parametrize("batch", [1, 2])
def test_production_prefix_rms_uses_triton(batch):
    from lerobot.policies.pi05.native_alignment.kernels import prefix_rms_norm

    value = (torch.randn(batch, 968, 2048, device="cuda") * 0.5).bfloat16()
    weight = torch.randn(2048, device="cuda") * 0.1
    eps = 1e-6
    with torch.no_grad():
        actual = prefix_rms_norm(value, weight, eps)
        variance = value.float().square().mean(dim=-1, keepdim=True)
        expected = (value.float() * torch.rsqrt(variance + eps) * (1 + weight)).bfloat16()
    _finite_close(actual, expected, rtol=0.008, atol=0.001)
    with pytest.raises(ValueError, match="inference-only"):
        prefix_rms_norm(value.requires_grad_(), weight, eps)


def _token_major_heads(batch, multiplier):
    # Storage offset plus noncontiguous head view catches raw cuBLAS stride bugs.
    tokens, heads, dim = 256, 16, 72
    storage = torch.arange((batch + 1) * tokens * heads * dim, device="cuda")
    storage = (((storage * multiplier + 3) % 17 - 8).float() / 16).bfloat16()
    return storage.reshape(batch + 1, tokens, heads, dim)[1:].transpose(1, 2)


@pytest.mark.parametrize("batch", [1, 2])
def test_production_vision_blas_layouts_match_independent_contractions(batch):
    from lerobot.policies.pi05.native_alignment import vision
    from lerobot.policies.pi05.native_alignment.cublas_workspace import runtime

    query = _token_major_heads(batch, 3)
    key = _token_major_heads(batch, 7)
    value = _token_major_heads(batch, 11)
    assert not query.is_contiguous() and query.storage_offset() > 0
    with torch.no_grad(), patch.object(vision, "gemm", wraps=vision.gemm) as blas:
        logits = vision.attention_logits(query, key)
        expected_logits = torch.einsum("bhtd,bhsd->bhts", query.float(), key.float()).bfloat16()
        # Dyadic inputs make these layout comparisons exact rather than relying
        # on a tolerance large enough to mask a sample/head permutation.
        torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
        assert blas.call_count == 1

        probabilities = torch.arange(batch * 16 * 256 * 256, device="cuda")
        probabilities = (((probabilities * 5 + 1) % 9).float() / 1024).bfloat16()
        probabilities = probabilities.reshape(batch, 16, 256, 256)
        attended = vision.attention_values(probabilities, value)
        expected_attended = torch.einsum("bhts,bhsd->bthd", probabilities.float(), value.float())
        expected_attended = expected_attended.bfloat16().reshape(batch, 256, 1152)
        torch.testing.assert_close(attended, expected_attended, rtol=0, atol=0)
        assert blas.call_count == 2

        # A sparse signed permutation isolates projection orientation/strides
        # from algorithm-dependent dense GEMM rounding. Single and batched
        # cuBLAS BF16 products are not claimed bitwise equivalent to FP32 einsum.
        rows = torch.arange(1152, device="cuda")
        permutation = (7 * rows + 3) % 1152
        scale = torch.where(rows % 2 == 0, 1.0, -1.0) / 32
        weight = torch.zeros(1152, 1152, device="cuda")
        weight[rows, permutation] = scale
        projected = vision.attention_projection(SimpleNamespace(weight=weight), attended, torch.bfloat16)
        expected_projected = (attended.float().index_select(-1, permutation) * scale).bfloat16()
        torch.testing.assert_close(projected, expected_projected, rtol=0, atol=0)
        assert blas.call_count == 3
        info = runtime()
        assert info["private_handles"] >= 3 and info["cublas_version"] is not None
