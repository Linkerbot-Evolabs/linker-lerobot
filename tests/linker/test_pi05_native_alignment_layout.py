"""CPU checks of the physical BLAS layouts used by aligned vision attention.

The mock interprets column-major memory and strides, rather than multiplying
the tensors' logical views. No cuBLAS library, CUDA context, or model is loaded.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


def column_major_gemm(
    a,
    b,
    *,
    m,
    n,
    k,
    transa,
    transb,
    lda,
    ldb,
    workspace_bytes,
    batch_count=1,
    stride_a=0,
    stride_b=0,
    out_dtype=torch.bfloat16,
):
    """Interpret raw BLAS operands independently of their logical tensor strides."""
    if a.device.type != "cpu" or b.device.type != "cpu":
        raise AssertionError("The layout oracle only accepts CPU tensors")

    def matrix(value, rows, columns, leading, offset):
        if leading < rows:
            raise AssertionError("Leading dimension is smaller than the physical row count")
        return torch.as_strided(
            value,
            size=(rows, columns),
            stride=(1, leading),
            storage_offset=value.storage_offset() + offset,
        ).float()

    result = []
    for index in range(batch_count):
        left = matrix(a, k if transa else m, m if transa else k, lda, index * stride_a)
        right = matrix(b, n if transb else k, k if transb else n, ldb, index * stride_b)
        if transa:
            left = left.T
        if transb:
            right = right.T
        # BLAS stores C[m,n] in column-major order. The production wrapper
        # exposes that same allocation as row-major [n,m].
        result.append((left @ right).T.contiguous().to(out_dtype))
    return result[0] if batch_count == 1 else torch.stack(result)


def token_major_heads(batch, *, offset, multiplier):
    """Create distinct samples/heads as a noncontiguous [B,H,T,D] view."""
    tokens, heads, dim = 5, 3, 4
    values = torch.arange((batch + 2) * tokens * heads * dim).reshape(batch + 2, tokens, heads, dim)
    values = (((values * multiplier + 7) % 59 - 29).float() / 16).to(torch.bfloat16)
    return values[offset : offset + batch].transpose(1, 2)


class VisionLayoutTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        no_cuda = patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU layout test used CUDA"))
        no_cuda.start()
        self.addCleanup(no_cuda.stop)
        # Import under the guard as well: dependency imports must stay on CPU.
        from lerobot.policies.pi05.native_alignment import vision

        self.vision = vision
        gemm = patch.object(vision, "gemm", side_effect=column_major_gemm)
        gemm.start()
        self.addCleanup(gemm.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_attention_logits_match_per_sample_einsum(self):
        for batch in (1, 2, 3):
            for offset in (0, 1):
                with self.subTest(batch=batch, offset=offset):
                    query = token_major_heads(batch, offset=offset, multiplier=17)
                    key = token_major_heads(batch, offset=offset, multiplier=23)
                    self.assertFalse(query.is_contiguous())
                    self.assertFalse(key.is_contiguous())
                    if offset:
                        self.assertGreater(query.storage_offset(), 0)
                    expected = torch.einsum("bhtd,bhsd->bhts", query.float(), key.float()).to(torch.bfloat16)
                    actual = self.vision.attention_logits(query, key)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_attention_values_preserve_head_and_sample_order(self):
        for batch in (1, 2, 3):
            for offset in (0, 1):
                with self.subTest(batch=batch, offset=offset):
                    value = token_major_heads(batch, offset=offset, multiplier=13)
                    _, heads, tokens, dim = value.shape
                    probabilities = torch.arange((batch + 2) * heads * tokens * tokens).reshape(
                        batch + 2, heads, tokens, tokens
                    )
                    probabilities = (((probabilities * 7 + 3) % 31 + 1).float() / 32).to(torch.bfloat16)[
                        offset : offset + batch
                    ]
                    expected = torch.einsum("bhts,bhsd->bthd", probabilities.float(), value.float())
                    expected = expected.to(torch.bfloat16).reshape(batch, tokens, heads * dim)
                    actual = self.vision.attention_values(probabilities, value)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_attention_projection_handles_transposed_sample_views(self):
        for batch in (1, 2, 3):
            for offset in (0, 1):
                with self.subTest(batch=batch, offset=offset):
                    tokens, width = 5, 12
                    storage = torch.arange((batch + 2) * width * tokens).reshape(batch + 2, width, tokens)
                    storage = (((storage * 19 + 5) % 61 - 30).float() / 16).to(torch.bfloat16)
                    attended = storage[offset : offset + batch].transpose(1, 2)
                    self.assertFalse(attended.is_contiguous())
                    # A nonsymmetric weight catches accidental W/W.T swaps.
                    weight = (torch.arange(width * width).reshape(width, width) * 11 + 3) % 37 - 18
                    weight = weight.float() / 16
                    module = SimpleNamespace(weight=weight)
                    expected = torch.einsum("bti,oi->bto", attended.float(), weight).to(torch.bfloat16)
                    actual = self.vision.attention_projection(module, attended, torch.bfloat16)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
