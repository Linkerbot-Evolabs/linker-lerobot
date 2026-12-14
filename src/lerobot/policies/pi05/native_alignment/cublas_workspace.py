"""Private cuBLAS workspaces for matching measured native JAX GEMM choices.

The caller supplies column-major BLAS dimensions/layout and the workspace budget
read from the corresponding pinned JAX executable.  Torch's loaded CUDA/cuBLAS
libraries are reused; no JAX dependency and no global Torch handle mutation.
This helper is for frozen inference paths; unsupported autograd is rejected.
"""

from __future__ import annotations

import atexit
import ctypes
import threading
from pathlib import Path

import torch

_LOCK = threading.RLock()
_HANDLES = {}
_LIB = None


class CuBLASError(RuntimeError):
    def __init__(self, code, operation):
        self.code, self.operation = code, operation
        names = {
            1: "CUBLAS_STATUS_NOT_INITIALIZED",
            3: "CUBLAS_STATUS_ALLOC_FAILED",
            7: "CUBLAS_STATUS_INVALID_VALUE",
            8: "CUBLAS_STATUS_ARCH_MISMATCH",
            11: "CUBLAS_STATUS_MAPPING_ERROR",
            13: "CUBLAS_STATUS_EXECUTION_FAILED",
            14: "CUBLAS_STATUS_INTERNAL_ERROR",
            15: "CUBLAS_STATUS_NOT_SUPPORTED",
        }
        super().__init__(f"{operation}: {names.get(code, 'UNKNOWN')} (cuBLAS status {code})")


def _checked(code, operation="cuBLAS call"):
    if code:
        raise CuBLASError(code, operation)


def _library():
    global _LIB
    if _LIB is None:
        path = Path(torch.__file__).resolve().parent.parent / "nvidia/cublas/lib/libcublas.so.12"
        _LIB = ctypes.CDLL(str(path) if path.exists() else "libcublas.so.12")
    return _LIB


class _Workspace:
    def __init__(self, device, stream, size):
        self.lib = _library()
        self.handle = ctypes.c_void_p()
        self.device = device
        self.stream = stream
        self.storage = None
        try:
            with torch.cuda.device(device):
                self.storage = torch.empty(size, device=device, dtype=torch.uint8)
                _checked(self.lib.cublasCreate_v2(ctypes.byref(self.handle)), "cublasCreate_v2")
                _checked(
                    self.lib.cublasSetStream_v2(self.handle, ctypes.c_void_p(stream.cuda_stream)),
                    "cublasSetStream_v2",
                )
                _checked(self.lib.cublasSetMathMode(self.handle, ctypes.c_int(0)), "cublasSetMathMode")
                _checked(
                    self.lib.cublasSetWorkspace_v2(
                        self.handle, ctypes.c_void_p(self.storage.data_ptr()), ctypes.c_size_t(size)
                    ),
                    "cublasSetWorkspace_v2",
                )
        except Exception:
            self.close()
            raise

    def close(self):
        if self.handle:
            self.lib.cublasDestroy_v2(self.handle)
            self.handle = None
        self.storage = None


def close_workspaces():
    with _LOCK:
        for resource in _HANDLES.values():
            resource.close()
        _HANDLES.clear()


def close_thread_workspaces():
    """Release only the calling model worker's private handles at shutdown."""
    owner = threading.get_ident()
    with _LOCK:
        for key in list(_HANDLES):
            if key[0] == owner:
                _HANDLES.pop(key).close()


atexit.register(close_workspaces)


def _integer(name, value, minimum=1, maximum=2**31 - 1):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"Invalid BLAS {name}: {value!r}")


def _span(tensor, rows, cols, leading, batches, stride):
    if leading < rows:
        raise ValueError("BLAS leading dimension is smaller than its physical row count")
    if tensor.is_conj() or tensor.is_neg():
        raise ValueError("Materialize conjugate/negative tensor views before raw BLAS")
    needed = (cols - 1) * leading + rows + (batches - 1) * stride
    available = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
    if needed > available:
        raise ValueError("BLAS layout exceeds the tensor storage span")


def runtime():
    version = ctypes.c_int()
    with _LOCK:
        if _HANDLES:
            resource = next(iter(_HANDLES.values()))
            _checked(
                resource.lib.cublasGetVersion_v2(resource.handle, ctypes.byref(version)),
                "cublasGetVersion_v2",
            )
    return dict(  # noqa: C408
        cublas_version=version.value or None,
        private_handles=len(_HANDLES),
        workspace_bytes=[resource.storage.numel() for resource in _HANDLES.values()],
        compute_type="CUBLAS_COMPUTE_32F",
        math_mode="CUBLAS_DEFAULT_MATH",
        algorithm="CUBLAS_GEMM_DEFAULT",
    )


def gemm(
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
    """Return row-major [n,m] (or [batch,n,m]) for column-major BLAS C[m,n]."""
    for name, value in (
        ("m", m),
        ("n", n),
        ("k", k),
        ("lda", lda),
        ("ldb", ldb),
        ("batch_count", batch_count),
    ):
        _integer(name, value)
    _integer("workspace_bytes", workspace_bytes, 256, 64 * 1024 * 1024)
    for name, value in (("stride_a", stride_a), ("stride_b", stride_b)):
        _integer(name, value, 0, 2**63 - 1)
    if transa not in (0, 1) or transb not in (0, 1):
        raise ValueError("Only real BLAS N/T transpose modes are supported")
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        raise ValueError("Same CUDA device required")
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        raise ValueError("Use the autograd fallback for trainable inputs")
    types = {torch.float32: 0, torch.bfloat16: 14}
    if a.dtype not in types or b.dtype not in types or out_dtype not in types:
        raise ValueError("Unsupported GEMM dtype")
    _span(a, m if transa == 0 else k, k if transa == 0 else m, lda, batch_count, stride_a)
    _span(b, k if transb == 0 else n, n if transb == 0 else k, ldb, batch_count, stride_b)
    stream = torch.cuda.current_stream(a.device)
    key = (threading.get_ident(), a.device.index, stream.cuda_stream, workspace_bytes)
    with _LOCK:
        resource = _HANDLES.get(key)
        if resource is None:
            resource = _Workspace(a.device, stream, workspace_bytes)
            _HANDLES[key] = resource
    c = torch.empty((batch_count, n, m) if batch_count != 1 else (n, m), device=a.device, dtype=out_dtype)
    a.record_stream(stream)
    b.record_stream(stream)
    c.record_stream(stream)
    resource.storage.record_stream(stream)
    alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
    prefix = [
        resource.handle,
        ctypes.c_int(transa),
        ctypes.c_int(transb),
        ctypes.c_int(m),
        ctypes.c_int(n),
        ctypes.c_int(k),
        ctypes.byref(alpha),
        ctypes.c_void_p(a.data_ptr()),
        ctypes.c_int(types[a.dtype]),
        ctypes.c_int(lda),
    ]
    if batch_count == 1:
        code = resource.lib.cublasGemmEx(
            *prefix,
            ctypes.c_void_p(b.data_ptr()),
            ctypes.c_int(types[b.dtype]),
            ctypes.c_int(ldb),
            ctypes.byref(beta),
            ctypes.c_void_p(c.data_ptr()),
            ctypes.c_int(types[out_dtype]),
            ctypes.c_int(m),
            ctypes.c_int(68),
            ctypes.c_int(-1),
        )
    else:
        code = resource.lib.cublasGemmStridedBatchedEx(
            *prefix,
            ctypes.c_int64(stride_a),
            ctypes.c_void_p(b.data_ptr()),
            ctypes.c_int(types[b.dtype]),
            ctypes.c_int(ldb),
            ctypes.c_int64(stride_b),
            ctypes.byref(beta),
            ctypes.c_void_p(c.data_ptr()),
            ctypes.c_int(types[out_dtype]),
            ctypes.c_int(m),
            ctypes.c_int64(m * n),
            ctypes.c_int(batch_count),
            ctypes.c_int(68),
            ctypes.c_int(-1),
        )
    _checked(code, "cublasGemmEx" if batch_count == 1 else "cublasGemmStridedBatchedEx")
    return c
