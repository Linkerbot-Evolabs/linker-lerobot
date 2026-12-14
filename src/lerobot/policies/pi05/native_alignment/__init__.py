"""PI05 arithmetic alignment with FP32 master parameters, enabled by default.

Importing this package does not import Triton, change global Transformer
functions, construct models, or initialize CUDA.
"""


def install_alignment(core, precision="bf16"):
    from .runtime import install_alignment as install

    return install(core, precision=precision)


def remove_alignment(core):
    from .runtime import remove_alignment as remove

    return remove(core)


def alignment_math(precision="bf16"):
    from .runtime import alignment_math as context

    return context(precision=precision)
