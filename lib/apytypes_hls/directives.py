"""Loop and memory directives for simulation and synthesis."""

import builtins
from contextlib import AbstractContextManager
from dataclasses import dataclass


@dataclass(frozen=True)
class _MemoryDirective:
    port: str
    kind: str
    factor: int | None = None
    dim: int | None = None
    storage_type: str | None = None

    def __call__(self, func):
        # Do not wrap the function: its source and Python behavior are unchanged.
        func.__hls_memory__ = (*getattr(func, "__hls_memory__", ()), self)
        return func


def partition(
    port: str, *, kind: str = "complete", factor: int | None = None, dim: int = 1
):
    """Partition an array port into banks for Vitis HLS.

    Dimensions are one-based. Use ``cyclic`` for interleaved addresses or
    ``block`` for consecutive groups, with a bank count of at least two.
    The default ``complete`` splits every element along the chosen dimension.
    """
    if kind not in ("complete", "cyclic", "block"):
        raise ValueError("expected complete, cyclic or block partition")
    if type(dim) is not int or dim < 1:
        raise ValueError("partition dimension must be a positive integer")
    if kind == "complete":
        if factor is not None:
            raise ValueError("complete partition takes no factor")
    elif type(factor) is not int or factor < 2:
        raise ValueError("partition factor must be an integer >= 2")
    return _MemoryDirective(port, kind, factor, dim)


def interface(port: str, *, mode: str = "ap_memory", storage_type: str | None = None):
    """Request a Vitis array interface without changing Python execution.

    Use ``ap_memory`` or ``bram`` with optional RAM/ROM port topology,
    or ``m_axi`` for an external AXI master.
    """
    if mode not in ("ap_memory", "bram", "m_axi"):
        raise ValueError("expected ap_memory, bram or m_axi interface")
    if storage_type is not None and (
        mode == "m_axi"
        or storage_type
        not in ("ram_1p", "ram_2p", "ram_s2p", "ram_t2p", "rom_1p", "rom_2p")
    ):
        raise ValueError("invalid storage_type for memory interface")
    return _MemoryDirective(port, mode, storage_type=storage_type)


def range(
    *args: int, unroll: int = 1, max_tripcount: int | None = None
) -> builtins.range:
    """Group iterations for synthesis and optionally cap the actual trip count.

    With a maximum, the Python result is ``range(*args)[:max_tripcount]``.
    The maximum and unroll factor must be static during compilation.
    """
    if type(unroll) is not int or unroll < 1:
        raise ValueError("unroll must be a positive static integer")
    indices = builtins.range(*args)
    if max_tripcount is None:
        return indices
    if type(max_tripcount) is not int or max_tripcount < 0:
        raise ValueError("max_tripcount must be a nonnegative static integer")
    return indices[:max_tripcount]


@dataclass(frozen=True)
class _IterationLimit(AbstractContextManager):
    count: int

    def __exit__(self, *exc):
        return None


def max_iterations(count: int) -> _IterationLimit:
    """Declare an upper bound for one enclosed while loop.

    The caller must guarantee termination within this many iterations.
    This context does not interrupt Python execution.
    """
    if type(count) is not int or count < 0:
        raise ValueError("max_iterations requires a nonnegative static integer")
    return _IterationLimit(count)
