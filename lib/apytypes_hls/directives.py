"""Bounded loop directives for simulation and synthesis."""

import builtins
from contextlib import AbstractContextManager
from dataclasses import dataclass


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
