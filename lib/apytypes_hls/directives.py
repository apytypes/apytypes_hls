"""Loop directives that leave Python reference execution unchanged."""

import builtins


def range(*args: int, unroll: int = 1) -> builtins.range:
    """Iterate like Python range, grouping up to unroll iterations in hardware."""
    if type(unroll) is not int or unroll < 1:
        raise ValueError("unroll must be a positive static integer")
    return builtins.range(*args)
