"""Helper calls specialize to the caller's expressions without executing Python."""

import inspect

import pytest
from apytypes import APyFixedCastContext, OverflowMode

import apytypes_hls as hls

F = hls.FixedFormat
Index = hls.IndexFormat


def narrow(x, /, width=3, *, fraction=1):
    return x.cast(width, fraction)


def test_nested_calls_defaults_closures_and_policy():
    extra = 1

    def pair(x, width):
        x = x + extra
        return narrow(x), narrow(x, width, fraction=2)

    def run(x, width):
        with APyFixedCastContext(overflow=OverflowMode.SAT):
            a, b = pair(x, width)
        return a, b, narrow(x)

    fmt = F(5, 2)
    kernel = hls.compile(run, inputs={"x": fmt}, static={"width": 4})
    assert kernel.operation_counts()["add"] == 1
    casts = [op for op in kernel.scalar_operations() if op.opcode == "cast"]
    assert [op.overflow.name for op in casts] == ["SAT", "SAT", "WRAP"]
    assert casts[0].location.line == inspect.getsourcelines(narrow)[1] + 1
    assert "narrow(" not in kernel.export_cpp()
    for raw in range(128):
        x = fmt.from_bits(raw)
        assert all(a.is_identical(b) for a, b in zip(kernel.evaluate(x=x), run(x, 4)))


def test_inline_early_return_and_inferred_loop():
    def first(n, match):
        for i in range(n):
            if i == match:
                return i, True
        return -1, False

    def run(n):
        a, found = first(n, 3)
        b, _ = first(n, 6)
        return a + b if found else n

    kernel = hls.compile(run, inputs={"n": Index(-2, 10)})
    assert kernel.operation_counts()["for"] == 2
    for n in range(-2, 11):
        assert kernel.evaluate(n=n) == run(n)


def test_unsupported_helpers():
    def recursive(n):
        return other(n)

    def other(n):
        return recursive(n)

    def partial(n):
        if n > 1:
            return n

    def use(n):
        return partial(n)

    def wrong(n):
        return narrow(x=n)

    for fn, message in [
        (recursive, "recursive call"),
        (use, "every path"),
        (wrong, "narrow"),
    ]:
        with pytest.raises(hls.CompileError, match=message) as exc:
            hls.compile(fn, inputs={"n": Index(0, 7)})
        assert exc.value.location is not None


def test_local_helper_defaults_and_live_captures():
    def run(x, n):
        def inner(y, z=x):
            for _ in range(2):
                y += z
            return y + x

        x = x + n
        return inner(n), inner(x, z=n)

    kernel = hls.compile(run, inputs={"x": Index(-5, 5), "n": Index(0, 7)})
    for x in range(-5, 6):
        for n in range(8):
            assert kernel.evaluate(x=x, n=n) == run(x, n)


def test_omitted_default_remains_a_local_on_both_branches():
    def choose(flag, value=1):
        if flag:
            value = 2
        return value

    def run(flag):
        return choose(flag)

    kernel = hls.compile(run, inputs={"flag": bool})
    for flag in (True, False):
        assert kernel.evaluate(flag=flag) == run(flag)


def test_local_helper_captures_induction():
    def run(x):
        def step(value):
            return (value + i).cast(4, 1)

        for i in range(8):
            x = step(x)
        return x

    fmt = F(4, 1)
    kernel = hls.compile(run, inputs={"x": fmt})
    assert kernel.operation_counts()["for"] == 1
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x).is_identical(run(x))
