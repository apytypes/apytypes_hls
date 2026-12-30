"""Loop bounds and feedback must preserve Python, not truncate execution."""

from itertools import product

import pytest

import apytypes_hls as hls

Index = hls.IndexFormat
F = hls.FixedFormat


def trips(kernel):
    return [op.trip_count for op in kernel.walk() if isinstance(op, hls.For)]


@pytest.mark.parametrize("stride", [-3, -1, 1, 2])
def test_signed_range(stride):
    def run(a, b):
        total = 0
        last = -99
        for last in range(a - 1, b + 1, stride):
            total += last
            a += 1
        return total, last, a

    kernel = hls.compile(run, inputs={"a": Index(-7, 6), "b": Index(-6, 8)})
    domain = list(product(range(-7, 7), range(-6, 9)))
    assert trips(kernel) == [max(len(range(a - 1, b + 1, stride)) for a, b in domain)]
    for a, b in domain:
        assert kernel.evaluate(a=a, b=b) == run(a, b)


def test_nested_ranges_and_iterators():
    def triangular(x, n):
        for i in range(n):
            for a, b in zip(reversed(range(i)), hls.range(n, unroll=2)):
                x = (x + a - b).cast(4, 1)
        return x

    fmt = F(4, 1)
    kernel = hls.compile(triangular, inputs={"x": fmt, "n": Index(-2, 8)})
    assert trips(kernel) == [8, 3]
    for n in range(-2, 9):
        x = fmt.from_float(-2.5)
        assert kernel.evaluate(x=x, n=n).is_identical(triangular(x, n))


def test_while_progress_and_exits():
    def run(n, stride):
        i = -2
        while i <= n and i < 10:
            i = stride + i
            if i == 5:
                continue
            if i == 8:
                break
        else:
            return -i
        return i

    kernel = hls.compile(run, inputs={"n": Index(-4, 16), "stride": Index(2, 4)})
    assert trips(kernel) == [6]
    assert "check_bound" not in str(kernel)
    for n, stride in product(range(-4, 17), range(2, 5)):
        assert kernel.evaluate(n=n, stride=stride) == run(n, stride)


def test_countdown_and_chained_tests():
    def run(n):
        count = 0
        while 0 <= n < 18:
            count += 1
            n -= 3
        return n, count

    def drain(n):
        while n:
            n -= 1
        return n

    for fn, maximum in [(run, 7), (drain, 20)]:
        kernel = hls.compile(fn, inputs={"n": Index(0, 20)})
        assert trips(kernel) == [maximum]
        for n in range(21):
            assert kernel.evaluate(n=n) == fn(n)


def test_zero_proven_trips_and_explicit_cap():
    def empty(n):
        for i in range(n, 0):
            return 7
        while n < 0:
            n += 1
        else:
            return n

    def capped(n):
        for i in hls.range(n, max_tripcount=3):
            n -= 1
        return n

    assert not hls.compile(empty, inputs={"n": Index(0, 9)}).operations
    assert hls.compile(capped, inputs={"n": Index(0, 9)}).evaluate(n=9) == 6


def test_reject_unproven_progress():
    def bypass(n):
        while n > 0:
            if n == 4:
                continue
            n -= 1
        return n

    def diverge(n):
        while n < 8:
            n -= 1
        return n

    def overshoot(n):
        while n != 0:
            n -= 2
        return n

    def moving(n):
        i = 0
        while i < n:
            i += 1
            n += 1
        return n

    for fn in (bypass, diverge, overshoot, moving):
        with pytest.raises(hls.CompileError, match="max_iterations"):
            hls.compile(fn, inputs={"n": Index(0, 8)})


@pytest.mark.parametrize("factor", [1, 2, 3])
def test_fixed_feedback_maximum_and_tail(factor):
    def run(x, y, n):
        acc = x
        for i in hls.range(n, unroll=factor):
            acc = acc - y
        return acc

    a, b = F(3, 1), F(2, 2)
    kernel = hls.compile(run, inputs={"x": a, "y": b, "n": Index(-1, 7)})
    assert trips(kernel) == [7 // factor]
    assert kernel.output.format == F(10, 2)
    for i, j, n in product(range(16), range(16), range(-1, 8)):
        x, y = a.from_bits(i), b.from_bits(j)
        assert kernel.evaluate(x=x, y=y, n=n).is_identical(run(x, y, n).cast(10, 2))


def test_stabilizing_feedback_does_not_change_first_rounding():
    def run(x, y):
        for _ in range(20):
            x = (x + y).cast(5, 3)
        return x

    fmt = hls.FloatFormat(4, 2)
    kernel = hls.compile(run, inputs={"x": fmt, "y": fmt})
    assert trips(kernel) == [19]
    for i, j in product(range(0, 60, 3), repeat=2):
        x, y = fmt.from_bits(i), fmt.from_bits(j)
        assert kernel.evaluate(x=x, y=y).is_identical(run(x, y))


def test_literal_still_converts_at_each_original_width():
    def run(x):
        for _ in range(5):
            x += 7
        return x

    fmt = F(2, 1)
    kernel = hls.compile(run, inputs={"x": fmt})
    for i in range(8):
        x = fmt.from_bits(i)
        assert kernel.evaluate(x=x).is_identical(run(x))


def test_integer_feedback_in_static_loop():
    def run(n):
        for i in range(-5, 400):
            n += i
        return n

    kernel = hls.compile(run, inputs={"n": Index(0, 10)})
    assert trips(kernel) == [405]
    assert kernel.evaluate(n=4) == run(4)


def test_repeated_doubling_and_dynamic_format_stabilization():
    def double(x):
        for _ in range(10):
            x = x + x
        return x

    def stabilize(x, n):
        for i in range(n):
            x = (x + 1).cast(5, 2)
            if i == 4:
                break
        return x

    fmt = F(3, 1)
    doubled = hls.compile(double, inputs={"x": fmt})
    kernel = hls.compile(stabilize, inputs={"x": fmt, "n": Index(0, 9)})
    assert trips(doubled) == [10]
    assert trips(kernel) == [8]
    for raw in range(16):
        x = fmt.from_bits(raw)
        assert doubled.evaluate(x=x).is_identical(double(x))
        for n in range(10):
            assert kernel.evaluate(x=x, n=n).is_identical(stabilize(x, n).cast(5, 2))
