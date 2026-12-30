"""Runtime integer ports, static specialization and bounded iteration."""

import pytest

import apytypes_hls as hls

F = hls.FixedFormat
Index = hls.IndexFormat
FRACTION = 3
LIMIT = 7


def test_static_width_and_global_constants():
    def narrow(x, width):
        return x.cast(int_bits=width, frac_bits=FRACTION)

    fmt = F(6, 5)
    kernel = hls.compile(narrow, inputs={"x": fmt}, static={"width": 4})
    assert [v.name for v in kernel.inputs] == ["x"]
    assert kernel.output.format == F(4, 3)
    x = fmt.from_float(-3.75)
    assert kernel.evaluate(x=x).is_identical(narrow(x, 4))
    with pytest.raises(hls.CompileError, match="cast widths must be static"):
        hls.compile(narrow, inputs={"x": fmt, "width": Index(1, 4)})
    for static in ({"width": 2.5}, {"width": False}, {"width": 2, "x": 1}, {"n": 2}):
        with pytest.raises(hls.CompileError):
            hls.compile(narrow, inputs={"x": fmt}, static=static)


def test_signed_integer_ports_and_results():
    def arithmetic(a, b):
        return (a * 3 - b) // 2 if a < b else a % -3

    kernel = hls.compile(arithmetic, inputs={"a": Index(-7, 5), "b": Index(-4, 4)})
    assert isinstance(kernel.output.format, Index)
    for a in range(-7, 6):
        for b in range(-4, 5):
            result = kernel.evaluate(a=a, b=b)
            assert type(result) is int and result == arithmetic(a, b)
    for a in (-8, 6, 1.0, False):
        with pytest.raises(ValueError, match="integer"):
            kernel.evaluate(a=a, b=1)
    for target in ("ac_fixed", "catapult", "vitis", "bambu", "dynamatic"):
        assert "long long arithmetic(long long a, long long b)" in kernel.export_cpp(
            target
        )
    assert "a: bits[4], b: bits[4]" in kernel.export_xls()

    def identity(n):
        return n

    default = hls.compile(identity, inputs={"n": int})
    assert default.output.format == Index(-(1 << 31), (1 << 31) - 1)
    assert default.evaluate(n=-4) == -4
    with pytest.raises(ValueError):
        default.evaluate(n=1 << 31)
    with pytest.raises(hls.CompileError, match="64-bit"):
        hls.compile(identity, inputs={"n": Index(0, 1 << 64)}).export_cpp()
    fixed = hls.compile(identity, inputs={}, static={"n": -3})
    assert fixed.evaluate() == -3


@pytest.mark.parametrize("factor", [1, 2, 3, 7, 9])
@pytest.mark.parametrize("step", [2, -2])
def test_dynamic_range_start_stop_step_and_exits(factor, step):
    def run(x, start, stop):
        for i in hls.range(start, stop, step, unroll=factor, max_tripcount=LIMIT):
            if x == i:
                return -x
            if i == 2:
                continue
            x = (x + i).cast(4, 1)
            if x < -3:
                break
        else:
            x = (x + 1).cast(4, 1)
        return x

    fmt = F(4, 1)
    kernel = hls.compile(
        run, inputs={"x": fmt, "start": Index(-9, 9), "stop": Index(-9, 9)}
    )
    if LIMIT // factor > 1:
        assert kernel.operation_counts()["for"] == 1
    for start in range(-9, 10, 3):
        for stop in range(-9, 10):
            for value in (-3, 0, 1, 3):
                x = fmt.from_float(value)
                expected = run(x, start, stop)
                assert kernel.evaluate(x=x, start=start, stop=stop).is_identical(
                    expected.cast(5, 1)
                )


def test_range_captures_bounds_once_and_keeps_last_index():
    def run(n):
        i = -10
        total = 0
        for i in hls.range(n, max_tripcount=10, unroll=3):
            n -= 1
            total += i
        return total + i - n

    kernel = hls.compile(run, inputs={"n": int})
    assert kernel.operation_counts()["for"] == 1
    for n in range(-2, 16):
        assert kernel.evaluate(n=n) == run(n)


def test_while_counter_break_continue_and_else():
    def count(n):
        i = 0
        with hls.max_iterations(32):
            while i < n:
                i += 1
                if i == 9:
                    break
                if i % 2:
                    continue
                if i == n:
                    return -i
            else:
                return i + 10
        return i

    kernel = hls.compile(count, inputs={"n": int})
    assert kernel.operation_counts()["for"] == 1
    assert "break;" in kernel.export_cpp()
    for n in range(-1, 35):
        assert kernel.evaluate(n=n) == count(n)


def test_while_conditions_are_lazy():
    def run(x):
        with hls.max_iterations(count=4):
            while x != 0 and 1 / x > 0:
                x = (x - 1).cast(4, 0)
        return x

    fmt = F(4, 0)
    kernel = hls.compile(run, inputs={"x": fmt})
    assert kernel.operation_counts()["for"] == 1
    for value in (-1, 0, 1, 2, 3, 4):
        x = fmt.from_float(value)
        assert kernel.evaluate(x=x).is_identical(run(x))
    with pytest.raises(ValueError, match="exceeded max_iterations"):
        kernel.evaluate(x=fmt.from_float(5))
    assert "check_bound 4" in str(kernel)
    assert "check_bound 4" in kernel.draw_graph()


def test_static_counter_can_specialize_a_cast_in_a_while_loop():
    def widen(x):
        width = 3
        with hls.max_iterations(4):
            while width <= 5:
                x = x.cast(width, FRACTION)
                width += 1
        return x

    fmt = F(5, 3)
    kernel = hls.compile(widen, inputs={"x": fmt})
    x = fmt.from_float(7.5)
    assert kernel.evaluate(x=x).is_identical(widen(x))


def test_float_ports_with_nested_dynamic_loops():
    def run(x, n):
        for i in hls.range(n, max_tripcount=5):
            with hls.max_iterations(6):
                while x > i:
                    x = x - 1
            x = x + 1
        return x

    fmt = hls.FloatFormat(8, 23)
    kernel = hls.compile(run, inputs={"x": fmt, "n": Index(0, 5)})
    assert kernel.operation_counts()["for"] == 2
    for n in range(6):
        x = fmt.from_float(5)
        assert kernel.evaluate(x=x, n=n).is_identical(run(x, n))
    for target in ("ac_float", "catapult", "vitis", "bambu", "dynamatic"):
        source = kernel.export_cpp(target, allow_flush_to_zero=True)
        assert "long long n" in source and source.count("for (") == 2


def test_bounds_and_empty_ranges():
    def empty(n):
        for i in hls.range(n, max_tripcount=0):
            return -n
        with hls.max_iterations(0):
            while n < 0:
                n += 1
            else:
                return n + 1

    def missing(n):
        for i in range(n):
            n -= 1
        return n

    def dynamic(n):
        for i in hls.range(n, max_tripcount=n):
            n -= 1
        return n

    def bad_step(n):
        for i in hls.range(1, 4, n, max_tripcount=4):
            n -= 1
        return n

    def unbounded(n):
        with hls.max_iterations(n):
            while n > 0:
                n -= 1
        return n

    def misplaced(n):
        with hls.max_iterations(8):
            n -= 1
        return n

    assert hls.compile(empty, inputs={"n": int}).evaluate(n=5) == 6
    with pytest.raises(ValueError, match="max_iterations"):
        hls.compile(empty, inputs={"n": int}).evaluate(n=-1)
    for fn, message in [
        (missing, "max_tripcount"),
        (dynamic, "static"),
        (bad_step, "step"),
        (unbounded, "static"),
        (misplaced, "exactly one while"),
    ]:
        with pytest.raises(hls.CompileError, match=message) as exc:
            hls.compile(fn, inputs={"n": int})
        assert exc.value.location is not None
    for limit in (-1, True, 1.0):
        with pytest.raises(ValueError):
            hls.range(5, max_tripcount=limit)
        with pytest.raises(ValueError), hls.max_iterations(limit):
            pass
    assert list(hls.range(10, -5, -2, max_tripcount=3)) == [10, 8, 6]
