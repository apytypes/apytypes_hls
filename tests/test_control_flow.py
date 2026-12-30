import inspect

import pytest
from apytypes import APyFixed, APyFixedCastContext, OverflowMode

import apytypes_hls as hls

F = hls.FixedFormat


def test_join_covers_both_sides_of_the_binary_point():
    def select(x, y):
        if x < 0:
            z = x
        else:
            z = y
        return z + z

    a, b = F(4, 0), F(1, 3)
    kernel = hls.compile(select, inputs={"x": a, "y": b})
    branch = kernel.operations[-2]
    assert branch.results[0].format == F(4, 3)
    for body in (branch.then_body, branch.else_body):
        assert body.operations[-1].opcode == "cast"
        assert body.outputs[0].format == F(4, 3)
    assert kernel.output.format == F(5, 3)
    for i in range(16):
        for j in range(16):
            x, y = a.from_bits(i), b.from_bits(j)
            assert kernel.evaluate(x=x, y=y).is_identical(select(x, y).cast(5, 3))


def test_join_with_literal_and_implicit_else():
    def clip(x):
        if x < 0:
            x = -x
        return x if x < 2 else 2

    fmt = F(2, 2)
    kernel = hls.compile(clip, inputs={"x": fmt})
    assert kernel.output.format == F(3, 2)
    for raw in range(16):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x) == clip(x)


@pytest.mark.parametrize(
    "left, right, expected",
    [
        ((5, 10), (8, 7), (8, 10, 127)),
        ((3, 2, 1), (3, 3, 6), (4, 3, 6)),
    ],
)
def test_float_join_covers_precision_and_exponent_range(left, right, expected):
    def select(flag, x, y):
        return x if flag > 0 else y

    a, b = hls.FloatFormat(*left), hls.FloatFormat(*right)
    kernel = hls.compile(select, inputs={"flag": a, "x": a, "y": b})
    assert kernel.output.format == hls.FloatFormat(*expected)
    assert kernel.operation_counts()["fcast"] == 2
    for take_left, fmt in ((True, a), (False, b)):
        largest = ((1 << fmt.exp_bits) - 1) << fmt.man_bits
        for raw in (0, 1, largest - 1, largest, 1 << (fmt.bits - 1)):
            value = fmt.from_bits(raw)
            result = kernel.evaluate(
                flag=a.from_float(int(take_left)),
                x=value if take_left else a.from_bits(0),
                y=b.from_bits(0) if take_left else value,
            )
            assert result.is_identical(value.cast(*expected))
            assert float(result) == float(value)


def test_mixed_family_join_is_rejected():
    def select(x, y):
        return x if x > 0 else y

    with pytest.raises(hls.CompileError, match="APyFixed and APyFloat") as exc:
        hls.compile(select, inputs={"x": F(3, 1), "y": hls.FloatFormat(5, 10)})
    assert exc.value.location is not None


def test_guard_return_is_lazy_and_sample_independent():
    def reciprocal(x):
        if x == 0:
            return x
        return (1 / x).cast(3, 2)

    fmt = F(3, 2)
    kernel = hls.compile(reciprocal, inputs={"x": fmt.from_bits(0)})
    assert kernel == hls.compile(reciprocal, inputs={"x": fmt.from_bits(1)})
    branch = kernel.operations[-1]
    assert isinstance(branch, hls.If)
    assert branch.location.line == inspect.getsourcelines(reciprocal)[1] + 1
    assert not branch.then_body.operations
    assert "if %x ==" in str(kernel)
    assert 'label="else"' in kernel.draw_graph()
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x).is_identical(reciprocal(x))
    with pytest.raises(hls.CompileError, match="div"):
        kernel.export_cpp("vitis")


def test_branch_locals_and_exact_comparison():
    def choose(x, y):
        a = x
        if x < 0.3:
            a = y
            b = x
        elif 3 <= x:
            b = y
        else:
            b = x if y != 0 else y
        if y > x:
            b = y
        return a - b

    fmt = F(2, 2)
    kernel = hls.compile(choose, inputs={"x": fmt, "y": fmt})
    for i in range(16):
        for j in range(16):
            x, y = fmt.from_bits(i), fmt.from_bits(j)
            assert kernel.evaluate(x=x, y=y).is_identical(choose(x, y))
    assert kernel.operation_counts()["if"] == 4
    for target in ("ac_fixed", "catapult", "vitis", "bambu", "dynamatic"):
        assert kernel.export_cpp(target).count("if (") == 4


def test_grouped_loop_and_remainder():
    def accumulate(x, y):
        acc = APyFixed(0, 3, 0)
        with APyFixedCastContext(overflow=OverflowMode.SAT):
            for _ in hls.range(7, unroll=3):
                if acc >= y:
                    acc = (acc - x).cast(3, 0)
                else:
                    acc = (acc + x).cast(3, 0)
        return acc

    fmt = F(3, 0)
    kernel = hls.compile(accumulate, inputs={"x": fmt, "y": fmt})
    init, loop, tail = kernel.operations
    assert isinstance(loop, hls.For) and loop.trip_count == 2
    assert loop.initial == (init.result,)
    assert isinstance(tail, hls.If)
    assert tail.condition.left == loop.results[0]
    assert kernel.operation_counts() == {
        "const": 1,
        "for": 1,
        "if": 4,
        "sub": 4,
        "add": 4,
        "cast": 8,
    }
    assert "for 2 iter_args" in str(kernel)
    assert 'label="next"' in kernel.draw_graph()
    for i in range(8):
        for j in range(8):
            x, y = fmt.from_bits(i), fmt.from_bits(j)
            assert kernel.evaluate(x=x, y=y).is_identical(accumulate(x, y))
    for target in ("ac_fixed", "catapult", "vitis", "bambu", "dynamatic"):
        source = kernel.export_cpp(target)
        assert "for (" in source and source.count("if (") == 4


def test_growing_accumulator_and_static_indices():
    def grow(x):
        acc = x
        for _ in range(x.bits):
            acc += x
        return acc

    def indexed(x):
        for i in range(5, 0, -2):
            if i != 3:
                x = x + (x >> i)
        for j in range(0):
            x = x * x
        return x << i

    fmt = F(2, 2)
    kernel = hls.compile(grow, inputs={"x": fmt})
    assert kernel.operation_counts()["for"] == 1
    assert kernel.operation_counts()["add"] == 1
    assert kernel.output.format == F(6, 2)
    for fn in (grow, indexed):
        kernel = hls.compile(fn, inputs={"x": fmt})
        for raw in range(16):
            x = fmt.from_bits(raw)
            assert kernel.evaluate(x=x).is_identical(fn(x))


def test_loop_carried_aliases_and_nested_loops():
    def exchange(x, y):
        a = x
        b = y
        for _ in range(3):
            for j in range(3):
                old = a
                a = b
                b = old
        return old - a

    fmt = F(2, 2)
    kernel = hls.compile(exchange, inputs={"x": fmt, "y": fmt})
    assert kernel.operation_counts()["for"] == 2
    x, y = fmt.from_bits(1), fmt.from_bits(15)
    assert kernel.evaluate(x=x, y=y).is_identical(exchange(x, y))


@pytest.mark.parametrize("count, factor", [(0, 1), (1, 1), (5, 5), (5, 8), (6, 2)])
def test_unroll_boundaries(count, factor):
    def feedback(x):
        for _ in hls.range(count, unroll=factor):
            x = (x + 1).cast(4, 0)
        return x

    fmt = F(4, 0)
    kernel = hls.compile(feedback, inputs={"x": fmt})
    assert kernel.operation_counts().get("for", 0) == int(count // factor > 1)
    x = fmt.from_float(5)
    assert kernel.evaluate(x=x).is_identical(feedback(x))


def test_shadowed_range_is_not_executed():
    def range(stop):
        pytest.fail("the compiler called a user-defined iterator")

    def broken(x):
        for _ in range(3):
            x += x
        return x

    with pytest.raises(hls.CompileError, match="range"):
        hls.compile(broken, inputs={"x": F(3, 0)})


def test_float_loop_and_branch():
    def fold(x, y):
        for _ in range(5):
            x = x + y if x < 0 else x - y
        return x

    fmt = hls.FloatFormat(8, 23)
    kernel = hls.compile(fold, inputs={"x": fmt, "y": fmt})
    for n in (-5.25, 0.0, 3.5):
        x, y = fmt.from_float(n), fmt.from_float(1)
        assert kernel.evaluate(x=x, y=y).is_identical(fold(x, y))
    for target in ("ac_float", "catapult", "vitis", "bambu", "dynamatic"):
        source = kernel.export_cpp(target, allow_flush_to_zero=True)
        assert "for (" in source and "if (" in source


def test_float_ordered_not_equal():
    def select(x, y):
        return x if x != 0 else y

    fmt = hls.FloatFormat(8, 23)
    kernel = hls.compile(select, inputs={"x": fmt, "y": fmt})
    y = fmt.from_float(1)
    for raw in (0x80000000, 0x7FC00000, 0xBF800000):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x, y=y).is_identical(select(x, y))
    assert " || " in kernel.export_c("dynamatic")


def test_invalid_control_flow():
    def dynamic(x):
        for _ in range(x):
            x += x
        return x

    def invalid(x):
        for _ in hls.range(4, unroll=0):
            x += x
        return x

    def partial(x):
        if x < 0:
            y = x
        return y

    def unbounded(x):
        while x > 0:
            x -= 1
        return x

    for fn, reason in [
        (dynamic, "static"),
        (invalid, "unroll"),
        (partial, "unresolved"),
        (unbounded, "While"),
    ]:
        with pytest.raises(hls.CompileError, match=reason) as exc:
            hls.compile(fn, inputs={"x": F(3, 0)})
        assert exc.value.location is not None
