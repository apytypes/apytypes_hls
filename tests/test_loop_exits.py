"""Check structured exits against Python, including grouped and specialized loops."""

import pytest
from apytypes import APyFixedCastContext, OverflowMode

import apytypes_hls as hls

F = hls.FixedFormat


@pytest.mark.parametrize("factor", [1, 2, 3, 5, 9, 12])
def test_exit_index_updates_and_remainder(factor):
    def search(x):
        acc = x
        for i in hls.range(4, -5, -1, unroll=factor):
            acc = (acc + 1).cast(4, 1)
            if x == i:
                break
            if i % 2:
                continue
            acc = (acc - 2).cast(4, 1)
        return acc + i

    fmt = F(4, 1)
    kernel = hls.compile(search, inputs={"x": fmt})
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x).is_identical(search(x))
    if 9 // factor > 1:
        (loop,) = [op for op in kernel.walk() if isinstance(op, hls.For)]
        assert loop.trip_count == 9 // factor
        assert isinstance(loop.stop.format, hls.BoolFormat)
        assert "break if " in str(kernel)
        assert 'label="break"' in kernel.draw_graph()
        for target in ("ac_fixed", "catapult", "vitis", "bambu", "dynamatic"):
            source = kernel.export_cpp(target)
            assert source.count("for (") == 1
            assert "break;" in source
    assert "sel(" in kernel.export_xls()


def test_preserve_large_loop_and_skip_late_division():
    def guarded(x):
        for i in range(1024):
            if x == 0:
                return -x
            if i > 0:
                break
            x = (1 / x).cast(4, 1)
        return (1 / x).cast(4, 1)

    fmt = F(4, 1)
    kernel = hls.compile(guarded, inputs={"x": fmt})
    assert kernel.operation_counts()["for"] == 1
    assert kernel.operation_counts()["div"] == 2
    assert kernel.output.format == F(5, 1)
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x).is_identical(guarded(x).cast(5, 1))


def test_continue_does_not_skip_the_next_lane():
    def guarded(x):
        for i in hls.range(8, unroll=3):
            if x == 0:
                x = (x + 1).cast(3, 2)
                continue
            else:
                reciprocal = 1 / x
            x = (reciprocal - i).cast(3, 2)
        return x

    fmt = F(3, 2)
    kernel = hls.compile(guarded, inputs={"x": fmt})
    assert isinstance(kernel.operations[0], hls.For)
    assert kernel.operations[0].stop is None
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x).is_identical(guarded(x))


def test_nested_loop_exits_and_context():
    def nested(x, y):
        for i in hls.range(5, unroll=2):
            for j in hls.range(5, unroll=2):
                with APyFixedCastContext(overflow=OverflowMode.SAT):
                    if x == j:
                        continue
                    x = (x + y).cast(3, 1)
                    if x < -2:
                        return -x
                    if x > i:
                        break
                x = (x - 1).cast(3, 1)
            if x == y:
                break
            x = (x + i).cast(3, 1)
        return x

    fmt = F(3, 1)
    kernel = hls.compile(nested, inputs={"x": fmt, "y": fmt})
    assert isinstance(kernel.operations[0], hls.For)
    assert kernel.operations[0].stop is not None
    for a in range(16):
        for b in range(16):
            x, y = fmt.from_bits(a), fmt.from_bits(b)
            assert kernel.evaluate(x=x, y=y).is_identical(nested(x, y).cast(4, 1))


def test_loop_else_and_boolean_returns():
    def search(x):
        for i in hls.range(7, unroll=3):
            if x == i:
                break
            if x < 0:
                return False
        else:
            return x > 7
        return True

    fmt = F(5, 0)
    kernel = hls.compile(search, inputs={"x": fmt})
    assert kernel.operation_counts()["for"] == 1
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x) is search(x)


def test_static_empty_and_unconditional_exits():
    def first(x):
        for i in range(0):
            return -x
        else:
            x = x + 1
        for i in range(10):
            return x + i
        return 1 / x

    def growing(x):
        for i in range(4):
            if x == i:
                break
            x = x + 2
        return x

    def fixed_exit(x):
        for i in range(1000):
            x = x + 1
            break
        return x + i

    fmt = F(3, 1)
    for fn in (first, growing, fixed_exit):
        kernel = hls.compile(fn, inputs={"x": fmt})
        assert "for" not in kernel.operation_counts()
        assert "div" not in kernel.operation_counts()
        for raw in range(16):
            x = fmt.from_bits(raw)
            assert kernel.evaluate(x=x) == fn(x)


def test_early_literal_and_float_results():
    def find(x):
        for i in hls.range(7, unroll=2):
            if x == i:
                return 1
            if x > 4:
                return x + 1
        return -x

    for fmt in (F(4, 1), hls.FloatFormat(8, 23)):
        kernel = hls.compile(find, inputs={"x": fmt})
        assert kernel.operation_counts()["for"] == 1
        for n in (-2, 0, 0.5, 2, 4, 5, 6):
            x = fmt.from_float(n)
            assert kernel.evaluate(x=x) == find(x)
        if isinstance(fmt, hls.FloatFormat):
            for target in ("ac_float", "catapult", "bambu", "dynamatic", "vitis"):
                assert "break;" in kernel.export_cpp(target, allow_flush_to_zero=True)


def test_missing_return_path_is_not_a_zero():
    def incomplete(x):
        for i in range(3):
            if x == i:
                return x

    with pytest.raises(hls.CompileError, match="return value"):
        hls.compile(incomplete, inputs={"x": F(3, 0)})


def test_nested_guard_assignment_and_final_index():
    def run(x):
        for i in range(4):
            if x < 0:
                if x < -1:
                    continue
                y = -x
            else:
                y = x
            x = (y + i).cast(4, 1)
            if x == 3:
                return x
        return x >> i

    fmt = F(4, 1)
    kernel = hls.compile(run, inputs={"x": fmt})
    assert kernel.operation_counts()["for"] == 1
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x) == run(x)


def test_multiple_literal_returns_share_the_fallback_format():
    def run(x):
        for i in range(4):
            if x == i:
                return 1
            if x < 0:
                return -1
        return x

    for fmt in (F(4, 1), hls.FloatFormat(8, 23)):
        kernel = hls.compile(run, inputs={"x": fmt})
        assert kernel.operation_counts()["for"] == 1
        for n in (-2, 0, 0.5, 2, 4):
            x = fmt.from_float(n)
            assert kernel.evaluate(x=x) == run(x)
