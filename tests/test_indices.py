"""Induction variables stay integers until they meet an APyTypes operand."""

import pytest
from apytypes import APyFixed, OverflowMode

import apytypes_hls as hls

F = hls.FixedFormat


def test_large_loop_has_one_body():
    def accumulate(x):
        for i in range(1024):
            x = (x + i).cast(16, 8)
        return x

    fmt = F(16, 8)
    kernel = hls.compile(accumulate, inputs={"x": fmt})
    (loop,) = kernel.operations
    assert isinstance(loop, hls.For)
    assert (loop.trip_count, loop.start, loop.step) == (1024, 0, 1)
    assert loop.induction.format == hls.IndexFormat(0, 1023)
    assert loop.induction.format.bits == 11
    assert kernel.operation_counts()["add"] == 1
    assert "index<0,1023> = 0 step 1" in str(kernel)
    assert "start 0, step 1" in kernel.draw_graph()
    x = fmt.from_float(-1.5)
    assert kernel.evaluate(x=x).is_identical(accumulate(x))
    for target in ("ac_fixed", "catapult", "vitis", "bambu", "dynamatic"):
        source = kernel.export_cpp(target)
        assert source.count("for (") == 1
        assert "1024ULL" in source


def test_descending_groups_and_final_index():
    def accumulate(x):
        for i in hls.range(7, -9, -2, unroll=3):
            if i % 3:
                x = (x + (i // -3)).cast(5, 1)
            else:
                x = (x - (i % -4)).cast(5, 1)
        return x + i

    fmt = F(5, 1)
    kernel = hls.compile(accumulate, inputs={"x": fmt})
    loop = kernel.operations[0]
    assert (loop.trip_count, loop.start, loop.step) == (2, 7, -6)
    assert loop.induction.format == hls.IndexFormat(1, 7)
    assert kernel.operation_counts()["if"] == 3
    assert kernel.operation_counts()["ifloordiv"] == 3
    for raw in range(64):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x).is_identical(accumulate(x))
    assert "smod(" in kernel.export_xls()
    assert "sdiv(" in kernel.export_xls()


def test_nested_loop_with_index_arithmetic_and_join():
    def nested(x):
        for i in range(-4, 5, 2):
            for j in range(3):
                k = i * 3 + j
                t = (~k & 7) if x < 0 else (k ^ 2) | 1
                if -3 <= k < 8:
                    x = (x + ((t << 1) - (k >> 1))).cast(6, 1)
        return x + t

    fmt = F(6, 1)
    kernel = hls.compile(nested, inputs={"x": fmt})
    assert kernel.operation_counts()["for"] == 2
    assert kernel.operation_counts()["icast"] >= 1
    assert kernel.export_c("bambu").count("for (") == 2
    assert "slt(" in kernel.export_xls()
    for raw in range(128):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x).is_identical(nested(x))


@pytest.mark.parametrize("fmt", [F(2, 2), F(4, -1), F(-1, 4), hls.FloatFormat(5, 10)])
def test_exact_threshold_and_operand_conversion(fmt):
    def feedback(x):
        for i in range(-7, 9):
            if x < i:
                x = (i - x).cast(x.int_bits, x.frac_bits)
        return x

    def floating(x):
        for i in range(-7, 9):
            if x < i:
                x = i - x
        return x

    fn = feedback if isinstance(fmt, F) else floating
    kernel = hls.compile(fn, inputs={"x": fmt}, overflow=OverflowMode.WRAP)
    assert kernel.operation_counts()["for"] == 1
    for raw in range(1 << min(5, fmt.bits)):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x).is_identical(fn(x))


def test_constructor_and_static_specialization():
    def raw(x):
        for i in range(-9, 8):
            x = (x + APyFixed(bit_pattern=i, int_bits=2, frac_bits=1)).cast(4, 1)
        return x

    def explicit(x):
        for i in range(-2, 4):
            x = (x + APyFixed.from_float(i, 3, 0)).cast(4, 1)
        return x

    def changing(x):
        for i in range(4):
            x = (x + i).cast(4 + i, 1)
        return x

    def triangular(x):
        for i in range(4):
            for j in range(i):
                x = (x + j).cast(4, 1)
        return x

    fmt = F(4, 1)
    for fn, count in [(raw, 1), (explicit, 1), (changing, 0), (triangular, 2)]:
        kernel = hls.compile(fn, inputs={"x": fmt})
        assert kernel.operation_counts().get("for", 0) == count
        x = fmt.from_bits(17)
        assert kernel.evaluate(x=x).is_identical(fn(x))


def test_float_comparison_does_not_round_the_index():
    def compare(x):
        for i in range(15, 18):
            less = x < i
        return less

    fmt = hls.FloatFormat(5, 3)
    kernel = hls.compile(compare, inputs={"x": fmt})
    assert kernel.operation_counts()["for"] == 1
    assert kernel.evaluate(x=fmt.from_float(16)) is True
    assert kernel.evaluate(x=fmt.from_float(18)) is False


def test_index_locals_across_branches_and_after_the_loop():
    def select(x):
        for i in range(-4, 4):
            step = 1 if i & 1 else -2
            distance = i + 1
            x = (x + step).cast(4, 1)
        return x >> distance

    def first_iteration(x):
        for i in range(3):
            if i == 0:
                acc = x
            else:
                acc = (acc + x).cast(4, 1)
        return acc

    fmt = F(4, 1)
    for fn in (select, first_iteration):
        kernel = hls.compile(fn, inputs={"x": fmt})
        if fn is select:
            assert kernel.operation_counts()["for"] == 1
            assert kernel.operations[-1].immediate == 4
        x = fmt.from_bits(19)
        assert kernel.evaluate(x=x).is_identical(fn(x))


def test_large_index_is_not_silently_truncated():
    start = 1 << 64

    def large(x):
        for i in range(start, start + 3):
            x = (x + (i % 3)).cast(4, 0)
        return x

    fmt = F(4, 0)
    kernel = hls.compile(large, inputs={"x": fmt})
    x = fmt.from_bits(0)
    assert kernel.evaluate(x=x).is_identical(large(x))
    with pytest.raises(hls.CompileError, match="signed 64-bit"):
        kernel.export_cpp()
