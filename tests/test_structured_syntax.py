"""Structured bindings, ordered patterns and bounded iterator composition."""

from itertools import product

import pytest

import apytypes_hls as hls

Index = hls.IndexFormat
WEIGHTS = (3, -1, 5)


def test_nested_assignment_and_return():
    def swap(x, y):
        pair = x, y
        x, y = y, x
        (a, [b, *middle, c]) = pair, (x, y, x < y, x)
        return (a[-1], b), (*middle, c), True

    kernel = hls.compile(swap, inputs={"x": int, "y": int})
    for x, y in product(range(-2, 3), repeat=2):
        assert kernel.evaluate(x=x, y=y) == swap(x, y)
    assert len(kernel.outputs) == 6
    assert kernel.draw_graph().count('-> "return"') == 6
    assert "long long& vout0" in kernel.export_cpp()
    assert "bool *vout5" in kernel.export_c("bambu")
    assert "concat(" in kernel.export_xls()


def test_tuple_join_and_feedback():
    def choose(x, y, flag):
        pair = (x, -y) if flag else (-x, y)
        for i in range(5):
            pair = pair[1], pair[0]
        a, b = pair
        return a, b

    fmt = hls.FixedFormat(3, 2)
    kernel = hls.compile(choose, inputs={"x": fmt, "y": fmt, "flag": bool})
    assert kernel.operation_counts()["for"] == 1
    assert [v.format for v in kernel.outputs] == [hls.FixedFormat(4, 2)] * 2
    for flag in (True, False):
        args = dict(x=fmt.from_float(-2.5), y=fmt.from_float(1.25), flag=flag)
        assert kernel.evaluate(**args) == choose(**args)
    for target in ("vitis", "catapult", "bambu", "dynamatic"):
        assert "void choose(" in kernel.export_cpp(target)


def test_match_order_captures_and_guard():
    def classify(n, flag):
        match n, flag:
            case (-1 | 1 as sign, True):
                return sign, True
            case (2, _) | (3, _) if flag:
                return 10, False
            case (a, False) if a > 0:
                return a + 1, flag
            case (b, *rest):
                return -b, rest[0]

    kernel = hls.compile(classify, inputs={"n": Index(-5, 5), "flag": bool})
    for n, flag in product(range(-5, 6), (True, False)):
        assert kernel.evaluate(n=n, flag=flag) == classify(n, flag)


def test_exhaustive_boolean_match_and_float_ports():
    def order(x, y):
        match x < y:
            case True:
                return False, x, y
            case False:
                return True, y, x

    fmt = hls.FloatFormat(8, 23)
    kernel = hls.compile(order, inputs={"x": fmt, "y": fmt})
    for a, b in product((-1, 0, 1), repeat=2):
        x, y = fmt.from_float(a), fmt.from_float(b)
        assert kernel.evaluate(x=x, y=y) == order(x, y)
    assert "bool& vout0" in kernel.export_cpp("ac_float")
    assert "float *vout1" in kernel.export_c("dynamatic")


def test_unzip_and_chained_assignment():
    def transpose(x, y):
        first = second = (x, y)
        left, right = zip(*(first, second))
        return left, right

    kernel = hls.compile(transpose, inputs={"x": int, "y": bool})
    assert kernel.evaluate(x=7, y=True) == transpose(7, True)


def test_shadowed_iterator_is_not_executed():
    def zip(*args):
        raise AssertionError("compiler must not call a user iterator")

    def run(x):
        for a, b in zip((x,), (x,)):
            x = a + b
        return x

    with pytest.raises(hls.CompileError, match="unsupported name: zip"):
        hls.compile(run, inputs={"x": int})


def test_or_pattern_selects_first_capture_and_failed_guard_rebinds():
    def pick(x, y):
        selected = -1
        match x, y:
            case (0, selected) | (selected, 0) if selected > 0:
                return selected + 1
            case (1, selected) | (selected, 2):
                return selected
        return selected

    kernel = hls.compile(pick, inputs={"x": Index(-2, 3), "y": Index(-2, 3)})
    for x, y in product(range(-2, 4), repeat=2):
        assert kernel.evaluate(x=x, y=y) == pick(x, y)


def test_match_lazy_guard_and_default_fallthrough():
    def select(x):
        y = x
        match x:
            case 1 | -1 if x / x == 1:
                y = -x
            case 0:
                y = x + 1
        return y

    fmt = hls.FixedFormat(3, 2)
    kernel = hls.compile(select, inputs={"x": fmt})
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x) == select(x)


def test_iterable_exits_and_tuple_return():
    def run(n):
        for i, (a, b) in enumerate(zip(reversed(range(13, 1, -2)), range(5)), start=-2):
            match i:
                case -1:
                    continue
                case 0 if n < 0:
                    break
                case _ if n == b:
                    return i, (a, b), True
        else:
            return i, (a, b), False
        return i, (b, a), False

    kernel = hls.compile(run, inputs={"n": Index(-3, 6)})
    assert kernel.operation_counts()["for"] == 1
    for n in range(-3, 7):
        assert kernel.evaluate(n=n) == run(n)


@pytest.mark.parametrize("step", [-2, 1, 3])
@pytest.mark.parametrize("factor", [1, 2, 7])
def test_runtime_reversed_zip_and_enumerate(step, factor):
    def run(n, m):
        total = 0
        for i, (a, b) in enumerate(
            zip(
                reversed(hls.range(n, m, step, max_tripcount=7, unroll=factor)),
                hls.range(m, max_tripcount=5),
            ),
            n,
        ):
            total += i + a * b
            n = 0
        return total

    kernel = hls.compile(run, inputs={"n": Index(-10, 10), "m": Index(-10, 10)})
    for n, m in product(range(-10, 11), repeat=2):
        assert kernel.evaluate(n=n, m=m) == run(n, m)


def test_compact_integer_sum():
    def run(n):
        total = 0
        for i, j in enumerate(reversed(hls.range(n, max_tripcount=500)), 2):
            total += i - j
        return total

    kernel = hls.compile(run, inputs={"n": Index(-5, 510)})
    assert kernel.operation_counts()["for"] == 1
    for n in (-5, 0, 1, 73, 500, 510):
        assert kernel.evaluate(n=n) == run(n)


def test_static_sequences_and_empty_sources():
    def run(x, y):
        a, b = reversed((x, y))
        (c, d), (e, f) = zip((a, b), range(2), strict=True)
        total = d + f
        for i, (v, weight) in enumerate(zip([c, e, c], WEIGHTS)):
            total += v * weight + i
        for i in zip():
            return -1
        for i in reversed(range(0)):
            return -2
        else:
            return total, i

    kernel = hls.compile(run, inputs={"x": int, "y": int})
    assert kernel.evaluate(x=7, y=12) == run(7, 12)


def test_invalid_structures():
    def arity(n):
        x, y = (n,)
        return x + y

    def shape(n):
        return (n,) if n else (n, n)

    def strict(n):
        for a, b in zip(range(2), range(3), strict=True):
            n += a + b
        return n

    def iterator(n):
        for a, b in reversed(enumerate(range(3))):
            n += a + b
        return n

    def mapping(n):
        match n:
            case {"x": value}:
                return value
        return n

    def bool_and_int(n):
        if n:
            pair = n, True
        else:
            pair = n, 1
        return pair

    def unroll(n):
        for i, j in zip(hls.range(5, unroll=2), hls.range(5, unroll=3)):
            n += i + j
        return n

    for fn, message in [
        (arity, "number of values"),
        (shape, "tuple shapes"),
        (strict, "equal lengths"),
        (iterator, "not an iterator"),
        (mapping, "unsupported match pattern"),
        (bool_and_int, "Boolean and non-Boolean"),
        (unroll, "conflicting unroll"),
    ]:
        with pytest.raises(hls.CompileError, match=message):
            hls.compile(fn, inputs={"n": int})
