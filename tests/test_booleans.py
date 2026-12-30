from itertools import product

import pytest

import apytypes_hls as hls


def test_boolean_ports_and_truth_table():
    def gates(a, b, c):
        return (not a and b and c) or (a and not b) or a == c

    kernel = hls.compile(gates, inputs={"a": True, "b": False, "c": True})
    assert kernel == hls.compile(gates, inputs=dict.fromkeys("abc", hls.BoolFormat()))
    assert kernel == hls.compile(gates, inputs=dict.fromkeys("abc", bool))
    assert kernel.output.format == hls.BoolFormat()
    assert kernel.output.format.bits == 1
    for a, b, c in product((False, True), repeat=3):
        assert kernel.evaluate(a=a, b=b, c=c) is gates(a, b, c)
    with pytest.raises(ValueError, match="a must have format bool"):
        kernel.evaluate(a=1, b=True, c=False)
    for target in ("ac_fixed", "catapult", "vitis", "bambu", "dynamatic"):
        source = kernel.export_cpp(target)
        assert "bool gates(bool a, bool b, bool c)" in source
        assert "!" in source and "if (" in source


def test_boolean_select_and_loop_carried_flag():
    def choose(x, y, flag):
        for _ in range(3):
            flag = not flag
        return x if flag else y

    fmt = hls.FixedFormat(3, 1)
    kernel = hls.compile(choose, inputs={"x": fmt, "y": fmt, "flag": True})
    assert kernel.operation_counts()["for"] == 1
    assert "bool" in str(kernel)
    assert 'label="if %' in kernel.draw_graph()
    for flag in (True, False):
        x, y = fmt.from_bits(1), fmt.from_bits(3)
        assert kernel.evaluate(x=x, y=y, flag=flag).is_identical(choose(x, y, flag))


def test_chain_evaluates_middle_once_and_guards_later_operands():
    def bounded(x):
        return 0 < (x + x) < (1 / x) <= 3

    fmt = hls.FixedFormat(3, 2)
    kernel = hls.compile(bounded, inputs={"x": fmt})
    assert kernel.operation_counts()["add"] == 1
    assert kernel.operation_counts()["div"] == 1
    assert all(op.opcode != "div" for op in kernel.operations)
    for raw in range(32):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x) is bounded(x)


def test_comparison_as_a_boolean_middle_operand():
    def matches(x, a, b):
        return a == (x > 0) == b

    fmt = hls.FixedFormat(3, 0)
    kernel = hls.compile(matches, inputs={"x": fmt, "a": bool, "b": bool})
    assert kernel.operation_counts()[">"] == 1
    for i, a, b in product((-1, 0, 1), (False, True), (False, True)):
        x = fmt.from_float(i)
        assert kernel.evaluate(x=x, a=a, b=b) is matches(x, a, b)


def test_boolean_branch_join():
    def gate(enable, x):
        valid = False
        if enable:
            valid = x != 0
        return valid

    fmt = hls.FixedFormat(2, 1)
    kernel = hls.compile(gate, inputs={"enable": bool, "x": fmt})
    for i, enable in product((0, 1), (False, True)):
        x = fmt.from_float(i)
        assert kernel.evaluate(enable=enable, x=x) is gate(enable, x)


@pytest.mark.parametrize("fmt", [hls.FixedFormat(3, 2), hls.FloatFormat(8, 23)])
def test_mixed_operators_and_chains(fmt):
    def check(x, y, enable):
        valid = -1 <= x < y != 2
        if enable and valid:
            return True
        return not (x == y or 3 >= y > 0)

    kernel = hls.compile(check, inputs={"x": fmt, "y": fmt, "enable": False})
    for i, j, enable in product(
        (-2, -1, 0, 0.25, 2, 3), (-1, 0, 1, 2, 3), (False, True)
    ):
        x, y = fmt.from_float(i), fmt.from_float(j)
        assert kernel.evaluate(x=x, y=y, enable=enable) is check(x, y, enable)
    for target in ("catapult", "vitis", "bambu", "dynamatic"):
        code = kernel.export_cpp(target, allow_flush_to_zero=True)
        assert "bool check(" in code and "bool enable" in code


def test_short_circuit_skips_division_and_static_dead_code():
    def guarded(x, skip):
        return skip or (x != 0 and 1 / x > 0)

    def static(x):
        return 2 < 1 < (1 / 0) or (x.bits == 5 and x > 0)

    fmt = hls.FixedFormat(3, 2)
    kernel = hls.compile(guarded, inputs={"x": fmt, "skip": True})
    folded = hls.compile(static, inputs={"x": fmt})
    assert "div" not in folded.operation_counts()
    for raw, skip in product(range(32), (False, True)):
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x, skip=skip) is guarded(x, skip)
        assert folded.evaluate(x=x) is static(x)


def test_boolean_results_and_rejections():
    def constant():
        return True

    def identity(flag):
        return flag

    def bare(x):
        return not x

    def numeric(x):
        return x > 0 and x

    def arithmetic(flag):
        return flag + 1

    def mixed(flag, x):
        return x if flag else False

    assert hls.compile(constant, inputs={}).evaluate() is True
    assert hls.compile(identity, inputs={"flag": False}).evaluate(flag=True) is True
    fmt = hls.FixedFormat(2, 1)
    for fn, inputs in [
        (bare, {"x": fmt}),
        (numeric, {"x": fmt}),
        (arithmetic, {"flag": True}),
        (mixed, {"x": fmt, "flag": False}),
    ]:
        with pytest.raises(hls.CompileError, match="Boolean") as exc:
            hls.compile(fn, inputs=inputs)
        assert exc.value.location is not None
