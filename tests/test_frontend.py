import inspect
from unittest.mock import patch

import apytypes as ap
import pytest
from apytypes import APyFixed, APyFixedCastContext, OverflowMode, QuantizationMode

import apytypes_hls as hls

Q = hls.FixedFormat


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


def test_filter_step_matches_operator_trace(capsys):
    inputs = {
        "x": APyFixed.from_float(1.25, 3, 5),
        "a": APyFixed.from_float(0.5, 2, 4),
        "b": APyFixed.from_float(0.25, 3, 5),
    }
    kernel = hls.compile(filter_step, inputs=inputs)
    trace = []

    def record(method, opcode):
        original = getattr(APyFixed, method)

        def logged(*args, **kwargs):
            result = original(*args, **kwargs)
            trace.append((opcode, Q.of(result), inspect.currentframe().f_back.f_lineno))
            return result

        return patch.object(APyFixed, method, logged)

    with record("__mul__", "mul"), record("__add__", "add"), record("cast", "cast"):
        reference = filter_step(**inputs)
    assert [
        (op.opcode, op.result.format, op.location.line) for op in kernel.operations
    ] == trace
    assert [op.result.format.bits for op in kernel.operations] == [14, 15, 8]
    assert kernel.operation_counts() == {"mul": 1, "add": 1, "cast": 1}
    assert kernel.evaluate(**inputs).is_identical(reference)
    assert reference.to_bits() == 0x1C
    kernel.print_ir()
    assert "cast {quant=TRN, overflow=WRAP}" in capsys.readouterr().out
    assert kernel == hls.compile(
        filter_step, inputs={k: Q.of(v).from_bits(0) for k, v in inputs.items()}
    )


def test_ssa_reuse_and_reassignment():
    def shared(x, y):
        p = x * y
        t = p + p
        p = x * y
        t -= p
        return t

    kernel = hls.compile(shared, inputs={"x": Q(2, 2), "y": Q(2, 2)})
    first, add, second, sub = kernel.operations
    assert first.result != second.result
    assert add.operands == (first.result, first.result)
    assert sub.operands == (add.result, second.result)
    assert kernel.draw_graph().count('"%0" -> "%1"') == 2


def test_constants_and_static_format_expressions():
    bias = APyFixed.from_float(-0.25, 2, 3)

    def arithmetic(x):
        weight: APyFixed = ap.APyFixed.from_float(2**-1, 2, 3)
        offset = APyFixed(0b111, int_bits=1, bits=3)
        y = 0.125 - (+x * weight + bias)
        y += offset
        return (-y / weight).cast(bits=x.bits + 2, frac_bits=x.frac_bits)

    kernel = hls.compile(arithmetic, inputs={"x": Q(2, 2)})
    assert kernel.output.format == Q(4, 2)
    assert kernel.operation_counts()["const"] == 4
    for raw in range(16):
        x = APyFixed(raw, 2, 2)
        assert kernel.evaluate(x=x).is_identical(arithmetic(x))
    with pytest.raises(hls.CompileError, match="div"):
        kernel.export_cpp()


def test_shift_moves_point_without_losing_bits():
    def scale(x):
        return (x << 4) >> 6

    kernel = hls.compile(scale, inputs={"x": Q(1, 2)})
    assert [op.result.format for op in kernel.operations] == [Q(5, -2), Q(-1, 4)]
    for raw in range(8):
        x = APyFixed(raw, 1, 2)
        assert kernel.evaluate(x=x).to_bits() == raw
        assert kernel.evaluate(x=x).is_identical(scale(x))


def test_context_resolution_and_restoration():
    def nested(x):
        with APyFixedCastContext(quantization=QuantizationMode.RND_CONV):
            with APyFixedCastContext(overflow=OverflowMode.SAT):
                a = x.cast(2, 1)
                b = x.cast(2, 1, overflow=OverflowMode.WRAP)
            c = x.cast(frac_bits=0)
        return (a + b + c).cast(2, 0)

    kernel = hls.compile(
        nested, inputs={"x": Q(3, 2)}, quantization=QuantizationMode.TRN_ZERO
    )
    assert [
        (op.quantization.name, op.overflow.name)
        for op in kernel.operations
        if op.opcode == "cast"
    ] == [
        ("RND_CONV", "SAT"),
        ("RND_CONV", "WRAP"),
        ("RND_CONV", "WRAP"),
        ("TRN_ZERO", "WRAP"),
    ]
    for raw in range(32):
        x = APyFixed(raw, 3, 2)
        with APyFixedCastContext(quantization=QuantizationMode.TRN_ZERO):
            reference = nested(x)
        assert kernel.evaluate(x=x).is_identical(reference)


def test_dynamic_branch_widens_before_return():
    def branch(x):
        if x > 0:
            return x
        return -x

    kernel = hls.compile(branch, inputs={"x": APyFixed(1, 2, 1)})
    assert kernel.output.format == Q(3, 1)
    op = kernel.operations[-1]
    assert op.then_body.operations[-1].opcode == "cast"
    assert op.else_body.operations[-1].opcode == "neg"
    lines, first = inspect.getsourcelines(branch)
    assert op.location == hls.SourceLocation(
        __file__, first + 1, lines[1].index("if") + 1
    )
    for raw in range(8):
        x = APyFixed(raw, 2, 1)
        assert kernel.evaluate(x=x).is_identical(branch(x).cast(3, 1))


def test_rejects_dynamic_behavior_before_execution():
    called = False

    def side_effect(x):
        nonlocal called
        called = True
        return x

    def call(x):
        return side_effect(x)

    def shift(x):
        return x >> x

    def stochastic(x):
        return x.cast(1, 1, ap.QuantizationMode.STOCH_EQUAL)

    def mutate(x):
        x <<= 2
        return x

    def saved(x):
        context = APyFixedCastContext(overflow=OverflowMode.SAT)
        with context:
            return x.cast(2, 1)

    for func, reason in [
        (call, "side_effect"),
        (shift, "static"),
        (stochastic, "stochastic"),
        (mutate, "mutating"),
        (saved, "saved cast contexts"),
    ]:
        with pytest.raises(hls.CompileError, match=reason):
            hls.compile(func, inputs={"x": Q(3, 2)})
    assert not called


def test_input_validation():
    def identity(x):
        return x

    with pytest.raises(hls.CompileError, match="inputs"):
        hls.compile(identity, inputs={})
    with pytest.raises(hls.CompileError, match="APyFixed"):
        hls.compile(identity, inputs={"x": 1})
    kernel = hls.compile(identity, inputs={"x": Q(2, 3)})
    with pytest.raises(ValueError, match="format"):
        kernel.evaluate(x=APyFixed(0, 3, 2))
    with pytest.raises(ValueError, match="names"):
        kernel.evaluate(y=APyFixed(0, 2, 3))
