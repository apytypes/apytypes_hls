"""Compare format inference and raw floating-point results with APyTypes."""

import apytypes as ap
import pytest
from apytypes import APyFloat, APyFloatQuantizationContext, QuantizationMode

import apytypes_hls as hls

F = hls.FloatFormat
Q = QuantizationMode


def multiply_add(u, v, c):
    return u * v + c


def assert_same(actual, expected):
    assert F.of(actual) == F.of(expected)
    assert actual.to_bits() == expected.to_bits()


@pytest.mark.parametrize("mode, expected", [(Q.TIES_EVEN, 0.0), (Q.TO_ZERO, -(2**-11))])
def test_mixed_precision_rounds_each_operation(mode, expected):
    inputs = {
        "u": APyFloat.from_float(1 + 2**-6, 5, 10),
        "v": APyFloat.from_float(1 - 2**-6, 5, 10),
        "c": APyFloat.from_float(-1, 8, 7),
    }
    with APyFloatQuantizationContext(mode):
        kernel = hls.compile(multiply_add, inputs=inputs)
        reference = multiply_add(**inputs)

    assert kernel.operation_counts() == {"fmul": 1, "fadd": 1}
    mul, add = kernel.operations
    assert add.operands[0] == mul.result
    assert mul.result.format == F(5, 10, 15)
    assert add.result.format == F(8, 10, 127)
    assert kernel.output.format.bits == 19
    assert mul.quantization == add.quantization == mode
    assert f"fmul {{round={mode.name}}}" in str(kernel)
    assert f"fadd {{round={mode.name}}} : float<8,10,127>" in kernel.draw_graph()
    with APyFloatQuantizationContext(Q.TO_POS):
        formats = {k: F.of(v) for k, v in inputs.items()}
        assert kernel == hls.compile(
            multiply_add, inputs=formats, float_quantization=mode
        )
        result = kernel.evaluate(**inputs)
        assert ap.get_float_quantization_mode() == Q.TO_POS
    assert_same(result, reference)
    assert float(result) == expected


def test_nested_contexts_and_cast_overrides():
    def nested(x, y):
        with ap.APyFloatQuantizationContext(quantization=Q.TO_ZERO):
            p = x * y
            with APyFloatQuantizationContext(Q.TO_POS):
                a = p.cast(man_bits=2)
                b = x.cast(4, 2, 6, Q.TIES_EVEN)
            c = a - b
        return c / y

    inputs = {
        "x": APyFloat.from_float(1.1875, 4, 5, 5),
        "y": APyFloat.from_float(0.75, 4, 3, 5),
    }
    with APyFloatQuantizationContext(Q.TO_NEG):
        kernel = hls.compile(nested, inputs=inputs)
        assert ap.get_float_quantization_mode() == Q.TO_NEG
        reference = nested(**inputs)
    assert [op.quantization for op in kernel.operations] == [
        Q.TO_ZERO,
        Q.TO_POS,
        Q.TIES_EVEN,
        Q.TO_ZERO,
        Q.TO_NEG,
    ]
    assert kernel.operations[1].result.format == F(4, 2, 7)
    assert kernel.operations[2].result.format == F(4, 2, 6)
    assert_same(kernel.evaluate(**inputs), reference)


def test_literals_constructors_and_custom_bias():
    offset = APyFloat.from_bits(0x20, 4, 3, 5)

    def arithmetic(x):
        with APyFloatQuantizationContext(Q.TO_ZERO):
            a = ap.APyFloat.from_float(1.1875, x.exp_bits, x.man_bits, x.bias)
            b = APyFloat(sign=True, exp=5, man=1, exp_bits=4, man_bits=3, bias=5)
            t = 1.1875 - (+x * a)
            t += b
            return (-t + offset) / APyFloat.from_bits(0x38, 5, 3, 7)

    fmt = F(4, 2, 5)
    kernel = hls.compile(arithmetic, inputs={"x": fmt})
    first, _, literal, *_ = [op for op in kernel.operations if op.opcode == "const"]
    # Constructors and implicit numeric conversions use ties-even, not TO_ZERO.
    assert first.immediate == literal.immediate == fmt.from_float(1.25).to_bits()
    assert kernel.output.format == F(5, 3, 9)
    for raw in range(1 << fmt.bits):
        x = fmt.from_bits(raw)
        assert_same(kernel.evaluate(x=x), arithmetic(x))


def test_standard_cast_helpers():
    def convert(x):
        a = x.cast_to_half(Q.TO_ZERO)
        b = a.cast_to_bfloat16(quantization=Q.TIES_AWAY)
        return b.cast_to_single().cast_to_double()

    kernel = hls.compile(convert, inputs={"x": F(8, 23)})
    assert [op.result.format for op in kernel.operations] == [
        F(5, 10),
        F(8, 7),
        F(8, 23),
        F(11, 52),
    ]
    for raw in (0x3F811FFF, 0x80000000, 0x7F800000, 0x7FA00001):
        x = F(8, 23).from_bits(raw)
        assert_same(kernel.evaluate(x=x), convert(x))


def test_cast_rounding_is_not_taken_from_replay_context():
    def narrow(x):
        return x.cast(man_bits=2)

    def override(x):
        return x.cast(man_bits=2, quantization=Q.TIES_EVEN)

    x = APyFloat.from_float(1.1875, 5, 4)
    with APyFloatQuantizationContext(Q.TO_ZERO):
        down = hls.compile(narrow, inputs={"x": x})
        nearest = hls.compile(override, inputs={"x": x})
    with APyFloatQuantizationContext(Q.TO_POS):
        assert float(down.evaluate(x=x)) == 1.0
        assert float(nearest.evaluate(x=x)) == 1.25
        assert ap.get_float_quantization_mode() == Q.TO_POS


@pytest.mark.parametrize("raw", [0, 0x8000, 1, 0x7C00, 0xFC00, 0x7D55, 0xFE01])
def test_raw_constants_round_trip_without_python_float_conversion(raw):
    def constant():
        return APyFloat.from_bits(raw, exp_bits=5, man_bits=10)

    kernel = hls.compile(constant, inputs={})
    assert kernel.output.format == F(5, 10)
    assert kernel.evaluate().to_bits() == raw


def test_all_small_patterns_include_zeros_subnormals_infinities_and_nans():
    def ratio(x, y):
        return (x / y).cast(exp_bits=3, man_bits=1)

    fmt = F(2, 2)
    kernel = hls.compile(ratio, inputs={"x": fmt, "y": fmt})
    for i in range(1 << fmt.bits):
        for j in range(1 << fmt.bits):
            x, y = fmt.from_bits(i), fmt.from_bits(j)
            assert_same(kernel.evaluate(x=x, y=y), ratio(x, y))


def test_contexts_are_independent():
    def independent(x, y):
        with (
            ap.APyFixedCastContext(quantization=Q.TRN_ZERO),
            APyFloatQuantizationContext(Q.TO_POS),
        ):
            t = x.cast(2, 1)
            return y.cast(5, t.frac_bits + 2)

    kernel = hls.compile(independent, inputs={"x": hls.FixedFormat(3, 2), "y": F(8, 7)})
    fixed, floating = kernel.operations
    assert fixed.quantization == Q.TRN_ZERO
    assert fixed.overflow == ap.OverflowMode.WRAP
    assert floating.quantization == Q.TO_POS
    assert floating.overflow is None


def test_stochastic_rejection_preserves_random_stream():
    def product(x):
        return x * x

    def stochastic_cast(x):
        return x.cast(man_bits=2, quantization=Q.STOCH_WEIGHTED)

    def seeded(x):
        with APyFloatQuantizationContext(Q.STOCH_EQUAL, seed=7):
            return x + x

    x = APyFloat.from_float(1.25, 4, 3)
    with APyFloatQuantizationContext(Q.STOCH_EQUAL, seed=23):
        reference = [(x * x).to_bits() for _ in range(32)]
    with APyFloatQuantizationContext(Q.STOCH_EQUAL, seed=23):
        for func in (product, stochastic_cast, seeded):
            with pytest.raises(hls.CompileError, match="stochastic") as exc:
                hls.compile(func, inputs={"x": x})
            assert exc.value.location is not None
        kernel = hls.compile(product, inputs={"x": x}, float_quantization=Q.TIES_EVEN)
        kernel.evaluate(x=x)
        assert ap.get_float_quantization_mode() == Q.STOCH_EQUAL
        assert [(x * x).to_bits() for _ in range(32)] == reference


def test_invalid_formats_and_unsupported_operations():
    def identity(x):
        return x

    def mixed(x, y):
        return x + y

    def shift(x):
        return x << 1

    with pytest.raises(ValueError):
        F(5, -1)
    with pytest.raises(ValueError):
        F(4, 3, -1)
    with pytest.raises(hls.CompileError, match="mixed"):
        hls.compile(mixed, inputs={"x": F(5, 10), "y": hls.FixedFormat(3, 2)})
    with pytest.raises(hls.CompileError, match="shifts"):
        hls.compile(shift, inputs={"x": F(5, 10)})
    kernel = hls.compile(identity, inputs={"x": F(5, 10)})
    for other in (F(8, 7), F(5, 10, 10), hls.FixedFormat(5, 11)):
        with pytest.raises(ValueError, match="format"):
            kernel.evaluate(x=other.from_bits(0))
    with pytest.raises(hls.CompileError, match="floating-point ports"):
        kernel.export_cpp()
    add = hls.compile(mixed, inputs={"x": F(5, 10), "y": F(8, 7)})
    with pytest.raises(hls.CompileError, match="subnormals") as exc:
        add.export_cpp()
    assert exc.value.location == add.operations[0].location
