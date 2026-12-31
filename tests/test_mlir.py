"""Verify the registered APy dialect and execute serialized modules with xDSL."""

from itertools import product

import pytest
from apytypes import (
    APyCFixedArray,
    APyFixed,
    APyFixedArray,
    APyFloatArray,
    QuantizationMode,
)
from test_portable import _xls_vectors, filter_kernel
from xdsl.dialects import scf
from xdsl.utils.exceptions import VerifyException

import apytypes_hls as hls
from apytypes_hls.mlir import FixedType, interpret, parse_module


def test_filter_step():
    kernel = filter_kernel()
    module = kernel.to_mlir()
    mul = next(op for op in module.walk() if op.name == "apy.mul")
    assert mul.results[0].type == FixedType(hls.FixedFormat(5, 9))
    text = kernel.export_mlir()
    assert "@filter_step(%x: !apy.fixed<3, 5>" in text
    assert '"apy.cast"' in text and 'quantization = "TRN", overflow = "WRAP"' in text
    assert "loc(" not in text
    debug = kernel.export_mlir(debug=True)
    assert 'test_portable.py":' in debug
    assert str(parse_module(debug)) == text.strip()
    assert str(parse_module(text)) == str(module)


def test_verification():
    text = filter_kernel().export_mlir()
    with pytest.raises(VerifyException, match="result format"):
        parse_module(text.replace("!apy.fixed<5, 9>", "!apy.fixed<4, 9>"))
    with pytest.raises(VerifyException, match="overflow mode"):
        parse_module(text.replace('"WRAP"', '"UNKNOWN"'))


def test_raw_constants_and_nested_returns():
    def constants(x):
        return x, (APyFixed(-1, int_bits=70, frac_bits=13), x < 0)

    kernel = hls.compile(constants, inputs={"x": hls.FixedFormat(-2, 8)})
    x = kernel.inputs[0].format.from_bits(47)
    a, b, flag = interpret(parse_module(kernel.export_mlir()), x)
    assert a.is_identical(x) and b.to_bits() == 2**83 - 1 and flag is True


def test_mixed_float_rounding():
    def compute(x, y):
        return (x * y).cast(4, 3, bias=5), (x + y).cast(6, 12)

    a, b = hls.FloatFormat(5, 10), hls.FloatFormat(8, 7)
    kernel = hls.compile(
        compute, inputs={"x": a, "y": b}, float_quantization=QuantizationMode.TO_ZERO
    )
    text = kernel.export_mlir()
    assert "!apy.float<4, 3, 5>" in text
    assert 'quantization = "TO_ZERO"' in text
    module = parse_module(text)
    for x, y in product([0.0, -0.0, 0.125, 1.625], [-2.5, 3, 0.0]):
        args = a.from_float(x), b.from_float(y)
        expected = kernel.evaluate(x=args[0], y=args[1])
        for actual, ref in zip(interpret(module, *args), expected, strict=True):
            assert actual.is_identical(ref)


def test_memory_and_control_flow():
    @hls.partition("x", kind="cyclic", factor=2)
    @hls.interface("y", mode="bram", storage_type="ram_2p")
    def update(x, y, n):
        for i in range(3, -1, -1):
            if i == n:
                break
            y[i] = (x[i, ::-1] + x[0, :1]).cast(4, 4)

    fmt = hls.ArrayFormat(hls.FixedFormat(4, 4), (4, 3))
    kernel = hls.compile(
        update, inputs={"x": fmt, "y": fmt, "n": hls.IndexFormat(-1, 3)}
    )
    text = kernel.export_mlir()
    assert "apy.partition" in text and 'storage_type = "ram_2p"' in text
    assert "step = -1 : i64" in text
    module = parse_module(text)
    assert any(isinstance(op, scf.IfOp) for op in module.walk())
    x = APyFixedArray.from_float([[1, 2, 3], [4, 5, 6], [-1, 0, 1], [1, -2, 3]], 4, 4)
    with pytest.raises(ValueError, match="alias"):
        interpret(module, x, x, 0)
    with pytest.raises(ValueError, match="argument 2"):
        interpret(module, x, fmt.zeros(), 4)
    with pytest.raises(ValueError, match="argument 1"):
        interpret(module, x, x[0], 0)
    for n in range(-1, 4):
        y, expected = fmt.zeros(), fmt.zeros()
        update(x, expected, n)
        assert interpret(module, x, y, n) == ()
        assert y.is_identical(expected)


def test_float_reductions_and_rom():
    taps = APyFloatArray.from_float([1.5, -0.25], 5, 10)

    def reduce(x):
        return x @ taps, x[0].convolve(taps)

    x = APyFloatArray.from_float([[1, -1], [0.125, 3.25]], 5, 10)
    kernel = hls.compile(reduce, inputs={"x": x})
    module = parse_module(kernel.export_mlir())
    assert any(op.name == "apy.rom" for op in module.walk())
    for actual, ref in zip(interpret(module, x), reduce(x), strict=True):
        assert actual.is_identical(ref)


def _unpack(fmt, raw):
    if isinstance(fmt, hls.IndexFormat):
        return raw - (1 << fmt.bits) if raw >> (fmt.bits - 1) else raw
    if isinstance(fmt, hls.BoolFormat):
        return bool(raw)
    if isinstance(fmt, hls.ArrayFormat):
        word = fmt.element
        mask = (1 << word.bits) - 1
        data = [(raw >> i) & mask for i in range(0, fmt.bits, word.bits)]
        if isinstance(word, hls.ComplexFixedFormat):
            pairs = [word.from_bits(n).to_bits() for n in data]
            return APyCFixedArray(pairs, word.int_bits, word.frac_bits).reshape(
                fmt.shape
            )
        return APyFixedArray(data, word.int_bits, word.frac_bits).reshape(fmt.shape)
    return fmt.from_bits(raw)


def _pack(fmt, value):
    if isinstance(fmt, hls.ArrayFormat):
        return sum(
            _pack(fmt.element, n) << (i * fmt.element.bits)
            for i, n in enumerate(value.reshape(-1))
        )
    if isinstance(fmt, hls.ComplexFixedFormat):
        re, im = value.to_bits()
        return re | (im << fmt.component.bits)
    if isinstance(fmt, hls.FixedFormat):
        return value.to_bits()
    return int(value) & ((1 << fmt.bits) - 1)


def test_division_precision_and_zero():
    def divide(x, y):
        return x / y

    fmt = hls.FixedFormat(3, 5)
    kernel = hls.compile(divide, inputs={"x": fmt, "y": fmt})
    module = kernel.to_mlir()
    assert kernel.output.format == hls.FixedFormat(9, 8)
    x, y = fmt.from_float(-1), fmt.from_float(3)
    expected = APyFixed(-85, 9, 8)
    assert kernel.evaluate(x=x, y=y).is_identical(expected)
    assert interpret(module, x, y)[0].is_identical(expected)
    with pytest.raises(ZeroDivisionError):
        kernel.evaluate(x=x, y=fmt.from_bits(0))
    with pytest.raises(ZeroDivisionError):
        interpret(module, x, fmt.from_bits(0))


def test_portable_vectors():
    # Compare against the same packed APyTypes oracles as the XLS RTL tests.
    for kernel, cases in _xls_vectors(include_zero_divisors=False):
        module = parse_module(kernel.export_mlir())
        for raw, expected in cases:
            args = [
                _unpack(v.format, n) for v, n in zip(kernel.inputs, raw, strict=True)
            ]
            result = 0
            for port, value in zip(
                kernel.outputs, interpret(module, *args), strict=True
            ):
                result = (result << port.format.bits) | _pack(port.format, value)
            assert result == expected, (kernel.name, raw)
