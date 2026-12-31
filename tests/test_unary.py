"""Real absolute value and scalar zero tests across replay and export."""

import pytest
from apytypes import APyFixedArray, APyFloatArray

import apytypes_hls as hls
from apytypes_hls.mlir import interpret, parse_module


def magnitude(x):
    return abs(x)


def zero(x):
    return x.is_zero


@pytest.mark.parametrize(
    "fmt, result",
    [
        (hls.FixedFormat(3, 2), hls.FixedFormat(4, 2)),
        (hls.FloatFormat(4, 3, 6), hls.FloatFormat(4, 3, 6)),
    ],
)
def test_real_unary(fmt, result):
    def inspect_value(x):
        return abs(x), x.is_zero

    kernel = hls.compile(inspect_value, inputs={"x": fmt})
    assert tuple(v.format for v in kernel.outputs) == (result, hls.BoolFormat())
    module = parse_module(kernel.export_mlir())
    # Include the fixed minimum, both zeros, subnormals, infinities and NaNs.
    for raw in range(1 << fmt.bits):
        x = fmt.from_bits(raw)
        for value, flag in (kernel.evaluate(x=x), interpret(module, x)):
            assert value.to_bits() == abs(x).to_bits()
            assert flag is x.is_zero


@pytest.mark.parametrize(
    "fmt", [hls.ComplexFixedFormat(2, 2), hls.ComplexFloatFormat(4, 3)]
)
def test_complex_zero(fmt):
    kernel = hls.compile(zero, inputs={"x": fmt})
    module = parse_module(kernel.export_mlir())
    split = kernel.lower_complex()
    sign = 1 << (fmt.component.bits - 1)
    for raw in [(0, 0), (1, 0), (0, 1), (sign, sign), (0, 2 * sign - 1)]:
        x = fmt.from_bits(raw)
        assert kernel.evaluate(x=x) is x.is_zero
        assert interpret(module, x) == (x.is_zero,)
        assert split.evaluate(x_re=x.real, x_im=x.imag) is x.is_zero


@pytest.mark.parametrize(
    "fmt", [hls.ComplexFixedFormat(2, 2), hls.ComplexFloatFormat(4, 3)]
)
def test_complex_magnitude_rejected(fmt):
    with pytest.raises(hls.CompileError, match="real value"):
        hls.compile(magnitude, inputs={"x": fmt})
    with pytest.raises(hls.CompileError, match="real value"):
        hls.compile(magnitude, inputs={"x": hls.ArrayFormat(fmt, 2)})


@pytest.mark.parametrize(
    "x",
    [
        APyFixedArray.from_float([-4, 0, 1.25], 3, 2),
        APyFloatArray.from_bits([0x80, 0xFF, 0x81], 4, 3),
    ],
)
def test_array_magnitude(x):
    kernel = hls.compile(magnitude, inputs={"x": x})
    assert kernel.evaluate(x=x).is_identical(abs(x))
    assert interpret(parse_module(kernel.export_mlir()), x)[0].is_identical(abs(x))
    with pytest.raises(hls.CompileError, match="is_zero"):
        hls.compile(zero, inputs={"x": x})


def test_magnitude_export():
    fixed = hls.compile(magnitude, inputs={"x": hls.FixedFormat(3, 2)})
    assert "ac_fixed<6, 4, true>" in fixed.export_cpp("catapult")
    assert "ap_fixed<6, 4>" in fixed.export_cpp("vitis")
    assert "bits[6] = neg(" in fixed.export_xls()
    floating = hls.compile(magnitude, inputs={"x": hls.FloatFormat(8, 23)})
    assert "bits_ref()[31] = 0" in floating.export_cpp(
        "vitis", allow_flush_to_zero=True
    )
    assert "fabsf(x)" in floating.export_c("bambu")
    assert "ac_float<25, 2, 8" in floating.export_cpp("catapult")
