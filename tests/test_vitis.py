"""Backend checks, including optional C simulation with real ap_fixed headers."""

import os
import subprocess
from pathlib import Path

import pytest
from apytypes import (
    APyFixedCastContext,
    APyFloat,
    APyFloatQuantizationContext,
    OverflowMode,
    QuantizationMode,
)

import apytypes_hls as hls


def datapath(x, y):
    p = (x << 1) * (y >> 1)
    return (0.25 - p + (-x)).cast(2, 1)


def test_expression_types_and_wiring():
    kernel = hls.compile(
        datapath, inputs={"x": hls.FixedFormat(2, 2), "y": hls.FixedFormat(2, 1)}
    )
    cpp = kernel.export_cpp(target="vitis")
    assert kernel.export_cpp("vitis", allow_flush_to_zero=True) == cpp
    assert "ap_fixed<3, 2> datapath(ap_fixed<4, 2> x, ap_fixed<3, 2> y)" in cpp
    assert "ap_fixed<4, 3> v0;" in cpp
    assert "v0.range() = x.range();" in cpp
    assert "v1.range() = y.range();" in cpp
    assert "ap_fixed<7, 4> v2 = v0 * v1;" in cpp
    assert 'ap_uint<7>("0x2")' in cpp
    assert "ap_fixed<3, 2, AP_TRN, AP_WRAP>" in cpp
    with pytest.raises(ValueError, match="target"):
        kernel.export_cpp("unknown")


def test_unsupported_policy():
    def jam(x):
        return x.cast(1, 2, QuantizationMode.JAM)

    kernel = hls.compile(jam, inputs={"x": hls.FixedFormat(2, 2)})
    with pytest.raises(hls.CompileError, match="JAM") as exc:
        kernel.export_cpp("vitis")
    assert exc.value.location == kernel.operations[0].location


def test_temporary_names_do_not_shadow_inputs():
    def double_it(v0):
        return v0 + v0

    cpp = hls.compile(double_it, inputs={"v0": hls.FixedFormat(1, 1)}).export_cpp(
        "vitis"
    )
    assert "vv0 = v0 + v0" in cpp


@pytest.mark.parametrize(
    "mode", [QuantizationMode.TIES_EVEN, QuantizationMode.RND_CONV]
)
def test_float_export_preserves_intermediate_precision(mode):
    def multiply_add(x, y, z):
        return x * y + z

    half = hls.FloatFormat(5, 10)
    kernel = hls.compile(
        multiply_add,
        inputs={"x": half, "y": half, "z": hls.FloatFormat(8, 7)},
        float_quantization=mode,
    )
    with APyFloatQuantizationContext(QuantizationMode.TO_ZERO):
        cpp = kernel.export_cpp(allow_flush_to_zero=True)
    assert "#include <ap_float.h>" in cpp and "ap_fixed" not in cpp
    assert "subnormal" in cpp
    assert "ap_float<19, 8> multiply_add(ap_float<16, 5> x," in cpp
    assert "ap_float<16, 5> v0 = x * y;" in cpp
    assert "ap_float<19, 8> v1 = ap_float<19, 8>(v0) + ap_float<19, 8>(z);" in cpp
    with pytest.raises(hls.CompileError, match="allow_flush_to_zero=True"):
        kernel.export_cpp()


def float_datapath(x, y):
    offset = APyFloat.from_bits(0xBC00, 5, 10)
    return ((-x - offset) / (+y)).cast_to_single()


def test_float_cast_signs_division_and_raw_constant():
    half = hls.FloatFormat(5, 10)
    kernel = hls.compile(float_datapath, inputs={"x": half, "y": half})
    cpp = kernel.export_cpp(allow_flush_to_zero=True)
    assert 'v0.bits_ref() = ap_uint<16>("0xbc00");' in cpp
    assert "v1 = -x;" in cpp
    assert "v2 = v1 - v0;" in cpp
    assert "v3 = y;" in cpp
    assert "v4 = v2 / v3;" in cpp
    assert "ap_float<32, 8> v5 = ap_float<32, 8>(v4);" in cpp


def test_float_export_rejects_non_nearest_even_at_each_rounding_site():
    def arithmetic(x):
        a = x * x
        with APyFloatQuantizationContext(QuantizationMode.TO_ZERO):
            return a + x

    def cast(x):
        return (x + x).cast_to_half(quantization=QuantizationMode.TIES_AWAY)

    for func, mode in [(arithmetic, "TO_ZERO"), (cast, "TIES_AWAY")]:
        kernel = hls.compile(func, inputs={"x": hls.FloatFormat(8, 23)})
        with pytest.raises(hls.CompileError, match=mode) as exc:
            kernel.export_cpp(allow_flush_to_zero=True)
        assert exc.value.location == kernel.operations[-1].location


def test_float_ports_and_format_checks():
    def identity(x):
        return x

    def narrow(x):
        return x.cast(5, 10, bias=10)

    half = hls.FloatFormat(5, 10)
    kernel = hls.compile(identity, inputs={"x": half})
    assert "ap_float<16, 5> identity(ap_float<16, 5> x)" in kernel.export_cpp(
        allow_flush_to_zero=True
    )
    with pytest.raises(TypeError, match="bool"):
        kernel.export_cpp(allow_flush_to_zero="False")
    for fmt in (hls.FloatFormat(3, 5), hls.FloatFormat(17, 7), hls.FloatFormat(5, 2)):
        with pytest.raises(hls.CompileError, match="widths"):
            hls.compile(identity, inputs={"x": fmt}).export_cpp(
                allow_flush_to_zero=True
            )
    for func, fmt in [(identity, hls.FloatFormat(5, 10, 10)), (narrow, half)]:
        with pytest.raises(hls.CompileError, match="standard bias"):
            hls.compile(func, inputs={"x": fmt}).export_cpp(allow_flush_to_zero=True)


@pytest.mark.skipif(
    not os.getenv("AP_FLOAT_INCLUDE"), reason="set AP_FLOAT_INCLUDE for Vitis headers"
)
def test_ap_float_header_compilation(tmp_path):
    half = hls.FloatFormat(5, 10)
    kernel = hls.compile(float_datapath, inputs={"x": half, "y": half})
    source = tmp_path / "float_datapath.cpp"
    source.write_text(kernel.export_cpp(allow_flush_to_zero=True), encoding="utf-8")
    subprocess.run(
        [
            os.getenv("CXX", "g++"),
            "-std=c++17",
            "-fsyntax-only",
            "-I",
            os.environ["AP_FLOAT_INCLUDE"],
            source,
        ],
        check=True,
    )


@pytest.mark.skipif(
    not os.getenv("AP_FIXED_INCLUDE"), reason="set AP_FIXED_INCLUDE to run C simulation"
)
def test_c_simulation(tmp_path):
    """Exhaust mixed 4- and 3-bit inputs for every supported rounding rule."""

    def feedback(x, y):
        for i in hls.range(5, unroll=2):
            if x == y:
                return (-x).cast(3, 2)
            if x == i:
                continue
            if x > 1:
                break
            if x < y or x < i - 2:
                x = (x + y + i).cast(2, 2)
            else:
                x = (x - y).cast(2, 2)
        return -x if x < 0 else x

    def enabled(x, y, flag):
        return (flag and -1 <= x < y) or (not flag and x == y)

    source = ["#include <iostream>"]
    calls = []
    expected = []
    x_fmt, y_fmt = hls.FixedFormat(2, 2), hls.FixedFormat(2, 1)
    kernel = hls.compile(feedback, inputs={"x": x_fmt, "y": y_fmt})
    source.append(kernel.export_cpp("vitis"))
    calls.append("std::cout << feedback(x, y).range().to_uint() << ' ';")
    kernel = hls.compile(enabled, inputs={"x": x_fmt, "y": y_fmt, "flag": bool})
    source.append(kernel.export_cpp("vitis"))
    calls.append("std::cout << enabled(x, y, i % 2) << ' ';")
    modes = [
        QuantizationMode.TRN,
        QuantizationMode.TRN_ZERO,
        QuantizationMode.RND,
        QuantizationMode.RND_ZERO,
        QuantizationMode.RND_INF,
        QuantizationMode.RND_MIN_INF,
        QuantizationMode.RND_CONV,
    ]
    for q in modes:
        for o in (OverflowMode.WRAP, OverflowMode.SAT):
            kernel = hls.compile(
                datapath, inputs={"x": x_fmt, "y": y_fmt}, quantization=q, overflow=o
            )
            name = f"test_{q.name}_{o.name}"
            source.append(kernel.export_cpp("vitis").replace("datapath(", f"{name}("))
            calls.append(f"""
                static_assert(decltype({name}(x, y))::width == 3, "width");
                static_assert(decltype({name}(x, y))::iwidth == 2, "integer width");
                std::cout << {name}(x, y).range().to_uint() << ' ';
            """)
    source.append("""
        int main() {
            ap_fixed<4, 2> x;
            ap_fixed<3, 2> y;
            for (int i = 0; i < 16; ++i) {
                for (int j = 0; j < 8; ++j) {
                    x.range() = i;
                    y.range() = j;
    """)
    source.extend(calls)
    source.append("} } }")
    for i in range(16):
        for j in range(8):
            x, y = x_fmt.from_bits(i), y_fmt.from_bits(j)
            expected.append(feedback(x, y).cast(3, 2).to_bits())
            expected.append(int(enabled(x, y, bool(i % 2))))
            for q in modes:
                for o in (OverflowMode.WRAP, OverflowMode.SAT):
                    with APyFixedCastContext(q, o):
                        expected.append(datapath(x, y).to_bits())

    cpp = tmp_path / "simulation.cpp"
    cpp.write_text("\n".join(source), encoding="utf-8")
    exe = tmp_path / "simulation.exe"
    subprocess.run(
        [
            os.getenv("CXX", "g++"),
            "-std=c++14",
            "-I",
            Path(os.environ["AP_FIXED_INCLUDE"]),
            cpp,
            "-o",
            exe,
        ],
        check=True,
    )
    actual = subprocess.check_output([exe], text=True)
    assert list(map(int, actual.split())) == expected
