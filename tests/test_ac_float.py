"""Check Catapult dispatch, AC floating-point types and host simulation."""

import os
import subprocess
from dataclasses import replace
from itertools import product

import pytest
from apytypes import APyFloat, APyFloatQuantizationContext, QuantizationMode

import apytypes_hls as hls

F = hls.FloatFormat
Q = QuantizationMode


def multiply_add(u, v, c):
    return u * v + c


def mixed(mode):
    half = F(5, 10)
    return hls.compile(
        multiply_add,
        inputs={"u": half, "v": half, "c": F(8, 7)},
        float_quantization=mode,
    )


def datapath(x, y):
    offset = APyFloat.from_bits(0xBC00, 5, 10)
    with APyFloatQuantizationContext(Q.TO_ZERO):
        diff = -x - offset
    return (diff / (+y)).cast(5, 2, quantization=Q.TIES_EVEN)


def test_catapult_uses_typed_mixed_precision():
    kernel = mixed(Q.TRN_ZERO)
    cpp = kernel.export_cpp("catapult")
    assert cpp.replace("#pragma hls_design top\n", "") == kernel.export_cpp("ac_float")
    assert "#pragma hls_design top" in cpp and "#include <ac_float.h>" in cpp
    assert "ac_float<12, 2, 8, AC_TRN_ZERO> multiply_add(" in cpp
    assert "ac_float<9, 2, 8, AC_RND_CONV> c" in cpp
    assert "ac_float<12, 2, 5, AC_TRN_ZERO> vv0 = u * v;" in cpp
    assert "ac_float<12, 2, 8, AC_TRN_ZERO> vv1;" in cpp
    assert "vv1.add(vv0, c);" in cpp
    with pytest.raises(hls.CompileError, match="one format"):
        kernel.export_project("bambu")


def test_per_operation_modes_and_constants():
    kernel = hls.compile(
        datapath, inputs={"x": F(5, 10), "y": F(5, 10)}, float_quantization=Q.TIES_AWAY
    )
    cpp = kernel.export_cpp("ac_float")
    assert "ac_fixed<12, 2, true> v0_m = 0;" in cpp
    assert "ac_int<12, false>(0xc00u)" in cpp
    assert "ac_float<12, 2, 5, AC_TRN_ZERO> v2;" in cpp
    assert "v2.sub(v1, v0);" in cpp
    assert "ac_float<12, 2, 5, AC_RND_INF> v4 =" in cpp
    assert "ac_float<4, 2, 5, AC_RND_CONV> v5 = v4;" in cpp


def test_exact_wide_constant():
    def constant():
        return APyFloat.from_bits((127 * 2**58) + 1, 8, 58)

    cpp = hls.compile(constant, inputs={}).export_cpp("catapult")
    assert "ac_float<60, 2, 8, AC_RND_CONV> constant()" in cpp
    assert "set_slc(0, ac_int<32, false>(0x1u))" in cpp
    assert "set_slc(32, ac_int<28, false>(0x4000000u))" in cpp


@pytest.mark.parametrize("bits", [0x8000, 0x7C00, 0xFC00, 0x7E00])
def test_unrepresentable_constants(bits):
    def constant():
        return APyFloat.from_bits(bits, 5, 10)

    kernel = hls.compile(constant, inputs={})
    with pytest.raises(hls.CompileError, match="negative zero") as exc:
        kernel.export_cpp("catapult")
    assert exc.value.location == kernel.operations[0].location


def test_unsupported_formats_and_rounding():
    def identity(x):
        return x

    for fmt, reason in [
        (F(5, 10, 7), "standard bias"),
        (F(1, 2), "exponent bits"),
        (hls.FixedFormat(3, 5), "fixed-point"),
    ]:
        with pytest.raises(hls.CompileError, match=reason):
            hls.compile(identity, inputs={"x": fmt}).export_cpp("ac_float")
    kernel = mixed(Q.TO_POS)
    with pytest.raises(hls.CompileError, match="TO_POS") as exc:
        kernel.export_cpp("catapult")
    assert exc.value.location == kernel.operations[0].location


def test_invalid_division_and_exponent_growth():
    def divide(x):
        return x / 0.0

    def square(x):
        return x * x

    for fn, fmt, reason in [
        (divide, F(5, 10), "division by zero"),
        (square, F(30, 3), "29 exponent bits"),
    ]:
        kernel = hls.compile(fn, inputs={"x": fmt})
        with pytest.raises(hls.CompileError, match=reason) as exc:
            kernel.export_cpp("catapult")
        assert exc.value.location == kernel.operations[-1].location


@pytest.mark.skipif(
    not os.getenv("AC_FLOAT_INCLUDE"), reason="set AC_FLOAT_INCLUDE for HLSLibs headers"
)
def test_c_simulation(tmp_path):
    """Compare values because AC and :class:`~apytypes.APyFloat` encodings differ."""
    source = ["#include <iostream>", "#include <iomanip>"]
    calls = ["int main() {", "std::cout << std::setprecision(17);"]
    expected = []
    for mode in (Q.TIES_EVEN, Q.TO_ZERO):
        kernel = replace(mixed(mode), name=f"mac_{mode.name}")
        source.append(kernel.export_cpp("catapult"))
        args = (1 + 2**-6, 1 - 2**-6, -1.0)
        arguments = ", ".join(map(str, args))
        calls.append(f"std::cout << {kernel.name}({arguments}).to_double() << ' ';")
        values = [v.format.from_float(x) for v, x in zip(kernel.inputs, args)]
        with APyFloatQuantizationContext(mode):
            expected.append(float(multiply_add(*values)))

    def ratio(x, y):
        return x / y

    def feedback(x, y):
        for i in hls.range(5, unroll=2):
            if x == y:
                return -x
            if x < -2:
                break
            if x == i:
                continue
            x = x + y if x < i - 2 else x - y
        return x

    def select(x, y):
        return x if x < 0 else y

    def enabled(x, flag):
        return flag and -2 < x < 1

    kernel = hls.compile(select, inputs={"x": F(5, 10), "y": F(8, 7)})
    source.append(kernel.export_cpp("ac_float"))
    source.append(
        hls.compile(enabled, inputs={"x": F(5, 10), "flag": True}).export_cpp(
            "catapult"
        )
    )
    for x, y in ((-1.125, 3.0), (1.125, -3.0)):
        calls.append(f"std::cout << select({x}, {y}).to_double() << ' ';")
        expected.append(float(select(F(5, 10).from_float(x), F(8, 7).from_float(y))))
        calls.append(f"std::cout << enabled({x}, true) << ' ';")
        expected.append(int(enabled(F(5, 10).from_float(x), True)))

    fmt = F(5, 3)
    values = [-2.0, -1.625, -1.0, -0.75, 0.25, 0.875, 1.0, 1.375, 1.875, 3.0]
    literals = ", ".join(map(str, values))
    calls.append(f"double a[] = {{{literals}}};")
    calls.append("for (double x : a) for (double y : a) {")
    modes = [
        Q.TO_NEG,
        Q.TO_ZERO,
        Q.TIES_NEG,
        Q.TIES_POS,
        Q.TIES_EVEN,
        Q.TIES_ODD,
        Q.TIES_AWAY,
        Q.TIES_ZERO,
    ]
    functions = (ratio, datapath, feedback)
    for fn, mode in product(functions, modes):
        kernel = hls.compile(fn, inputs={"x": fmt, "y": fmt}, float_quantization=mode)
        name = f"{fn.__name__}_{mode.name}"
        source.append(replace(kernel, name=name).export_cpp("ac_float"))
        calls.append(f"std::cout << {name}(x, y).to_double() << ' ';")
    for x, y, fn, mode in product(values, values, functions, modes):
        with APyFloatQuantizationContext(mode):
            expected.append(float(fn(fmt.from_float(x), fmt.from_float(y))))

    cpp, exe = tmp_path / "float.cpp", tmp_path / "float.exe"
    cpp.write_text("\n".join([*source, *calls, "} }"]), encoding="utf-8")
    subprocess.run(
        [
            os.getenv("CXX", "g++"),
            "-std=c++14",
            "-I",
            os.environ["AC_FLOAT_INCLUDE"],
            cpp,
            "-o",
            exe,
        ],
        check=True,
    )
    actual = subprocess.check_output([exe], text=True)
    assert list(map(float, actual.split())) == expected
