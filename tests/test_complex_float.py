"""Complex floating-point replay, component lowering and hardware exports."""

import os
import shutil
import subprocess
from itertools import product

import pytest
from apytypes import (
    APyCFloat,
    APyCFloatArray,
    APyFloat,
    APyFloatAccumulatorContext,
    APyFloatArray,
    APyFloatQuantizationContext,
)
from apytypes import QuantizationMode as Q

import apytypes_hls as hls
from apytypes_hls.mlir import interpret, parse_module

C = hls.ComplexFloatFormat


def arithmetic(x, y):
    return x + y, x - y, x * y, x / y


def divide(x, y):
    return x / y


def test_format_constants_and_promotion():
    bias = APyCFloat.from_bits((0x80, 0x10), 4, 3, 6)

    def run(x, y):
        scale = APyCFloat.from_complex(1 - 0.5j, 4, 3, 6)
        z = (x + y) * scale + bias
        return z, -z, +z, z.conj(), z.real, z.imag, x == y, x != y

    fmt = C(4, 3, 6)
    assert fmt.bits == 16 and fmt.component == hls.FloatFormat(4, 3, 6)
    assert fmt.from_bits(0x1080).is_identical(bias)
    assert C.of(bias) == fmt and C(5, 10).bias == 15
    y = APyFloat.from_float(-0.25, 4, 3, 6)
    k = hls.compile(run, inputs={"x": bias, "y": y})
    assert k == hls.compile(run, inputs={"x": fmt, "y": fmt.component})
    assert "!apy.cfloat<4, 3, 6>" in k.export_mlir()
    module = parse_module(k.export_mlir())
    for raw in (0x1080, 0, 0x80, 0x79, 0x0123, 0xB44C):
        x = fmt.from_bits(raw)
        expected = run(x, y)
        for result in (k.evaluate(x=x, y=y), interpret(module, x, y)):
            assert [v.to_bits() for v in result[:-2]] == [
                v.to_bits() for v in expected[:-2]
            ]
            assert result[-2:] == expected[-2:]


@pytest.mark.parametrize("mode", [Q.TIES_EVEN, Q.TO_ZERO, Q.TO_NEG])
def test_each_rounding_boundary(mode):
    a, b = C(4, 3, 6), C(5, 5, 14)
    k = hls.compile(arithmetic, inputs={"x": a, "y": b}, float_quantization=mode)
    split = k.lower_complex()
    assert split.operation_counts()["fmul"] == 7
    assert split.operation_counts()["fdiv"] == 3
    module = parse_module(split.export_mlir())
    for left, right in product(
        (1.375 - 2.25j, -0.75j, -1.5 + 2.5j),
        (1.7 + 0.2j, -0.5 + 2.125j, 0.75 - 0.75j, 0j),
    ):
        x, y = a.from_float(left), b.from_float(right)
        with APyFloatQuantizationContext(mode):
            expected = arithmetic(x, y)
        args = x.real, x.imag, y.real, y.imag
        assert [v.to_bits() for v in k.evaluate(x=x, y=y)] == [
            v.to_bits() for v in expected
        ]
        pairs = split.evaluate(
            **dict(zip((v.name for v in split.inputs), args, strict=True))
        )
        bits = [part for z in expected for part in z.to_bits()]
        assert [v.to_bits() for pair in pairs for v in pair] == bits
        assert [v.to_bits() for v in interpret(module, *args)] == bits


def test_complex_division_special_values():
    fmt = C(4, 3)
    k = hls.compile(divide, inputs={"x": fmt, "y": fmt}).lower_complex()
    x = fmt.from_float(1 - 2j)
    for raw in ((0, 0), (128, 0), (0, 128), (0, 56), (0, 249), (121, 56), (120, 0)):
        y = fmt.from_bits(raw)
        re, im = k.evaluate(x_re=x.real, x_im=x.imag, y_re=y.real, y_im=y.imag)
        assert (re.to_bits(), im.to_bits()) == (x / y).to_bits()


def test_cast_context_and_branches():
    def run(x, y, flag):
        with APyFloatQuantizationContext(Q.TO_ZERO):
            v = (x * (0.25 + 1j)).cast(5, 3)
            if flag:
                v = y.conj()
        return v.cast(6, 8, quantization=Q.TIES_EVEN)

    x, y = C(5, 5).from_float(1.1 + 1.3j), C(6, 7).from_float(0.7 - 0.1j)
    k = hls.compile(run, inputs={"x": x, "y": y, "flag": bool})
    for flag in (False, True):
        expected = run(x, y, flag)
        assert k.evaluate(x=x, y=y, flag=flag).is_identical(expected)
        parts = k.lower_complex().evaluate(
            x_re=x.real, x_im=x.imag, y_re=y.real, y_im=y.imag, flag=flag
        )
        assert tuple(v.to_bits() for v in parts) == expected.to_bits()


def test_arrays_and_accumulator():
    def run(x, y):
        coeff = APyCFloatArray.from_complex([1j, 1 - 0.5j], 5, 4)
        x[::-1] = (x * coeff).cast(5, 4)
        with APyFloatAccumulatorContext(6, 7, quantization=Q.TIES_EVEN):
            dot = x @ y.conj()
        return x, dot, x.sum(), x.convolve(y), x / y, x.H

    x = APyCFloatArray.from_complex([1.25 - 0.5j, 2.5j], 5, 4)
    y = APyCFloatArray.from_complex([-1.125j, 1.5 + 2j], 5, 4)
    k = hls.compile(run, inputs={"x": x, "y": y})
    assert "!apy.array<2, !apy.cfloat<5, 4, 15>>" in k.export_mlir()
    expected = run(x.copy(), y)
    for result in (
        k.evaluate(x=x.copy(), y=y),
        interpret(parse_module(k.export_mlir()), x.copy(), y),
    ):
        assert all(v.is_identical(e) for v, e in zip(result, expected, strict=True))

    def parts(v):
        if isinstance(v, APyCFloat):
            return v.real, v.imag
        return tuple(
            APyFloatArray.from_bits(
                [z.to_bits()[i] for z in v], v.exp_bits, v.man_bits, v.bias
            )
            for i in range(2)
        )

    a, b = parts(x)
    c, d = parts(y)
    result = k.lower_complex().evaluate(x_re=a, x_im=b, y_re=c, y_im=d)
    for pair, z in zip(result, expected, strict=True):
        assert all(v.is_identical(e) for v, e in zip(pair, parts(z), strict=True))
    assert "ac_complex<ac_float" in k.export_cpp("catapult")
    assert "std::complex<ap_float" in k.export_cpp("vitis", allow_flush_to_zero=True)


def test_export_policies():
    fmt = C(5, 10)
    k = hls.compile(arithmetic, inputs={"x": fmt, "y": fmt})
    with pytest.raises(hls.CompileError, match="subnormal"):
        k.export_cpp()
    with pytest.raises(hls.CompileError, match="floating"):
        k.export_xls()
    with pytest.raises(hls.CompileError, match="floating"):
        k.export_cpp("ac_fixed")
    with pytest.raises(hls.CompileError, match="binary32"):
        k.export_project("dynamatic")
    with pytest.raises(hls.CompileError, match="3m"):
        k.lower_complex(multiplication="3m")
    assert "ac_complex<ac_float<12, 2, 5, AC_RND_CONV>>" in k.export_cpp("ac_float")
    assert "ac_complex" not in k.export_cpp("catapult", complex_layout="split")
    assert "std::complex<ap_float<16, 5>>" in k.export_cpp(allow_flush_to_zero=True)
    assert "std::complex" not in k.export_cpp(
        "vitis", complex_layout="split", allow_flush_to_zero=True
    )
    files = k.export_project("bambu")
    assert "double x_re" in files["arithmetic.c"] and "--fp-format" in files["run.sh"]


@pytest.mark.parametrize("target", ["catapult", "bambu", "dynamatic"])
def test_host_simulation(tmp_path, target):
    """Run the actual native AC and split binary32 interfaces."""

    def dot(v):
        return v @ v.conj()

    ac = target == "catapult"
    fmt = C(5, 5) if ac else C(8, 23)
    k = hls.compile(arithmetic, inputs={"x": fmt, "y": fmt})
    vector = hls.compile(dot, inputs={"v": hls.ArrayFormat(fmt, 2)})
    source = k.export_cpp(target) + vector.export_cpp(target)
    if ac:
        include = os.getenv("AC_FLOAT_INCLUDE")
        if not include:
            pytest.skip("set AC_FLOAT_INCLUDE for C++ simulation")
        command = [os.getenv("CXX", "g++"), "-std=c++14", "-I", include]
        call = """
            using F = ac_float<7, 2, 5, AC_RND_CONV>;
            using Z = ac_complex<F>;
            Z v[2] = {Z(F(a), F(b)), Z(F(c), F(d))};
            Z z[5];
            arithmetic(v[0], v[1], z[0], z[1], z[2], z[3]);
            z[4] = dot(v);
            for (auto &t : z)
                printf("%.17g %.17g ", t.r().to_double(), t.i().to_double());
        """
    else:
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            pytest.skip("C99 compiler required")
        command = [cc, "-std=c99", "-ffp-contract=off"]
        call = """
            float re[2] = {a, c}, im[2] = {b, d}, z[10];
            arithmetic(a, b, c, d, z, z+1, z+2, z+3, z+4, z+5, z+6, z+7);
            dot(re, im, z+8, z+9);
            for (int i = 0; i < 10; ++i) printf("%.17g ", z[i]);
        """
    source += (
        """
        #include <stdio.h>
        int main(void) {
            double a, b, c, d;
            while (scanf("%lf %lf %lf %lf", &a, &b, &c, &d) == 4) {
    """
        + call
        + "} return 0; }"
    )
    path = tmp_path / ("host.cpp" if ac else "host.c")
    exe = tmp_path / "host.exe"
    path.write_text(source)
    subprocess.run([*command, path, "-o", exe], check=True)
    values = (-2.0, -0.75, 0.0, 0.375, 1.25)
    vectors, expected = [], []
    for a, b, c, d in product(values, repeat=4):
        if c == d == 0:
            continue
        vectors.append(f"{a} {b} {c} {d}")
        v = APyCFloatArray.from_complex(
            [complex(a, b), complex(c, d)], fmt.exp_bits, fmt.man_bits
        )
        for z in (*arithmetic(v[0], v[1]), dot(v)):
            expected.extend((float(z.real), float(z.imag)))
    actual = subprocess.check_output([exe], input="\n".join(vectors), text=True)
    assert list(map(float, actual.split())) == expected


@pytest.mark.skipif(
    not os.getenv("AP_FLOAT_INCLUDE"), reason="Vitis ap_float headers required"
)
def test_vitis_header_compilation(tmp_path):
    fmt = C(5, 10)
    k = hls.compile(arithmetic, inputs={"x": fmt, "y": fmt})
    path = tmp_path / "native.cpp"
    path.write_text(k.export_cpp("vitis", allow_flush_to_zero=True))
    subprocess.run(
        [
            os.getenv("CXX", "g++"),
            "-std=c++17",
            "-I",
            os.environ["AP_FLOAT_INCLUDE"],
            "-fsyntax-only",
            path,
        ],
        check=True,
    )
