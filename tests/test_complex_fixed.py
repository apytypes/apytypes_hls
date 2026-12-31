"""Complex fixed-point semantics, split lowering and native interfaces."""

import os
import shutil
import subprocess
from itertools import product

import pytest
from apytypes import (
    APyCFixed,
    APyCFixedArray,
    APyFixed,
    APyFixedAccumulatorContext,
    OverflowMode,
    QuantizationMode,
)

import apytypes_hls as hls
from apytypes_hls.mlir import interpret, parse_module

C = hls.ComplexFixedFormat


def multiply(x, y):
    return x * y


def divide(x, y):
    return x / y


def datapath(x, y):
    return ((-x * y.conj() + (0.25 - 0.5j)) >> 1).cast(
        2, 2, QuantizationMode.TIES_EVEN, OverflowMode.SAT
    )


def test_full_precision():
    fmt = C(2, 1)
    assert fmt.bits == 6 and fmt.component == hls.FixedFormat(2, 1)
    assert fmt.from_bits(0b110001).to_bits() == (1, 6)
    kernel = hls.compile(multiply, inputs={"x": fmt, "y": fmt})
    assert kernel.output.format == C(5, 2)
    assert kernel.operation_counts() == {"mul": 1}
    split = kernel.lower_complex()
    assert split.operation_counts() == {"mul": 4, "sub": 1, "add": 1}
    three = kernel.lower_complex(multiplication="3m")
    assert three.operation_counts()["mul"] == 3
    parse_module(three.export_mlir())
    with pytest.raises(ValueError, match="multiplication"):
        kernel.lower_complex(multiplication="invalid")
    for i, j in product(range(64), repeat=2):
        x, y = fmt.from_bits(i), fmt.from_bits(j)
        expected = x * y
        assert kernel.evaluate(x=x, y=y).is_identical(expected)
        for lowered in (split, three):
            re, im = lowered.evaluate(
                x_re=x.real, x_im=x.imag, y_re=y.real, y_im=y.imag
            )
            assert re.is_identical(expected.real) and im.is_identical(expected.imag)


def test_minimum_negation():
    def run(x):
        y = -x
        return (
            y,
            y.cast(3, 1),
            y.cast(2, 1, overflow=OverflowMode.SAT),
            y * x,
            y.real + x,
            y.real == 2,
        )

    fmt = C(2, 1)
    split = hls.compile(run, inputs={"x": fmt}).lower_complex()
    module = parse_module(split.export_mlir())
    for raw in range(64):
        x = fmt.from_bits(raw)
        expected = run(x)
        result = interpret(module, x.real, x.imag)
        assert [v.to_bits() for v in result[:-1]] == [
            bits for z in expected[:-1] for bits in z.to_bits()
        ]
        assert result[-1] == expected[-1]


def test_constants_real_promotion_and_feedback():
    bias = APyCFixed((7, 8), 2, 2)

    def run(x, x_re, flag):
        z = APyCFixed.from_complex(1 - 0.25j, 2, 2)
        for _ in range(3):
            z = (x * z + bias - x_re).cast(2, x.bits - x.int_bits)
        return (z.conj() if flag else -z), z.real, z.imag, z != x

    x = C(2, 2).from_float(-2 - 2j)
    r = APyFixed.from_float(0.5, 3, 3)
    kernel = hls.compile(run, inputs={"x": x, "x_re": r, "flag": bool})
    split = kernel.lower_complex()
    assert len({v.name for v in split.inputs}) == 4
    module = parse_module(kernel.export_mlir())
    for flag in (True, False):
        expected, re, im, pred = run(x, r, flag)
        for z, a, b, same in (
            kernel.evaluate(x=x, x_re=r, flag=flag),
            interpret(module, x, r, flag),
        ):
            assert z.is_identical(expected.cast(3, 2))
            assert a.is_identical(re) and b.is_identical(im) and same == pred
        (a, b), *_ = split.evaluate(
            **dict(zip((v.name for v in split.inputs), (x.real, x.imag, r, flag)))
        )
        assert a.is_identical(expected.cast(3, 2).real)
        assert b.is_identical(expected.cast(3, 2).imag)
    with pytest.raises(ValueError, match="cfixed"):
        kernel.evaluate(x=x.real, x_re=r, flag=True)


def test_arrays_and_reductions():
    def run(x, y):
        with APyFixedAccumulatorContext(5, 2, QuantizationMode.TIES_EVEN):
            dot = x @ y
        return -x, x.conj().imag, x.sum(), dot, x.convolve(y), x * y[1]

    x = APyCFixedArray.from_complex([-2 - 2j, 0.5j, 1 - 0.25j], 2, 2)
    y = APyCFixedArray.from_float([0.25j, -1, 0.5 - 1j], 3, 3)
    kernel = hls.compile(run, inputs={"x": x, "y": y})
    mlir = kernel.export_mlir()
    assert "!apy.array<3, !apy.cfixed<2, 2>>" in mlir
    assert '"apy.conj"' in mlir and '"apy.imag"' in mlir
    expected = run(x, y)
    for result in (kernel.evaluate(x=x, y=y), interpret(parse_module(mlir), x, y)):
        assert all(r.is_identical(e) for r, e in zip(result, expected, strict=True))
    split = kernel.lower_complex()
    actual = split.evaluate(x_re=x.real, x_im=x.imag, y_re=y.real, y_im=y.imag)
    for value, reference in zip(actual, expected, strict=True):
        if isinstance(value, tuple):
            assert value[0].is_identical(reference.real)
            assert value[1].is_identical(reference.imag)
        else:
            assert value.is_identical(reference)
    for target in ("vitis", "catapult", "bambu", "dynamatic"):
        assert kernel.export_cpp(target)
    assert "dynamic_bit_slice" in kernel.export_xls()


def test_hermitian_product():
    def gram(x):
        return x.H @ x, x.T, x.hermitian_transpose()

    x = APyCFixedArray.from_float([[1, 2j, -1.5 + 0.5j], [-1j, 1, -2]], 3, 3)
    kernel = hls.compile(gram, inputs={"x": x})
    expected = gram(x)
    for result in (
        kernel.evaluate(x=x),
        interpret(parse_module(kernel.export_mlir()), x),
    ):
        assert all(r.is_identical(e) for r, e in zip(result, expected, strict=True))
    split = kernel.lower_complex(multiplication="3m")
    (a, b), *_ = split.evaluate(x_re=x.real, x_im=x.imag)
    assert a.is_identical(expected[0].real) and b.is_identical(expected[0].imag)


def test_complex_memories():
    @hls.partition("x", kind="cyclic", factor=2)
    def run(x):
        coeff = APyCFixedArray.from_float([1 + 1j, 0.5j], 2, 2)
        x[::-1] = (x * coeff).cast(3, 2)
        return x @ coeff

    x = APyCFixedArray.from_float([[1, 2j], [-3j, 1 - 1j]], 3, 2)
    kernel = hls.compile(run, inputs={"x": hls.ArrayFormat(C(3, 2), (2, 2))})
    updated = x.copy()
    expected = run(updated)
    arg = x.copy()
    assert kernel.evaluate(x=arg).is_identical(expected) and arg.is_identical(updated)
    arg = x.copy()
    (result,) = interpret(parse_module(kernel.export_mlir()), arg)
    assert result.is_identical(expected) and arg.is_identical(updated)
    re, im = x.real, x.imag
    a, b = kernel.lower_complex().evaluate(x_re=re, x_im=im)
    assert re.is_identical(updated.real) and im.is_identical(updated.imag)
    assert a.is_identical(expected.real) and b.is_identical(expected.imag)
    cpp = kernel.export_cpp("vitis", complex_layout="split")
    assert "variable=x_re" in cpp and "variable=x_im" in cpp
    assert "std::complex" not in cpp
    assert "std::complex<ap_fixed<5, 3>> x[2][2]" in kernel.export_cpp("vitis")


def test_backends():
    kernel = hls.compile(multiply, inputs={"x": C(3, 5), "y": C(2, 4)})
    ac = kernel.export_cpp("catapult")
    assert "ac_complex<ac_fixed<15, 6, true>>" in ac and " = x * y;" in ac
    assert "ac_complex" not in kernel.export_cpp(complex_layout="split")
    ap = kernel.export_cpp("vitis")
    assert "std::complex<ap_fixed<15, 6>>" in ap and ap.count(" * ") == 4
    assert "ac_fixed<8, 3, true> x_im" in kernel.export_project("bambu")["multiply.cpp"]
    assert "uint32_t x_re" in kernel.export_c("bambu")
    assert "unsigned _BitInt(8) x_im" in kernel.export_c("dynamatic")
    xls = kernel.export_xls()
    assert "x: bits[16], y: bits[12]) -> bits[30]" in xls
    assert "bit_slice(x, start=8, width=8)" in xls and xls.count("smul(") == 4
    with pytest.raises(ValueError, match="complex_layout"):
        kernel.export_cpp(complex_layout="unknown")
    with pytest.raises(ValueError, match="native"):
        kernel.export_cpp("dynamatic", complex_layout="native")


@pytest.mark.parametrize("mode, products", [("4m", 6), ("3m", 5)])
def test_division(mode, products):
    a, b = C(2, 1), C(1, 1)
    kernel = hls.compile(divide, inputs={"x": a, "y": b})
    assert kernel.output.format == C(4, 2)
    split = kernel.lower_complex(multiplication=mode)
    assert split.operation_counts()["mul"] == products
    divisions = [op for op in split.scalar_operations() if op.opcode == "div"]
    assert len(divisions) == 2
    assert divisions[0].operands[1] == divisions[1].operands[1]
    assert divisions[0].immediate == b.component.bits
    module = parse_module(split.export_mlir())
    for i, j in product(range(64), range(1, 16)):
        x, y = a.from_bits(i), b.from_bits(j)
        expected = x / y
        re, im = split.evaluate(x_re=x.real, x_im=x.imag, y_re=y.real, y_im=y.imag)
        assert re.is_identical(expected.real) and im.is_identical(expected.imag)
    x, y = a.from_bits(36), b.from_bits(11)
    re, im = interpret(module, x.real, x.imag, y.real, y.imag)
    assert re.is_identical((x / y).real) and im.is_identical((x / y).imag)
    with pytest.raises(ZeroDivisionError):
        split.evaluate(
            x_re=x.real, x_im=x.imag, y_re=b.from_bits(0).real, y_im=b.from_bits(0).imag
        )


def test_division_widths_and_negation():
    def run(x, y):
        return -x / y, x / -y

    a, b = C(-1, 4), C(5, -2)
    split = hls.compile(run, inputs={"x": a, "y": b}).lower_complex()
    for i, j in product((4, 32, 36, 7), (1, 4, 9, 36)):
        x, y = a.from_bits(i), b.from_bits(j)
        results = split.evaluate(x_re=x.real, x_im=x.imag, y_re=y.real, y_im=y.imag)
        for (re, im), z in zip(results, run(x, y), strict=True):
            assert re.is_identical(z.real) and im.is_identical(z.imag)

    kernel = hls.compile(divide, inputs={"x": C(4, 12), "y": C(4, 12)})
    assert kernel.export_xls().count("sdiv(") == 2
    for target in ("vitis", "catapult", "bambu", "dynamatic"):
        assert kernel.export_cpp(target).count(" / ") == 2
    assert "uint64_t" in kernel.export_c("bambu")


def test_division_array():
    x = APyCFixedArray.from_complex([1 + 1j, -1.5j, -4 - 4j], 3, 3)
    y = APyCFixedArray.from_complex([1 + 1j, -1j, -2 - 2j], 2, 2)
    k = hls.compile(divide, inputs={"x": x, "y": y})
    expected = x / y
    assert interpret(parse_module(k.export_mlir()), x, y)[0].is_identical(expected)
    re, im = k.lower_complex().evaluate(
        x_re=x.real, x_im=x.imag, y_re=y.real, y_im=y.imag
    )
    assert re.is_identical(expected.real) and im.is_identical(expected.imag)


def test_division_real_promotion():
    def ratios(x, y):
        return x / y, y / x

    x = APyCFixed.from_complex(-2 + 0.75j, 3, 5)
    y = APyFixed.from_float(-1.5, 2, 2)
    kernel = hls.compile(ratios, inputs={"x": x, "y": y})
    split = kernel.lower_complex(multiplication="3m")
    actual = split.evaluate(x_re=x.real, x_im=x.imag, y=y)
    for (re, im), z in zip(actual, ratios(x, y), strict=True):
        assert re.is_identical(z.real) and im.is_identical(z.imag)
    assert split.export_xls().count("sdiv(") == 4


def test_unsupported():
    def order(x):
        return x > 0

    x = C(2, 3).from_float(1 + 1j)
    with pytest.raises(hls.CompileError, match="not ordered"):
        hls.compile(order, inputs={"x": x})


@pytest.mark.parametrize("target", ["catapult", "vitis", "bambu", "dynamatic"])
def test_complex_simulation(tmp_path, target):
    def dot(v):
        return (v @ v.conj()).cast(2, 2)

    fmt = C(2, 1)
    kernel = hls.compile(datapath, inputs={"x": fmt, "y": fmt})
    quotient = hls.compile(divide, inputs={"x": fmt, "y": fmt})
    cpp = target in ("catapult", "vitis")
    if cpp:
        ac = target == "catapult"
        include = os.getenv("AC_FIXED_INCLUDE" if ac else "AP_FIXED_INCLUDE")
        if not include:
            pytest.skip("set AC_FIXED_INCLUDE or AP_FIXED_INCLUDE for C++ simulation")
        command = [os.getenv("CXX", "g++"), "-std=c++14", "-I", include]
        vector = hls.compile(dot, inputs={"v": hls.ArrayFormat(fmt, 2)})
        source = kernel.export_cpp(target) + vector.export_cpp(target)
        source += quotient.export_cpp(target)
        word = "ac_fixed<3, 2>" if ac else "ap_fixed<3, 2>"
        pair = "ac_complex" if ac else "std::complex"
        init = "v.set_slc(0, ac_int<3, false>(n))" if ac else "v.range() = n"
        call = f"""
            {pair}<{word}> x(raw(i), raw(i >> 3)), y(raw(j), raw(j >> 3));
            auto z = datapath(x, y);
            auto q = divide(x, y);
            {pair}<{word}> v[2] = {{x, y}};
            auto d = dot(v);
        """
        source += f"\n{word} raw(int n) {{ {word} v; {init}; return v; }}\n"
        if ac:
            call += "unsigned re = z.r().slc<4>(0).to_uint(), im = z.i().slc<4>(0).to_uint();"
            call += "unsigned mag = d.r().slc<4>(0).to_uint();"
            call += "unsigned qr = q.r().slc<7>(0).to_uint(), qi = q.i().slc<7>(0).to_uint();"
        else:
            call += "unsigned re = z.real().range().to_uint(), im = z.imag().range().to_uint();"
            call += "unsigned mag = d.real().range().to_uint();"
            call += "unsigned qr = q.real().range().to_uint(), qi = q.imag().range().to_uint();"
        call += 'printf("%u ", mag & 15);'
    else:
        compiler = shutil.which("clang" if target == "dynamatic" else "gcc")
        if not compiler:
            pytest.skip("C compiler not installed")
        command = [compiler, "-std=c2x" if target == "dynamatic" else "-std=c99"]
        source = kernel.export_c(target) + quotient.export_c(target)
        word = "uint32_t" if target == "bambu" else "unsigned _BitInt(4)"
        call = f"{word} re, im; datapath(i & 7, i >> 3, j & 7, j >> 3, &re, &im);"
        word = "uint32_t" if target == "bambu" else "unsigned _BitInt(7)"
        call += f"{word} qr, qi; divide(i & 7, i >> 3, j & 7, j >> 3, &qr, &qi);"
    source += (
        """
        #include <stdio.h>
        int main(void) {
            for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) {
    """
        + call
        + """
                printf("%u %u ", (unsigned)re & 15, (unsigned)im & 15);
                printf("%u %u ", (unsigned)qr & 127, (unsigned)qi & 127);
            }
            return 0;
        }
    """
    )
    path = tmp_path / ("host.cpp" if cpp else "host.c")
    exe = tmp_path / "host.exe"
    path.write_text(source)
    subprocess.run([*command, path, "-o", exe], check=True)
    actual = subprocess.check_output([exe], text=True)
    expected = []
    for i, j in product(range(64), repeat=2):
        x, y = fmt.from_bits(i), fmt.from_bits(j)
        if cpp:
            expected.append(
                dot(APyCFixedArray([x.to_bits(), y.to_bits()], 2, 1)).real.to_bits()
            )
        expected.extend(datapath(x, y).to_bits())
        expected.extend((x / y).to_bits() if j else (0, 0))
    assert list(map(int, actual.split())) == expected
