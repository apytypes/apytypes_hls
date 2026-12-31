"""Array specialization, memory effects and generated memory ports."""

import os
import shutil
import subprocess
from array import array

import apytypes as ap
import numpy as np
import pytest
from apytypes import (
    APyFixed,
    APyFixedAccumulatorContext,
    APyFixedArray,
    APyFloatAccumulatorContext,
    APyFloatArray,
    OverflowMode,
    QuantizationMode,
)

import apytypes_hls as hls


def fixed(data):
    return APyFixedArray.from_float(data, 4, 4)


def floating(data):
    return APyFloatArray.from_float(data, 5, 10)


def fir(x, h):
    acc = APyFixed(0, 8, 8)
    for i in hls.range(len(x), unroll=2):
        acc = (acc + x[i] * h[i]).cast(8, 8)
    return acc


def test_fir():
    x = fixed([-1, 2, 0.25, 1, -3])
    h = fixed([2, -1.5, 1, 0, 0.25])
    fmt = hls.ArrayFormat(hls.FixedFormat(4, 4), 5)
    assert hls.ArrayFormat.of(x) == fmt
    k = hls.compile(fir, inputs={"x": fmt, "h": h})
    assert k == hls.compile(fir, inputs={"x": h, "h": x})
    assert k.evaluate(x=x, h=h).is_identical(fir(x, h))
    assert k.operation_counts()["for"] == 1
    assert k.operation_counts()["load"] == 6
    assert "fixed<4,4>[5]" in str(k)
    assert "const ap_fixed<8, 4> x[5]" in k.export_cpp("vitis")
    assert "const ac_fixed<8, 4, true> h[5]" in k.export_cpp("catapult")
    assert "const unsigned _BitInt(8) h[5]" in k.export_c("dynamatic")
    for bad in [fixed([0]), floating([0] * 5), APyFixedArray.zeros(5, 5, 3)]:
        with pytest.raises(ValueError, match="must have format"):
            k.evaluate(x=bad, h=h)


def swap(x, i, enabled):
    alias = x
    old = x[i, 0]
    if enabled:
        alias[i, 0], x[i, -1] = x[i, -1], old
    return old, x[i, 0], alias


@pytest.mark.parametrize("array", [fixed, floating])
def test_mutation(array):
    m = array([[1, 2, 3], [-2, 0, 1]])
    k = hls.compile(swap, inputs={"x": m, "i": hls.IndexFormat(-2, 1), "enabled": bool})
    assert "store" in k.draw_graph() and "store" in str(k)
    for i in range(-2, 2):
        for flag in [True, False]:
            x = m.copy()
            actual = k.evaluate(x=x, i=i, enabled=flag)
            assert actual[-1] is x
            for v, ref in zip(actual, swap(m.copy(), i, flag)):
                assert v.is_identical(ref)
    assert " x[2][3]" in k.export_cpp("catapult")
    assert " vout2[2][3]" in k.export_cpp("vitis", allow_flush_to_zero=True)


def scale(x, y):
    for i, t in enumerate(x):
        y[i] = (t + t).cast(4, 4)


def strided(x, y):
    y[::-2] = (x[::2] + x[1:2]).cast(4, 4)
    y[1::2] = x[:1]
    y[::-1] = y


def test_output_buffer():
    x = fixed([1, -3, 5, -0.5])
    y = fixed([0] * 4)
    k = hls.compile(scale, inputs={"x": x, "y": y})
    assert k.evaluate(x=x, y=y) is None
    assert y.is_identical((x + x).cast(4, 4))
    with pytest.raises(ValueError, match="alias"):
        k.evaluate(x=x, y=x)
    assert "void scale(const uint32_t x[4], uint32_t y[4])" in k.export_c("bambu")
    assert "void scale(" in k.export_project("bambu")["scale.cpp"]


def test_local_memory():
    def delay(x):
        buf = APyFixedArray.zeros(x.shape, int_bits=x.int_bits, frac_bits=x.frac_bits)
        for i in range(1, len(x)):
            buf[i] = x[i - 1]
        return buf

    x = fixed([2, -1, 3])
    k = hls.compile(delay, inputs={"x": x})
    for i in (0, 1):
        x[i] = x[-1]
        assert k.evaluate(x=x).is_identical(delay(x))
    assert "void delay(" in k.export_cpp("vitis")


def test_array_factories_and_top_level_convolution():
    def run(x):
        y = ap.zeros_like(x)
        coeff = APyFixedArray.from_float([1, -1], 4, 4)
        for i in range(len(x)):
            y[i] = x[i]
        return ap.convolve(y, coeff, mode=ap.ConvolutionMode.SAME), ap.ones_like(y)

    x = fixed([2, -1, 3])
    k = hls.compile(run, inputs={"x": x})
    for v, ref in zip(k.evaluate(x=x), run(x)):
        assert v.is_identical(ref)
    assert "vout0[" in k.export_c("bambu")


@pytest.mark.parametrize(
    "cls", [APyFixedArray, APyFloatArray, ap.APyCFixedArray, ap.APyCFloatArray]
)
def test_from_array(cls):
    data = np.array([[1.03125, -2.25], [0.125, 0.0]])
    if cls in (ap.APyCFixedArray, ap.APyCFloatArray):
        data = data + 0.75j

    def run(x):
        table = cls.from_array(data, 4, 4)
        table[1, 1] = x
        return table

    x = cls.from_array(data, 4, 4)[0, 1]
    expected = run(x)
    k = hls.compile(run, inputs={"x": x})
    data.fill(0)
    assert k.evaluate(x=x).is_identical(expected)
    assert k.operation_counts()["array"] == 1


def test_from_array_keyword_and_static_arguments():
    coeff = array("d", [0.5, -1.25])

    def run():
        return ap.APyFixedArray.from_array(ndarray=coeff, bits=8, frac_bits=4)

    k = hls.compile(run, inputs={})
    assert k.evaluate().is_identical(run())
    assert "void run(" in k.export_cpp("vitis")

    def dynamic(x):
        return APyFixedArray.from_array(x, 4, 4)

    with pytest.raises(hls.CompileError, match="static arguments"):
        hls.compile(dynamic, inputs={"x": fixed([1, 2])})


def test_large_memory_is_not_scalarized():
    def walk(x, y):
        for i in range(len(x)):
            y[i] = x[i]

    fmt = hls.ArrayFormat(hls.FixedFormat(8, 8), 65536)
    k = hls.compile(walk, inputs={"x": fmt, "y": fmt})
    assert k.operation_counts()["load"] == k.operation_counts()["store"] == 1
    assert "const uint32_t x[65536]" in k.export_c("bambu")


def test_rom_and_helper():
    coeff = fixed([2, -1.5, 0.25])

    def apply(x):
        def update(y):
            for i in range(len(y)):
                y[i] = (y[i] * coeff[i]).cast(4, 4)

        result = x.copy()
        update(result)
        return result

    x = fixed([-1, 2, 0.5])
    k = hls.compile(apply, inputs={"x": x})
    expected = apply(x)
    coeff[0] = x[0]
    assert k.evaluate(x=x).is_identical(expected)
    assert k.operation_counts()["rom"] == 1
    assert "const ac_fixed<8, 4, true> v" in k.export_cpp()

    def mutate(x):
        coeff[0] = x[0]
        return coeff

    with pytest.raises(hls.CompileError, match="read-only"):
        hls.compile(mutate, inputs={"x": x})


def test_floating_memory():
    def transform(x):
        y = APyFloatArray.zeros(x.shape, x.exp_bits, x.man_bits, x.bias)
        for i in range(len(x)):
            y[i] = -x[i]
        return y

    x = APyFloatArray.from_float([-1, 0.0, -0.0, 2], 8, 23)
    k = hls.compile(transform, inputs={"x": x})
    assert k.evaluate(x=x).is_identical(transform(x))
    for target in ("bambu", "dynamatic"):
        assert "void transform(const float x[4], float vout[4])" in k.export_c(target)
    with pytest.raises(hls.CompileError, match="floating"):
        k.export_xls()
    with pytest.raises(hls.CompileError, match="allow_flush"):
        k.export_cpp("vitis")


@pytest.mark.parametrize(
    "target, variable",
    [("ac_fixed", "AC_FIXED_INCLUDE"), ("vitis", "AP_FIXED_INCLUDE")],
)
def test_cpp_memory(tmp_path, target, variable):
    include = os.getenv(variable)
    if not include:
        pytest.skip(f"set {variable} for simulation headers")
    a = fixed([-1, 2, 0.25, 1, -3])
    b = fixed([2, -1.5, 1, 0, 0.25])
    k = hls.compile(fir, inputs={"x": a, "h": b})
    code = k.export_cpp(target)
    code += hls.compile(scale, inputs={"x": a, "y": b}).export_cpp(target)
    code += hls.compile(strided, inputs={"x": a, "y": b}).export_cpp(target)
    expected = b.copy()
    strided(a, expected)
    code += f"""
int main() {{
    {"ac_fixed" if target == "ac_fixed" else "ap_fixed"}<8,4> a[5] = {{-1,2,0.25,1,-3}};
    {"ac_fixed" if target == "ac_fixed" else "ap_fixed"}<8,4> b[5] = {{2,-1.5,1,0,0.25}};
    if (fir(a,b).to_double() != {float(fir(a, b))}) return 1;
    scale(a,b);
    for (int i=0; i<5; ++i) if (b[i].to_double() != 2*a[i].to_double()) return 2;
    strided(a,b);
    double expected[5] = {{{", ".join(str(float(t)) for t in expected)}}};
    for (int i=0; i<5; ++i) if (b[i].to_double() != expected[i]) return 3;
    return 0;
}}
"""
    src = tmp_path / "memory.cpp"
    exe = tmp_path / "memory.exe"
    src.write_text(code)
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++14",
            "-I",
            include,
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("array", [fixed, floating])
def test_array_expressions(array):
    def run(x, y):
        a = x.copy()
        a[0, 1] = y[-1]
        return (a + x) * 2, a.sum(), x.sum(axis=0), a @ y, y @ y, a @ x, y @ a, x[0]

    x, y = array([[1.25, -1], [0.25, 3]]), array([-2, 1.5])
    k = hls.compile(run, inputs={"x": x, "y": y})
    for v, ref in zip(k.evaluate(x=x, y=y), run(x, y)):
        assert v.is_identical(ref)
    assert " vout0[2][2]" in k.export_cpp("catapult")


@pytest.mark.parametrize("array", [fixed, floating])
def test_slices(array):
    def select(x, i):
        reverse = slice(None, None, -1)
        return x[i, ::-2], x[..., -12:20:2], x[reverse, 1:2], x[:, i], x[...]

    x = array([[1, 2, 3, 4], [-1, -2, -3, -4]])
    k = hls.compile(select, inputs={"x": x, "i": hls.IndexFormat(-2, 1)})
    for i in range(-2, 2):
        for actual, expected in zip(k.evaluate(x=x, i=i), select(x, i)):
            assert actual.is_identical(expected)
            assert actual is not x


@pytest.mark.parametrize("array", [fixed, floating])
def test_broadcast(array):
    def outer(x, y):
        z = x.broadcast_to(shape=(2, 2, 3))
        columns = x.reshape((-1, 1)) + x
        return x + y, y - x, x * y, y / x, z, z + y, columns, z.reshape((3, -1))

    x = array([1, 2, 4])
    y = array([[3], [-2]])
    k = hls.compile(outer, inputs={"x": x, "y": y})
    for actual, expected in zip(k.evaluate(x=x, y=y), outer(x, y)):
        assert actual.is_identical(expected)


@pytest.mark.parametrize("array", [fixed, floating])
def test_slice_assignment(array):
    def update(x, y):
        original = x[:]
        x[:, 1:] = x[:, :-1]
        alias = x
        x[::-1] = alias
        x[0] = y
        x[1:, ::2] = y[:1]
        x[..., -1] = original[0, 0]
        return original, x

    x = array([[1, 2, 3, 4], [-1, -2, -3, -4], [0, 1, 2, 3]])
    y = array([0, -1, 1, 2])
    k = hls.compile(update, inputs={"x": x, "y": y})
    expected = update(x.copy(), y)
    original, updated = k.evaluate(x=x, y=y)
    assert original.is_identical(expected[0])
    assert updated is x and x.is_identical(expected[1])


def test_augmented_slice():
    def add(x, y):
        x[:, ::2] += y

    x, y = floating([[1, 2, 3], [4, 5, 6]]), floating([0.25, -0.5])
    k = hls.compile(add, inputs={"x": x, "y": y})
    expected = x.copy()
    add(expected, y)
    k.evaluate(x=x, y=y)
    assert x.is_identical(expected)


def test_sliding_window():
    def window(x, i):
        x[i : i + 3] = x[i : i + 3][::-1]
        return x[i + 1 : i + 4 : 2]

    x = fixed([-1, 0, 2, 3, 4, 5])
    k = hls.compile(window, inputs={"x": x, "i": hls.IndexFormat(0, 2)})
    for i in range(3):
        actual, expected = x.copy(), x.copy()
        assert k.evaluate(x=actual, i=i).is_identical(window(expected, i))
        assert actual.is_identical(expected)


def test_window_loop():
    def run(x, y):
        for i in hls.range(len(y), unroll=2):
            y[i] = x[i : i + 3].sum().cast(4, 4)

    x, y = fixed([1, 2, -3, 4, -5, 6]), fixed([0] * 4)
    k = hls.compile(run, inputs={"x": x, "y": y})
    expected = y.copy()
    run(x, expected)
    k.evaluate(x=x, y=y)
    assert y.is_identical(expected)


def test_broadcast_is_not_unrolled():
    def expand(x, y):
        return x + y

    word = hls.FixedFormat(4, 4)
    x, y = hls.ArrayFormat(word, (256, 1)), hls.ArrayFormat(word, 512)
    k = hls.compile(expand, inputs={"x": x, "y": y})
    assert k.outputs[0].format.shape == (256, 512)
    counts = k.operation_counts()
    assert counts["load"] == counts["for"] == 2
    assert counts["store"] == counts["alloc"] == 1


def test_slice_errors():
    def bad_step(x, i):
        return x[::0]

    def variable(x, i):
        return x[:i]

    def clipped(x, i):
        return x[i : i + 3]

    def empty(x, i):
        return x[1:1]

    def incompatible(x, i):
        return x + x[:2]

    def bad_target(x, i):
        x[::2] = x

    def shrink(x, i):
        return x.broadcast_to((1,))

    for fn, message in [
        (bad_step, "step"),
        (variable, "static"),
        (clipped, "static"),
        (empty, "empty"),
        (incompatible, "broadcast"),
        (bad_target, "broadcast"),
        (shrink, "broadcast"),
    ]:
        with pytest.raises(hls.CompileError, match=message) as exc:
            hls.compile(fn, inputs={"x": fixed([1, 2, 3]), "i": hls.IndexFormat(0, 2)})
        assert exc.value.location


def test_accumulators():
    def run(x, h):
        with APyFloatAccumulatorContext(exp_bits=8, man_bits=23):
            wide = x @ h
        return wide, x @ h

    x = floating([1 + 2**-6, -1])
    h = floating([1 - 2**-6, 1])
    k = hls.compile(run, inputs={"x": x, "h": h})
    wide, narrow = k.evaluate(x=x, h=h)
    assert wide.is_identical(run(x, h)[0]) and float(wide) == -(2**-12)
    assert narrow.is_identical(run(x, h)[1]) and float(narrow) == 0

    def saturated(a):
        with APyFixedAccumulatorContext(
            2, 2, QuantizationMode.TIES_EVEN, OverflowMode.SAT
        ):
            return a @ a

    a = fixed([3, -2, 1.25])
    k = hls.compile(saturated, inputs={"a": a})
    # APyTypes 0.5.1 can retain high limb bits outside the declared width.
    # Check the hardware bit pattern even when the running sum overflows.
    assert k.evaluate(a=a).to_bits() == saturated(a).to_bits() == 4
    a = fixed([3, 0, 0])
    assert k.evaluate(a=a).is_identical(saturated(a))


def test_xls_packed_memory():
    m = fixed([[1, 2, 3], [-1, -2, -3]])
    k = hls.compile(swap, inputs={"x": m, "i": hls.IndexFormat(0, 1), "enabled": bool})
    ir = k.export_xls()
    assert "x: bits[48]" in ir and "-> bits[64]" in ir
    assert "dynamic_bit_slice(" in ir and ir.count("bit_slice_update(") == 2
    assert "bits[48] = sel(enabled," in ir
    a = fixed([1, 2, 3])
    ir = hls.compile(scale, inputs={"x": a, "y": a}).export_xls()
    assert "y: bits[24]) -> bits[24]" in ir
    assert ir.count("bit_slice_update(") == 3


@pytest.mark.parametrize("array", [fixed, floating])
def test_convolve(array):
    def conv(x, h):
        return x.convolve(h), h.convolve(x, "same"), x.convolve(h, mode="valid")

    x, h = array([1, -3, 2, 1]), array([0.75, -1])
    k = hls.compile(conv, inputs={"x": x, "h": h})
    for v, ref in zip(k.evaluate(x=x, h=h), conv(x, h)):
        assert v.is_identical(ref)


def test_memory_directives():
    @hls.partition("x", kind="cyclic", factor=2, dim=2)
    @hls.interface("x", mode="bram", storage_type="rom_2p")
    def lookup(x):
        return x[0, 1]

    x = fixed([[1, 2], [3, 4]])
    k = hls.compile(lookup, inputs={"x": x})
    assert k.evaluate(x=x).is_identical(lookup(x))
    cpp = k.export_cpp("vitis")
    assert "#pragma HLS ARRAY_PARTITION variable=x type=cyclic factor=2 dim=2" in cpp
    assert "#pragma HLS INTERFACE mode=bram port=x storage_type=rom_2p" in cpp
    with pytest.raises(hls.CompileError, match="Vitis"):
        k.export_cpp("catapult")


def test_invalid_memory_directives():
    @hls.interface("x", storage_type="rom_1p")
    def write(x):
        x[0] = x[1]

    @hls.partition("x", kind="block", factor=4)
    def split(x):
        return x[0]

    @hls.partition("x")
    @hls.interface("x", mode="m_axi")
    def conflict(x):
        return x[0]

    for fn, message in [(write, "ROM"), (split, "shape"), (conflict, "m_axi")]:
        with pytest.raises(hls.CompileError, match=message):
            hls.compile(fn, inputs={"x": fixed([1, 2])})


def test_bounded_writes_and_early_exit():
    def run(x, n):
        for i in hls.range(n, unroll=2):
            if x[i] == 0:
                return
            x[i] = (x[i] + 1).cast(4, 4)

    x = fixed([-1, 2, 0, 3])
    k = hls.compile(run, inputs={"x": x, "n": hls.IndexFormat(0, 4)})
    for n in range(5):
        actual, expected = x.copy(), x.copy()
        run(expected, n)
        assert k.evaluate(x=actual, n=n) is None
        assert actual.is_identical(expected)


def test_conditional_return_keeps_memory_identity():
    def update(x, flag):
        if flag:
            x[0] = x[1]
            return x
        return x

    x = fixed([1, 2])
    k = hls.compile(update, inputs={"x": x, "flag": bool})
    assert k.evaluate(x=x, flag=False) is x and float(x[0]) == 1
    assert k.evaluate(x=x, flag=True) is x and float(x[0]) == 2


def test_errors():
    def read(x, i):
        return x[i]

    def store(x, i):
        x[i] = x[i] + x[i]
        return x

    for func, index, message in [
        (read, hls.IndexFormat(0, 3), "bounds"),
        (store, hls.IndexFormat(0, 2), "cast"),
    ]:
        with pytest.raises(hls.CompileError, match=message) as exc:
            hls.compile(func, inputs={"x": fixed([1, 2, 3]), "i": index})
        assert exc.value.location
    for shape in [(), (2, 0), -1, True]:
        with pytest.raises(ValueError):
            hls.ArrayFormat(hls.FloatFormat(5, 10), shape)


@pytest.mark.parametrize("target, cc", [("bambu", "gcc"), ("dynamatic", "clang")])
def test_c_memory(tmp_path, target, cc):
    if not shutil.which(cc):
        pytest.skip(f"requires {cc}")
    a = fixed([-1, 2, 0.25, 1, -3])
    b = fixed([2, -1.5, 1, 0, 0.25])
    k = hls.compile(fir, inputs={"x": a, "h": b})
    code = k.export_c(target)
    code += hls.compile(scale, inputs={"x": a, "y": b}).export_c(target)
    code += hls.compile(strided, inputs={"x": a, "y": b}).export_c(target)
    expected = b.copy()
    strided(a, expected)
    word = "uint32_t" if target == "bambu" else "unsigned _BitInt(8)"
    code += f"""
int main(void) {{
    {word} a[5] = {{{", ".join(map(str, a.to_bits()))}}};
    {word} b[5] = {{{", ".join(map(str, b.to_bits()))}}};
    if (fir(a,b) != {fir(a, b).to_bits()}) return 1;
    scale(a,b);
    uint32_t ref[5] = {{{", ".join(map(str, (a + a).cast(4, 4).to_bits()))}}};
    for (int i=0; i<5; ++i) if (b[i] != ref[i]) return 2;
    strided(a,b);
    uint32_t sliced[5] = {{{", ".join(map(str, expected.to_bits()))}}};
    for (int i=0; i<5; ++i) if (b[i] != sliced[i]) return 3;
    return 0;
}}
"""
    src = tmp_path / "memory.c"
    exe = tmp_path / "memory.exe"
    src.write_text(code)
    standard = "-std=c99" if target == "bambu" else "-std=c2x"
    subprocess.run([cc, standard, str(src), "-o", str(exe)], cwd=tmp_path, check=True)
    subprocess.run([str(exe)], check=True)
