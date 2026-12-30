"""Check Algorithmic C source, dispatch and optional real-header simulation."""

import os
import subprocess
from dataclasses import replace
from itertools import product

import pytest
from apytypes import APyFixed, APyFixedCastContext, OverflowMode, QuantizationMode

import apytypes_hls as hls

F = hls.FixedFormat
Q = QuantizationMode


def datapath(v0, y):
    p = (v0 << 1) * (y >> 1)
    return (0.25 - p + (-v0)).cast(2, 1)


def wide(x):
    offset = APyFixed(0x10000000080000001, int_bits=33, frac_bits=32)
    return (x * x + offset) >> 3


def test_default_and_target_selection():
    kernel = hls.compile(datapath, inputs={"v0": F(2, 2), "y": F(2, 1)})
    cpp = kernel.export_cpp()
    assert cpp == kernel.export_cpp("ac_fixed")
    assert "#include <ac_fixed.h>" in cpp
    assert "ac_fixed<3, 2, true> datapath(ac_fixed<4, 2, true> v0," in cpp
    assert "vv0.set_slc(0, v0.slc<4>(0));" in cpp
    assert "vv1.set_slc(0, y.slc<3>(0));" in cpp
    assert "ac_fixed<7, 4, true> vv2 = vv0 * vv1;" in cpp
    assert "ac_fixed<3, 2, true, AC_TRN, AC_WRAP>" in cpp
    assert "#pragma hls_design top" in kernel.export_cpp("catapult")
    files = kernel.export_project("bambu")
    assert files["datapath.cpp"] == kernel.export_cpp("bambu")
    assert 'extern "C"' in files["datapath.cpp"]
    assert "void datapath(" in files["datapath.cpp"]
    assert "ac_fixed<3, 2, true>& vvout)" in files["datapath.cpp"]
    assert "vvout = vv" in files["datapath.cpp"]
    assert "bambu datapath.cpp --top-fname=datapath --std=c++14" in files["run.sh"]
    assert "--generate-interface=INFER" in files["run.sh"]
    assert kernel.export_project("bambu", force_c99=True)[
        "datapath.c"
    ] == kernel.export_c("bambu")


def test_wide_product_and_constant():
    kernel = hls.compile(wide, inputs={"x": F(16, 24)})
    cpp = kernel.export_cpp("bambu")
    assert "ac_fixed<80, 32, true>" in cpp
    assert ".set_slc(0, ac_int<32, false>(0x80000001u));" in cpp
    assert ".set_slc(64, ac_int<1, false>(0x1u));" in cpp
    with pytest.raises(hls.CompileError, match="65 bits"):
        kernel.export_c("bambu")


@pytest.mark.parametrize("mode", [Q.TO_POS, Q.TRN_AWAY])
def test_directed_rounding_falls_back_only_for_bambu(mode):
    kernel = hls.compile(
        datapath, inputs={"v0": F(2, 2), "y": F(2, 1)}, quantization=mode
    )
    assert kernel.export_project("bambu")["datapath.c"] == kernel.export_c("bambu")
    assert kernel.export_cpp("bambu") == kernel.export_c("bambu")
    with pytest.raises(hls.CompileError, match=mode.name) as exc:
        kernel.export_cpp("catapult")
    assert exc.value.location == kernel.operations[-1].location


def test_rejections():
    def identity(ac_int):
        return ac_int

    def square(x):
        return x * x

    with pytest.raises(hls.CompileError, match="identifier"):
        hls.compile(identity, inputs={"ac_int": F(2, 2)}).export_cpp()
    with pytest.raises(hls.CompileError, match="floating-point"):
        hls.compile(square, inputs={"x": hls.FloatFormat(5, 10)}).export_cpp("ac_fixed")
    kernel = hls.compile(
        datapath, inputs={"v0": F(2, 2), "y": F(2, 1)}, quantization=Q.JAM
    )
    with pytest.raises(hls.CompileError, match="JAM"):
        kernel.export_project("bambu")


def test_saturation_after_scaling():
    def narrow(x):
        return x.cast(1, 3, overflow=OverflowMode.SAT)

    fmt = F(64, 0)
    kernel = hls.compile(narrow, inputs={"x": fmt})
    if narrow(fmt.from_bits(1 << 63)).to_bits() != 8:
        with pytest.raises(hls.CompileError, match="before saturation"):
            kernel.export_cpp()
    else:
        assert "AC_SAT" in kernel.export_cpp()


@pytest.mark.skipif(
    not os.getenv("AC_FIXED_INCLUDE"), reason="set AC_FIXED_INCLUDE for HLSLibs headers"
)
def test_c_simulation(tmp_path):
    def paired_result(x, y):
        return x, (y, x < y)

    def bounded(x, n):
        for i in hls.range(n, max_tripcount=6, unroll=2):
            if x > i:
                return i - 2
            x = (x + 1).cast(2, 2)
        return -n

    def feedback(x, y):
        for i in hls.range(5, unroll=2):
            if x == y:
                return x.cast(2, 1)
            if x == i:
                continue
            if x > 1:
                break
            if x < y or x < i - 2:
                x = (x + y + i).cast(2, 2)
            else:
                x = (x - y).cast(2, 2)
        return x.cast(2, 1)

    def magnitude(x):
        return -x if x < 0 else x

    def enabled(x, y, flag):
        return (flag and -1 <= x < y) or (not flag and x == y)

    modes = [
        Q.TRN,
        Q.TRN_ZERO,
        Q.RND,
        Q.RND_ZERO,
        Q.RND_INF,
        Q.RND_MIN_INF,
        Q.RND_CONV,
        Q.TIES_ODD,
    ]
    source = [
        "#include <iostream>",
        hls.compile(wide, inputs={"x": F(16, 24)}).export_cpp(),
    ]
    calls = []
    expected = []
    x, y = F(2, 2), F(2, 1)
    source.append(hls.compile(paired_result, inputs={"x": x, "y": y}).export_cpp())
    calls.append(
        "ac_fixed<4, 2> first; ac_fixed<3, 2> second; bool less;"
        "paired_result(x, y, first, second, less);"
        "std::cout << first.slc<4>(0).to_uint() % 16 << ' '"
        " << second.slc<3>(0).to_uint() % 8 << ' ' << less << ' ';"
    )
    source.append(
        hls.compile(bounded, inputs={"x": x, "n": hls.IndexFormat(-3, 4)}).export_cpp()
    )
    calls.append("std::cout << bounded(x, j - 3) << ' ';")
    source.append(hls.compile(feedback, inputs={"x": x, "y": y}).export_cpp())
    calls.append("std::cout << feedback(x, y).slc<3>(0).to_uint() % 8 << ' ';")
    source.append(hls.compile(magnitude, inputs={"x": x}).export_cpp())
    calls.append("std::cout << magnitude(x).slc<5>(0).to_uint() << ' ';")
    source.append(
        hls.compile(enabled, inputs={"x": x, "y": y, "flag": True}).export_cpp()
    )
    calls.append("std::cout << enabled(x, y, i % 2) << ' ';")
    for q, o in product(modes, (OverflowMode.WRAP, OverflowMode.SAT)):
        kernel = hls.compile(
            datapath, inputs={"v0": x, "y": y}, quantization=q, overflow=o
        )
        name = f"test_{q.name}_{o.name}"
        source.append(replace(kernel, name=name).export_cpp("bambu"))
        calls.append(f"{name}(x, y, out);")
        calls.append("std::cout << out.slc<3>(0).to_uint() % 8 << ' ';")
    source.append("""
        int main() {
            auto w = wide(0);
            std::cout << w.slc<32>(16).to_uint() << ' ' << w[80] << ' ';
            for (int i = 0; i < 16; ++i) {
                for (int j = 0; j < 8; ++j) {
                    ac_fixed<4, 2> x;
                    ac_fixed<3, 2> y;
                    ac_fixed<3, 2> out;
                    x.set_slc(0, ac_int<4, false>(i));
                    y.set_slc(0, ac_int<3, false>(j));
    """)
    source.extend(calls)
    source.append("} } }")
    raw = wide(F(16, 24).from_bits(0)).to_bits()
    expected.extend([(raw >> 16) & 0xFFFFFFFF, (raw >> 80) & 1])
    for i, j in product(range(16), range(8)):
        args = x.from_bits(i), y.from_bits(j)
        expected.extend([i, j, int(args[0] < args[1])])
        expected.append(bounded(args[0], j - 3))
        expected.append(feedback(*args).to_bits())
        expected.append(magnitude(args[0]).cast(3, 2).to_bits())
        expected.append(int(enabled(*args, bool(i % 2))))
        for q, o in product(modes, (OverflowMode.WRAP, OverflowMode.SAT)):
            with APyFixedCastContext(q, o):
                expected.append(datapath(*args).to_bits())
    cpp, exe = tmp_path / "test.cpp", tmp_path / "test.exe"
    cpp.write_text("\n".join(source), encoding="utf-8")
    subprocess.run(
        [
            os.getenv("CXX", "g++"),
            "-std=c++14",
            "-I",
            os.environ["AC_FIXED_INCLUDE"],
            cpp,
            "-o",
            exe,
        ],
        check=True,
    )
    assert list(map(int, subprocess.check_output([exe], text=True).split())) == expected
