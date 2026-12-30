"""Backend checks, including optional C simulation with real ap_fixed headers."""

import os
import subprocess
from pathlib import Path

import pytest
from apytypes import APyFixedCastContext, OverflowMode, QuantizationMode

import apytypes_hls as hls


def datapath(x, y):
    p = (x << 1) * (y >> 1)
    return (0.25 - p + (-x)).cast(2, 1)


def test_expression_types_and_wiring():
    kernel = hls.compile(
        datapath, inputs={"x": hls.FixedFormat(2, 2), "y": hls.FixedFormat(2, 1)}
    )
    cpp = kernel.export_cpp(target="vitis")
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
        kernel.export_cpp()
    assert exc.value.location == kernel.operations[0].location


def test_temporary_names_do_not_shadow_inputs():
    def double_it(v0):
        return v0 + v0

    cpp = hls.compile(double_it, inputs={"v0": hls.FixedFormat(1, 1)}).export_cpp()
    assert "vv0 = v0 + v0" in cpp


@pytest.mark.skipif(
    not os.getenv("AP_FIXED_INCLUDE"), reason="set AP_FIXED_INCLUDE to run C simulation"
)
def test_c_simulation(tmp_path):
    """Exhaust mixed 4- and 3-bit inputs for every supported rounding rule."""
    source = ["#include <iostream>"]
    calls = []
    expected = []
    x_fmt, y_fmt = hls.FixedFormat(2, 2), hls.FixedFormat(2, 1)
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
            source.append(kernel.export_cpp().replace("datapath(", f"{name}("))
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
