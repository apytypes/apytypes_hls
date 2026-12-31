"""Google XLS IR generation does not require the external tools."""

from dataclasses import replace

import pytest
from apytypes import OverflowMode, QuantizationMode

import apytypes_hls as hls

F = hls.FixedFormat


def test_xls_project():
    def filter_step(x, a, b):
        return (x * a + b).cast(3, 5)

    kernel = hls.compile(filter_step, inputs={"x": F(3, 5), "a": F(2, 4), "b": F(3, 5)})
    project = kernel.export_project("xls")
    ir = kernel.export_xls()
    assert project["filter_step.ir"] == ir
    assert ir.startswith("package filter_step\n")
    assert "top fn filter_step(x: bits[8], a: bits[6], b: bits[8]) -> bits[8]" in ir
    assert "bits[14] = smul(x, a)" in ir
    assert "concat(b," in ir and "bits[15] = add(" in ir
    assert "shra(" in ir and "bits[8] = bit_slice(" in ir
    assert "opt_main filter_step.ir > filter_step.opt.ir" in project["run.sh"]
    assert "codegen_main --generator=combinational" in project["run.sh"]
    assert "filter_step.opt.ir > filter_step.v" in project["run.sh"]
    with pytest.raises(ValueError, match="force_c99"):
        kernel.export_project("xls", force_c99=True)
    with pytest.raises(hls.CompileError, match="identifier"):
        replace(kernel, name="bad;name").export_project("xls")


def test_exact_width_and_reinterpretation():
    def product(v0, y):
        return (v0 >> 2) * (y << 3)

    kernel = hls.compile(product, inputs={"v0": F(22, 18), "y": F(12, 28)})
    ir = kernel.export_xls()
    assert "bits[80] = smul(v0, y)" in ir
    assert "shra(" not in ir and "shll(" not in ir
    assert "  v0:" not in ir

    def passthrough(x):
        return x

    ir = hls.compile(passthrough, inputs={"x": bool}).export_xls()
    assert "ret vout: bits[1] = identity(x)" in ir


def test_reserved_names():
    def top(bits, out, out_, input):
        return (bits + out) - (out_ + input)

    kernel = hls.compile(
        top, inputs=dict.fromkeys(("bits", "out", "out_", "input"), F(2, 0))
    )
    ir = kernel.export_xls()
    assert (
        "top fn top_(bits_: bits[2], out_: bits[2], out__: bits[2], input_: bits[2])"
        in ir
    )


def test_control_flow_and_signedness():
    def feedback(x, y, a, b):
        for _ in range(3):
            if a < b and x < y:
                x = (x + y).cast(2, 2, QuantizationMode.RND_CONV, OverflowMode.SAT)
        return x

    kernel = hls.compile(
        feedback, inputs={"x": F(2, 2), "y": F(2, 3), "a": bool, "b": bool}
    )
    ir = kernel.export_xls()
    assert ir.count("ult(a, b)") == ir.count("slt(") == 3
    assert "sel(" in ir and "zero_ext(" in ir


def test_signed_division():
    def divide(x, y):
        return x / y

    kernel = hls.compile(divide, inputs={"x": F(22, 18), "y": F(12, 28)})
    assert kernel.output.format == F(51, 30)
    ir = kernel.export_xls()
    assert "bits[40] = literal(value=0x0)" in ir
    assert "bits[80] = concat(x," in ir
    assert "sign_ext(y, new_bit_count=81)" in ir
    assert "bits[81] = sdiv(" in ir
    assert "or_reduce(y)" in ir and "sel(" in ir


def test_unsupported_xls_operations():
    def jam(x):
        return x.cast(2, 1, QuantizationMode.JAM)

    def positive(x):
        return x > 0

    kernel = hls.compile(jam, inputs={"x": F(3, 2)})
    with pytest.raises(hls.CompileError, match="JAM") as exc:
        kernel.export_xls()
    assert exc.value.location is not None
    kernel = hls.compile(positive, inputs={"x": hls.FloatFormat(5, 10)})
    with pytest.raises(hls.CompileError, match="floating"):
        kernel.export_project("xls")
