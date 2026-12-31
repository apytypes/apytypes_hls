"""Verify floating-point project options separately from host arithmetic."""

import shutil
import subprocess

import pytest
from apytypes import APyFloat, APyFloatQuantizationContext, QuantizationMode

import apytypes_hls as hls

F = hls.FloatFormat
Q = QuantizationMode


def multiply_add(x, y, z):
    return x * y + z


def kernel_for(fmt, mode=Q.TIES_EVEN):
    return hls.compile(
        multiply_add,
        inputs=dict.fromkeys(("x", "y", "z"), fmt),
        float_quantization=mode,
    )


@pytest.mark.parametrize(
    "fmt, mode, spec",
    [
        (F(5, 10), Q.TIES_EVEN, "e5m10b-15nihs"),
        (F(6, 12, 10), Q.TRN_ZERO, "e6m12b-10tihs"),
        (F(8, 7), Q.RND_CONV, "e8m7b-127nihs"),
        (F(8, 23), Q.TO_ZERO, "e8m23b-127tihs"),
    ],
)
def test_truefloat_project(fmt, mode, spec):
    kernel = kernel_for(fmt, mode)
    project = kernel.export_project("bambu")
    source = project["multiply_add.c"]
    assert source == kernel.export_c("bambu") == kernel.export_cpp("bambu")
    assert "v0 = x * y;" in source and "v1 = v0 + z;" in source
    flags = f"'--fp-format=@*{spec}' --fp-format-interface --fp-subnormal"
    assert flags in source and flags in project["run.sh"]
    assert "bambu multiply_add.c --top-fname=multiply_add" in project["run.sh"]


def test_incompatible_formats_and_modes():
    def mixed(x):
        y = x * x
        with APyFloatQuantizationContext(Q.TO_ZERO):
            return y + x

    def narrow(x):
        return x.cast_to_half()

    def constant(x):
        return x + APyFloat.nan(8, 23)

    for fn, target, reason in [
        (mixed, "bambu", "one rounding"),
        (mixed, "dynamatic", "TO_ZERO"),
        (narrow, "bambu", "one format"),
        (narrow, "dynamatic", "one format"),
        (constant, "bambu", "constant"),
    ]:
        kernel = hls.compile(fn, inputs={"x": F(8, 23)})
        with pytest.raises(hls.CompileError, match=reason) as exc:
            kernel.export_project(target)
        assert (
            exc.value.location
            == kernel.operations[0 if fn is constant else -1].location
        )
    for fmt in (F(5, 10), F(8, 23, 10)):
        with pytest.raises(hls.CompileError, match="binary32 or binary64"):
            kernel_for(fmt).export_c("dynamatic")
    with pytest.raises(hls.CompileError, match="TrueFloat widths"):
        kernel_for(F(12, 52)).export_project("bambu")
    with pytest.raises(hls.CompileError, match="TIES_AWAY"):
        kernel_for(F(5, 10), Q.TIES_AWAY).export_project("bambu")


@pytest.mark.parametrize("fmt, ctype", [(F(8, 23), "float"), (F(11, 52), "double")])
def test_native_float_simulation(tmp_path, fmt, ctype):
    def magnitude(x):
        return abs(x), x.is_zero

    def count(x, n):
        with hls.max_iterations(8):
            while x < n:
                n -= 1
        return n

    def datapath(x, y):
        return (-x - 0.125) / (+y)

    def feedback(x, y):
        for i in hls.range(5, unroll=2):
            if x < y:
                return -x
            if x == i:
                continue
            if x > 2:
                break
            x = x - y if x > i - 2 else x + i
        return x

    def enabled(x, flag):
        return not flag or -1 < x <= 1

    kernel = hls.compile(datapath, inputs={"x": fmt, "y": fmt})
    project = kernel.export_project("dynamatic")
    source = project["datapath.c"]
    assert f"{ctype} datapath({ctype} x, {ctype} y)" in source
    assert "0.125f" in source if ctype == "float" else "0.125;" in source
    assert "--fp-format" not in project["run.sh"]
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        pytest.skip("install Clang or GCC for C simulation")
    source += kernel_for(fmt).export_c("dynamatic")
    source += hls.compile(
        count, inputs={"x": fmt, "n": hls.IndexFormat(-4, 4)}
    ).export_c("dynamatic")
    source += hls.compile(feedback, inputs={"x": fmt, "y": fmt}).export_c("dynamatic")
    source += hls.compile(enabled, inputs={"x": fmt, "flag": True}).export_c(
        "dynamatic"
    )
    source += hls.compile(magnitude, inputs={"x": fmt}).export_c("dynamatic")
    source += f"""
int main(void) {{
    {ctype} value;
    bool zero;
    magnitude(-0.0, &value, &zero);
    if (!zero || signbit(value)) return 5;
    magnitude(-1.25, &value, &zero);
    if (zero || value != 1.25) return 6;
"""
    for x, y in [(1.0, 3.0), (-1.25, 0.75), (0.0, -0.5)]:
        expected = count(fmt.from_float(x), 4)
        source += f"    if (count({x}, 4) != {expected}) return 4;\n"
        expected = float(datapath(fmt.from_float(x), fmt.from_float(y)))
        source += f"    if (datapath({x}, {y}) != {expected!r}) return 1;\n"
        expected = float(feedback(fmt.from_float(x), fmt.from_float(y)))
        source += f"    if (feedback({x}, {y}) != {expected!r}) return 2;\n"
        for flag in (True, False):
            expected = int(enabled(fmt.from_float(x), flag))
            source += f"    if (enabled({x}, {int(flag)}) != {expected}) return 3;\n"
    # A fused multiply-add would instead return a nonzero result.
    d = 2 ** (-(fmt.man_bits // 2 + 2))
    source += f"    return multiply_add({1 + d}, {1 - d}, -1) != 0;\n}}\n"
    path, exe = tmp_path / "host.c", tmp_path / "host.exe"
    path.write_text(source, encoding="utf-8")
    subprocess.run(
        [cc, "-std=c99", "-ffp-contract=off", path, "-o", exe], cwd=tmp_path, check=True
    )
    subprocess.run([exe], check=True)
