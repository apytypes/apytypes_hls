"""Check the C bit patterns independently of both optional HLS installations."""

import os
import shutil
import subprocess
from dataclasses import replace
from itertools import product

import pytest
from apytypes import APyFixed, APyFixedCastContext, OverflowMode, QuantizationMode

import apytypes_hls as hls

F = hls.FixedFormat
Q = QuantizationMode
TARGETS = ("bambu", "dynamatic")


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


def filter_kernel():
    return hls.compile(filter_step, inputs={"x": F(3, 5), "a": F(2, 4), "b": F(3, 5)})


@pytest.mark.parametrize("target", TARGETS)
def test_project(target):
    kernel = filter_kernel()
    files = kernel.export_project(target)
    source = files["filter_step.c"]
    assert source == kernel.export_c(target) == kernel.export_cpp(target)
    assert "uint32_t filter_step(uint32_t x, uint32_t a, uint32_t b)" in source
    assert "ap_fixed" not in source
    assert "fixed<5,9>" in source and "fixed<6,9>" in source
    script = files["run.sh"]
    if target == "bambu":
        assert "bambu filter_step.c --top-fname=filter_step" in script
    else:
        assert "set-src $project/filter_step.c\ncompile\nwrite-hdl" in script
        assert 'dynamatic --run "$project/run.dyn" --exit-on-failure' in script


@pytest.mark.parametrize("target", TARGETS)
def test_unsupported_kernel(target):
    def divide(x):
        return x / x

    def square(x):
        return x * x

    def jam(x):
        return x.cast(2, 1, Q.JAM)

    def saturate(x):
        return x.cast(1, 63, overflow=OverflowMode.SAT)

    for func, fmt, reason in [
        (divide, F(3, 2), "div"),
        (square, F(20, 13), "66 bits"),
        (square, F(40, 25), "65 bits"),
        (square, hls.FloatFormat(5, 10), "floating-point"),
        (jam, F(3, 2), "JAM"),
        (saturate, F(64, 0), "before saturation"),
    ]:
        kernel = hls.compile(func, inputs={"x": fmt})
        with pytest.raises(hls.CompileError, match=reason) as exc:
            kernel.export_c(target)
        if fmt == F(20, 13):
            assert exc.value.location == kernel.operations[0].location
    with pytest.raises(ValueError, match="target"):
        filter_kernel().export_project("unknown")


def _vectors():
    def datapath(v0, y):
        p = (v0 << 1) * (y >> 1)
        return (0.25 - p + (-v0)).cast(2, 1)

    modes = [
        Q.TRN,
        Q.TRN_ZERO,
        Q.TO_POS,
        Q.TO_AWAY,
        Q.RND,
        Q.RND_ZERO,
        Q.RND_INF,
        Q.RND_MIN_INF,
        Q.RND_CONV,
        Q.TIES_ODD,
    ]
    for q, o in product(modes, (OverflowMode.WRAP, OverflowMode.SAT)):
        fmt, other = F(2, 2), F(2, 1)
        kernel = hls.compile(
            datapath, inputs={"v0": fmt, "y": other}, quantization=q, overflow=o
        )
        with APyFixedCastContext(q, o):
            cases = [
                ((x, y), datapath(fmt.from_bits(x), other.from_bits(y)).to_bits())
                for x, y in product(range(16), range(8))
            ]
        yield kernel, cases

    def wide(x, y):
        return (x * y).cast(10, 24, Q.TIES_EVEN, OverflowMode.SAT)

    def signed_constant(x, y):
        return (x + APyFixed(15, 2, 2)) - y

    def repeated(x, y):
        t = (x + y).cast(1, 2, Q.TRN, OverflowMode.WRAP)
        return (t + t).cast(2, 4, Q.TRN_ZERO, OverflowMode.SAT)

    for fn, a, b in [
        (wide, F(16, 16), F(16, 16)),
        (signed_constant, F(22, 16), F(15, 20)),
        (repeated, F(3, 2), F(2, 3)),
    ]:
        kernel = hls.compile(fn, inputs={"x": a, "y": b})
        yield (
            kernel,
            [
                ((x, y), fn(a.from_bits(x), b.from_bits(y)).to_bits())
                for x, y in product(_edges(a), _edges(b))
            ],
        )

    for src, dst in [
        (F(32, 0), F(32, 32)),
        (F(32, 0), F(1, 31)),
        (F(0, 64), F(8, 0)),
        (F(-4, 36), F(3, 0)),
        (F(5, 0), F(-2, 6)),
        (F(2, 2), F(5, -2)),
    ]:
        i, f = dst.int_bits, dst.frac_bits

        def resize(x):
            return x.cast(i, f)

        for q, o in product(
            (Q.TRN, Q.RND_INF, Q.RND_CONV), (OverflowMode.WRAP, OverflowMode.SAT)
        ):
            kernel = hls.compile(resize, inputs={"x": src}, quantization=q, overflow=o)
            yield (
                kernel,
                [
                    ((x,), src.from_bits(x).cast(i, f, q, o).to_bits())
                    for x in _edges(src)
                ],
            )


def _edges(fmt):
    sign = 1 << (fmt.bits - 1)
    return 0, 1, sign - 1, sign, sign + 1, 2 * sign - 1


@pytest.mark.parametrize("target", TARGETS)
def test_host_simulation(tmp_path, target):
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        pytest.skip("install a C99 compiler or set CC to run host simulation")
    source = [
        "#include <inttypes.h>",
        "#include <stdio.h>",
        filter_kernel().export_c(target),
    ]
    calls, vectors, expected = [], [], []
    for index, (kernel, cases) in enumerate(_vectors()):
        name = f"kernel_{index}"
        source.append(replace(kernel, name=name).export_c(target))
        args = ", ".join(["x", "y"][: len(kernel.inputs)])
        calls.append(f"case {index}: result = {name}({args}); break;")
        for raw, bits in cases:
            vectors.append(f"{index} {raw[0]} {raw[1] if len(raw) > 1 else 0}")
            expected.append(bits)

    source.append(r"""
        int main(void) {
            if (filter_step(40, 8, 8) != 28) return 2;
            unsigned index;
            uint64_t x, y, result;
            while (scanf("%u %" SCNu64 " %" SCNu64, &index, &x, &y) == 3) {
                switch (index) {
    """)
    source.extend(calls)
    source.append(r"""
                    default: return 1;
                }
                printf("%" PRIu64 "\n", result);
            }
            return 0;
        }
    """)
    path = tmp_path / "host.c"
    path.write_text("\n".join(source), encoding="utf-8")
    exe = tmp_path / "host.exe"
    if os.path.basename(cc).lower().removesuffix(".exe") in ("cl", "clang-cl"):
        command = [cc, "/std:c11", "/O2", path, f"/Fe{exe}"]
    else:
        command = [cc, "-std=c99", "-pedantic-errors", "-O2", path, "-o", exe]
    subprocess.run(command, cwd=tmp_path, check=True)
    actual = subprocess.check_output([exe], input="\n".join(vectors), text=True)
    assert list(map(int, actual.split())) == expected


@pytest.mark.parametrize("target", TARGETS)
def test_rtl_generation(tmp_path, target):
    """Run the real tools if installed. Host simulation does not substitute for RTL."""
    if target == "bambu" and not shutil.which("bambu"):
        pytest.skip("bambu not installed")
    if target == "dynamatic" and not os.getenv("DYNAMATIC_DIR"):
        pytest.skip("set DYNAMATIC_DIR to run Dynamatic")
    for filename, contents in filter_kernel().export_project(target).items():
        (tmp_path / filename).write_text(contents, encoding="utf-8", newline="\n")
    subprocess.run(["sh", "run.sh"], cwd=tmp_path, check=True, timeout=300)
    # Library components alone do not prove that the top-level design was emitted.
    rtl = tmp_path / (
        "filter_step.v" if target == "bambu" else "out/hdl/filter_step.vhd"
    )
    assert rtl.is_file() and rtl.stat().st_size > 0, f"Missing or empty RTL: {rtl}"
