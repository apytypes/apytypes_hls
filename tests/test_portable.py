"""Check portable C and Google XLS against common APyTypes reference vectors."""

import os
import shutil
import subprocess
from dataclasses import replace
from itertools import product

import pytest
from apytypes import (
    APyCFixedArray,
    APyFixed,
    APyFixedArray,
    APyFixedCastContext,
    OverflowMode,
    QuantizationMode,
)

import apytypes_hls as hls

F = hls.FixedFormat
Q = QuantizationMode
TARGETS = ("bambu", "dynamatic")


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


def filter_kernel():
    return hls.compile(filter_step, inputs={"x": F(3, 5), "a": F(2, 4), "b": F(3, 5)})


def test_dynamatic_bitint_selection():
    kernel = filter_kernel()
    source = kernel.export_project("dynamatic")["filter_step.c"]
    assert source == kernel.export_c("dynamatic") == kernel.export_cpp("dynamatic")
    assert (
        "unsigned _BitInt(8) filter_step(unsigned _BitInt(8) x, unsigned _BitInt(6) a"
        in source
    )
    assert "unsigned _BitInt(14) v0 =" in source
    assert "unsigned _BitInt(15) v1 =" in source

    def square(x):
        return (x * x).cast(2, 2)

    for bits in (16, 17):
        kernel = hls.compile(square, inputs={"x": F(bits, 0)})
        source = kernel.export_c("dynamatic")
        assert ("_BitInt(32)" in source) == (bits == 16)
        assert ("uint64_t" in source) == (bits == 17)


@pytest.mark.parametrize("target", TARGETS)
def test_project(target):
    kernel = filter_kernel()
    files = kernel.export_project(target, force_c99=True)
    source = files["filter_step.c"]
    assert source == kernel.export_c(target, force_c99=True)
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
        (divide, F(16, 16), "65 bits"),
        (square, F(20, 13), "66 bits"),
        (square, F(40, 25), "65 bits"),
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


def _division_vectors(*, include_zero_divisors=True):
    def divide(x, y):
        return x / y

    def narrowed(x, y):
        return (x / y).cast(2, 2, Q.RND_CONV, OverflowMode.SAT)

    for fn, a, b in [
        (divide, F(3, 5), F(3, 5)),
        (divide, F(-1, 5), F(5, -2)),
        (divide, F(1, 0), F(1, 0)),
        (divide, F(16, 16), F(15, 16)),
        (narrowed, F(2, 2), F(2, 1)),
    ]:
        kernel = hls.compile(fn, inputs={"x": a, "y": b})
        if a.bits <= 4:
            pairs = product(range(1 << a.bits), range(1 << b.bits))
        else:
            pairs = product((*_edges(a), 32, 224), (*_edges(b), 96, 160))
        cases = []
        for i, j in pairs:
            # Hardware returns zero for a zero divisor; Python raises instead.
            if not j and not include_zero_divisors:
                continue
            raw = fn(a.from_bits(i), b.from_bits(j)).to_bits() if j else 0
            cases.append(((i, j), raw))
        yield kernel, cases


@pytest.mark.parametrize("target", ["catapult", "vitis"])
def test_cpp_division(tmp_path, target):
    ac = target == "catapult"
    include = "AC_FIXED_INCLUDE" if ac else "AP_FIXED_INCLUDE"
    if not os.getenv(include):
        pytest.skip(f"set {include} to simulate division")
    source = ["#include <iostream>"]
    calls = ["int main() { unsigned long long i, j;"]
    vectors, expected = [], []
    for index, (kernel, cases) in enumerate(_division_vectors()):
        name = f"divide_{index}"
        source.append(replace(kernel, name=name).export_cpp(target))
        calls.append(f"for (int k = 0; k < {len(cases)}; ++k) {{ std::cin >> i >> j;")
        for v, raw in zip(kernel.inputs, ("i", "j")):
            w, integer = v.format.bits, v.format.int_bits
            if ac:
                calls.append(
                    f"ac_fixed<{w}, {integer}> {v.name}; "
                    f"{v.name}.set_slc(0, ac_int<{w}, false>({raw}));"
                )
            else:
                calls.append(
                    f"ap_fixed<{w}, {integer}> {v.name}; {v.name}.range() = {raw};"
                )
        width = kernel.output.format.bits
        bits = f"slc<{width}>(0)" if ac else "range()"
        calls.append(f"std::cout << {name}(x, y).{bits}.to_uint64() << ' '; }}")
        for (i, j), raw in cases:
            vectors.append(f"{i} {j}")
            expected.append((width, raw))
    path, exe = tmp_path / "host.cpp", tmp_path / "host.exe"
    path.write_text("\n".join([*source, *calls, "}"]), encoding="utf-8")
    subprocess.run(
        [
            os.getenv("CXX", "g++"),
            "-std=c++14",
            "-I",
            os.environ[include],
            path,
            "-o",
            exe,
        ],
        check=True,
    )
    actual = subprocess.check_output([exe], input="\n".join(vectors), text=True)
    for value, (width, raw) in zip(actual.split(), expected, strict=True):
        assert int(value) & ((1 << width) - 1) == raw


def _vectors(*, include_zero_divisors=True):
    yield from _division_vectors(include_zero_divisors=include_zero_divisors)

    def magnitude(x):
        return abs(x)

    for fmt in (F(1, 0), F(-1, 5), F(31, 0), F(32, 31)):
        yield (
            hls.compile(magnitude, inputs={"x": fmt}),
            [((i,), abs(fmt.from_bits(i)).to_bits()) for i in _edges(fmt)],
        )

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

    def tiny(x, y):
        return (x - (y >> 1)) * (-x)

    def controlled(x, y):
        acc = x
        for _ in hls.range(7, unroll=3):
            if acc < y:
                acc = (acc + x).cast(3, 2, overflow=OverflowMode.SAT)
            else:
                acc = (acc - y).cast(3, 2, overflow=OverflowMode.SAT)
        return acc

    def indexed(x, y):
        for i in hls.range(7, -9, -2, unroll=3):
            if y < i and i % 3 != 0:
                x = (x + (i // -3)).cast(3, 2)
            else:
                x = (x - (i % -4)).cast(3, 2)
        return x

    def exits(x, y):
        for i in hls.range(7, unroll=3):
            x = (x + y).cast(3, 1)
            if x == 0:
                return (x - i).cast(3, 1)
            if x > 2:
                break
            if x < y:
                continue
            x = (x - 1).cast(3, 1)
        else:
            return (x + 1).cast(3, 1)
        return (x + i).cast(3, 1)

    def bounded(x, n):
        for i in hls.range(n, max_tripcount=7, unroll=3):
            if x == i:
                break
            x = (x + 1).cast(3, 1)
        else:
            x = (x - 1).cast(3, 1)
        return x

    def count(x, n):
        steps = 0
        with hls.max_iterations(15):
            while steps < n:
                steps += 1
                if x < steps:
                    break
        return steps

    def accumulated(x, n):
        acc = x
        for i in hls.range(n, unroll=3):
            acc += x
        return acc.cast(3, 1)

    def inferred(x, n):
        while n > 0:
            x = accumulated(x, n % 6)
            n -= 3
        return x

    def paired(x, n):
        y = x
        for i, (a, b) in enumerate(
            zip(reversed(hls.range(n, 0, -2, max_tripcount=7, unroll=2)), range(5)), 1
        ):
            match i:
                case 1 | 3 if a > b:
                    x, y = y, (x + a).cast(3, 1)
                case 4:
                    break
                case _:
                    x = (x - b).cast(3, 1)
        return (x - y).cast(3, 1)

    fmt = F(3, 1)
    for fn in (bounded, count, paired, accumulated, inferred):
        kernel = hls.compile(fn, inputs={"x": fmt, "n": hls.IndexFormat(0, 15)})
        cases = []
        for x, n in product(range(16), repeat=2):
            answer = fn(fmt.from_bits(x), n)
            cases.append(((x, n), answer if type(answer) is int else answer.to_bits()))
        yield kernel, cases

    def swap(x, y):
        for _ in range(3):
            old = x
            x = y
            y = old
        return x - y

    def select(x, y):
        return x if x < y else y

    def sorted_pair(x, y):
        if x > y:
            return y, x, True
        return x, y, False

    def enabled(x, flag):
        return (flag and -1 <= x < 1) or (not flag and x != 0)

    fmt = F(2, 2)
    cases = []
    for i, j in product(range(16), repeat=2):
        a, b, swapped = sorted_pair(fmt.from_bits(i), fmt.from_bits(j))
        cases.append(((i, j), (a.to_bits() << 5) | (b.to_bits() << 1) | swapped))
    yield hls.compile(sorted_pair, inputs={"x": fmt, "y": fmt}), cases
    yield (
        hls.compile(enabled, inputs={"x": fmt, "flag": True}),
        [
            ((i, j), int(enabled(fmt.from_bits(i), bool(j))))
            for i, j in product(range(16), range(2))
        ],
    )

    a, b = F(4, 0), F(1, 3)
    yield (
        hls.compile(select, inputs={"x": a, "y": b}),
        [
            ((i, j), select(a.from_bits(i), b.from_bits(j)).cast(4, 3).to_bits())
            for i, j in product(range(16), repeat=2)
        ],
    )

    for fn, a, b in [
        (wide, F(16, 16), F(16, 16)),
        (signed_constant, F(22, 16), F(15, 20)),
        (repeated, F(3, 2), F(2, 3)),
        (tiny, F(1, 0), F(1, 0)),
        (controlled, F(3, 2), F(2, 3)),
        (indexed, F(3, 2), F(2, 3)),
        (exits, F(3, 1), F(3, 1)),
        (swap, F(2, 2), F(2, 2)),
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
    return 0, 1, sign - 1, sign, min(sign + 1, 2 * sign - 1), 2 * sign - 1


@pytest.mark.parametrize(
    "target, force_c99", [("bambu", True), ("dynamatic", True), ("dynamatic", False)]
)
def test_host_simulation(tmp_path, target, force_c99):
    cc = (
        (os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc"))
        if force_c99
        else shutil.which("clang")
    )
    if not cc:
        pytest.skip("install a C99 compiler for portable C or Clang for _BitInt")
    source = [
        "#include <inttypes.h>",
        "#include <stdio.h>",
        filter_kernel().export_c(target, force_c99=force_c99),
    ]
    calls, vectors, expected = [], [], []
    for index, (kernel, cases) in enumerate(_vectors()):
        name = f"kernel_{index}"
        source.append(replace(kernel, name=name).export_c(target, force_c99=force_c99))
        args = ", ".join(["x", "y"][: len(kernel.inputs)])
        if kernel.name == "sorted_pair":
            word = "uint32_t" if force_c99 else "unsigned _BitInt(4)"
            calls.append(
                f"case {index}: {{ {word} a, b; bool swapped; "
                f"{name}({args}, &a, &b, &swapped); "
                "result = ((unsigned)a << 5) | ((unsigned)b << 1) | swapped; break; }"
            )
        else:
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
        flags = ["-std=c99", "-pedantic-errors"] if force_c99 else ["-std=c2x"]
        command = [cc, *flags, "-O2", path, "-o", exe]
    subprocess.run(command, cwd=tmp_path, check=True)
    actual = subprocess.check_output([exe], input="\n".join(vectors), text=True)
    assert list(map(int, actual.split())) == expected


def _rtl_kernel(target, case):
    def filter_step_uniform(x, a, b):
        # APyFixed widens products. Narrow before adding so both binary
        # operations take two operands in the same 8-bit format.
        p = (x * a).cast(int_bits=3, frac_bits=5)
        return (p + b).cast(int_bits=3, frac_bits=5)

    def multiply_add(x, y, z):
        return x * y + z

    if case == "mixed":
        return filter_kernel()
    if case == "uniform":
        return hls.compile(
            filter_step_uniform, inputs=dict.fromkeys(("x", "a", "b"), F(3, 5))
        )
    fmt = hls.FloatFormat(6, 12, 10) if target == "bambu" else hls.FloatFormat(8, 23)
    return hls.compile(multiply_add, inputs={"x": fmt, "y": fmt, "z": fmt})


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", ["mixed", "uniform", "float"])
def test_rtl_generation(tmp_path, target, case):
    """Run the real tools if installed. Host simulation does not substitute for RTL."""
    if target == "bambu" and not shutil.which("bambu"):
        pytest.skip("bambu not installed")
    if target == "dynamatic" and not os.getenv("DYNAMATIC_DIR"):
        pytest.skip("set DYNAMATIC_DIR to run Dynamatic")

    kernel = _rtl_kernel(target, case)
    for filename, contents in kernel.export_project(target).items():
        (tmp_path / filename).write_text(contents, encoding="utf-8", newline="\n")
    subprocess.run(["sh", "run.sh"], cwd=tmp_path, check=True, timeout=300)
    # Library components alone do not prove that the top level was emitted.
    rtl = tmp_path / (
        f"{kernel.name}.v" if target == "bambu" else f"out/hdl/{kernel.name}.vhd"
    )
    assert rtl.is_file() and rtl.stat().st_size > 0, f"Missing or empty RTL: {rtl}"


def _xls_testbench(kernel, cases):
    """Drive exact-width raw inputs and fail on mismatches, including unknown bits."""
    width = sum(v.format.bits for v in kernel.outputs)
    lines = ["module tb;", f"wire [{width - 1}:0] result;"]
    for v in kernel.inputs:
        lines.append(f"reg [{v.format.bits - 1}:0] {v.name};")
    ports = ", ".join(v.name for v in kernel.inputs)
    lines.extend([f"{kernel.name} dut({ports}, result);", "initial begin"])
    for raw, expected in cases:
        for v, bits in zip(kernel.inputs, raw):
            lines.append(f"  {v.name} = {v.format.bits}'h{bits:x};")
        lines.append(
            f"  #1 if (result !== {width}'h{expected:x}) "
            f'$fatal(1, "{kernel.name}{raw}: expected {expected:x}, got %h", result);'
        )
    return "\n".join([*lines, "end", "endmodule", ""])


def _xls_vectors(*, include_zero_divisors=True):
    yield filter_kernel(), [((40, 8, 8), 28)]
    yield _xls_array_vectors()
    yield _xls_complex_vectors()
    yield _xls_complex_division(include_zero_divisors)
    yield from _vectors(include_zero_divisors=include_zero_divisors)

    def signed_count(n):
        with hls.max_iterations(8):
            while n < 0:
                n += 1
        return n - 3

    kernel = hls.compile(signed_count, inputs={"n": hls.IndexFormat(-8, 7)})
    mask = (1 << kernel.output.format.bits) - 1
    yield kernel, [((n & 15,), signed_count(n) & mask) for n in range(-8, 8)]

    def wide_product(x, y):
        return x * y

    fmt = F(22, 18)
    kernel = hls.compile(wide_product, inputs={"x": fmt, "y": fmt})
    yield (
        kernel,
        [
            ((x, y), (fmt.from_bits(x) * fmt.from_bits(y)).to_bits())
            for x, y in product(_edges(fmt), repeat=2)
        ],
    )


def _xls_complex_division(include_zero_divisors):
    def complex_divide(x, y):
        return x / y

    a, b = hls.ComplexFixedFormat(2, 1), hls.ComplexFixedFormat(1, 1)
    kernel = hls.compile(complex_divide, inputs={"x": a, "y": b})
    cases = []
    for i, j in product(range(64), range(0 if include_zero_divisors else 1, 16)):
        if j:
            z = a.from_bits(i) / b.from_bits(j)
            re, im = z.to_bits()
            raw = re | (im << z.bits)
        else:
            raw = 0
        cases.append(((i, j), raw))
    return kernel, cases


def _xls_complex_vectors():
    def correlate(x, y):
        x[0] = (x[0] + 0.5j).cast(2, 1)
        return x, (x @ y.conj()).cast(3, 2, Q.TIES_EVEN, OverflowMode.SAT)

    def pack(z):
        re, im = z.to_bits()
        return re | (im << z.bits)

    def memory(x):
        return sum(pack(z) << (6 * i) for i, z in enumerate(x))

    fmt = hls.ArrayFormat(hls.ComplexFixedFormat(2, 1), 3)
    kernel = hls.compile(correlate, inputs={"x": fmt, "y": fmt})
    cases = []
    for i in range(8):
        x = APyCFixedArray([(i, 3), (4, 7), (0, i)], 2, 1)
        y = APyCFixedArray([(7, i), (2, 1), (i, 4)], 2, 1)
        inputs = memory(x), memory(y)
        words, result = correlate(x, y)
        cases.append((inputs, (memory(words) << 10) | pack(result)))
    return kernel, cases


def _xls_array_vectors():
    def update_words(x, n):
        for i in range(len(x)):
            if i == n:
                break
            x[i] = (x[i] + x[-1]).cast(2, 2)
        x[::2] = (x[::2] + x[-1:]).cast(2, 2)
        x[::-1] = x
        return x, x.sum()

    def pack(x):
        return sum(word << (4 * i) for i, word in enumerate(x.to_bits()))

    fmt = hls.ArrayFormat(F(2, 2), 4)
    kernel = hls.compile(update_words, inputs={"x": fmt, "n": hls.IndexFormat(0, 4)})
    cases = []
    for n in range(5):
        x = APyFixedArray([15, 2, 8, 5], 2, 2)
        inputs = pack(x), n
        words, total = update_words(x, n)
        cases.append((inputs, (pack(words) << total.bits) | total.to_bits()))
    return kernel, cases


def test_rtl_generation_xls(tmp_path):
    for tool in ("opt_main", "codegen_main", "iverilog", "vvp"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} not installed")
    for kernel, cases in _xls_vectors():
        files = kernel.export_project("xls")
        files["tb.v"] = _xls_testbench(kernel, cases)
        for name, text in files.items():
            (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
        for command in (
            ["sh", "run.sh"],
            ["iverilog", "-g2012", "-o", "sim", f"{kernel.name}.v", "tb.v"],
            ["vvp", "sim"],
        ):
            subprocess.run(command, cwd=tmp_path, check=True, timeout=60)
