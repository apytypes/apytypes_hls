# apytypes_hls

Compile [APyTypes](https://apytypes.org/) scalar and array functions
with branches and bounded loops into typed IR. Inspect and replay fixed-point
and floating-point kernels. Generate source for Bambu, Catapult, Dynamatic, Google XLS
or Vitis HLS, or export verified MLIR with the APy dialect. Compilation uses
the input **formats**, not the sample values, and does not run the original
function.

See the [user guide and Python API reference](https://apytypes.github.io/apytypes_hls/)
for worked examples, rounding rules and export limits.

## Quick start

With Python 3.11 or later, from the repository root:

```sh
python -m pip install -e .
python examples/filter_step.py
python examples/mixed_precision.py
```

Define the function in a Python file so the compiler can read its source:

```python
from apytypes import APyFixed
import apytypes_hls as hls


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


inputs = {
    "x": APyFixed.from_float(1.25, int_bits=3, frac_bits=5),
    "a": APyFixed.from_float(0.5, int_bits=2, frac_bits=4),
    "b": APyFixed.from_float(0.25, int_bits=3, frac_bits=5),
}
kernel = hls.compile(filter_step, inputs=inputs)
kernel.print_ir()
assert kernel.evaluate(**inputs).is_identical(filter_step(**inputs))
assert kernel.evaluate(**inputs).to_bits() == 0x1C
print(kernel.export_cpp())  # Algorithmic C: ac_fixed
```

The product needs 14 bits, the sum needs 15, and only the final cast narrows
the result to 8. In `fixed<I,F>`, the integer width includes the sign bit.

```text
func @filter_step(%x: fixed<3,5>, %a: fixed<2,4>, %b: fixed<3,5>) {
  %0 = mul %x, %a : fixed<5,9>
  %1 = add %0, %b : fixed<6,9>
  %2 = cast {quant=TRN, overflow=WRAP} %1 : fixed<3,5>
  return %2
}
```

- Pass `hls.FixedFormat(3, 5)` instead of a sample when only the format is known.
- Inspect `kernel.operations` at the top level or `kernel.walk()` for all
  instructions, including both branches and nested loop bodies.
  `kernel.operation_counts()` counts IR operations, not hardware resources.
- `kernel.draw_graph()` returns Graphviz DOT text. Neither Graphviz nor Vitis
  is needed to compile, inspect or replay a kernel.

## MLIR

The included [xDSL dialect](docs/mlir.rst) preserves APyTypes formats,
rounding and overflow. Inspect a verified module or serialize and replay it:

```python
from apytypes_hls.mlir import interpret, parse_module

module = kernel.to_mlir()
print(kernel.export_mlir())
parsed = parse_module(kernel.export_mlir())
result, = interpret(parsed, inputs["x"], inputs["a"], inputs["b"])
assert result.to_bits() == 0x1C
```

The exporter uses standard functions and structured loops with custom
`apy` operations. It does not yet lower those operations to hardware.

## Arrays and memory ports

Pass a real or complex APyTypes array sample, or specify the word
format and shape without allocating a sample:

```python
def dot(x, h):
    return x @ h


vector = hls.ArrayFormat(hls.FixedFormat(4, 12), 32)
kernel = hls.compile(dot, inputs={"x": vector, "h": vector})
print(kernel.export_cpp("vitis"))
```

The C and C++ exporters keep the two 32-word memories as array ports.
Use bounded indices such as `x[i, j]`, cast before storing into a narrower
word, and use `x.copy()` for independent storage. Replay updates writable
ports in place. Fixed-length slices, broadcast arithmetic and assignments,
sums, vector and matrix products, and 1-D convolution lower to loops and
memory operations. For example, `x[::2, :] - bias` subtracts a vector of
per-column offsets from every other row.
See the [memory guide](docs/arrays.rst) and [banked FIR example](examples/arrays.py)
for Vitis memory interfaces, partitioning and output buffers.

## Complex fixed point

Pass `APyCFixed` and `APyCFixedArray` samples, or describe one complex word
with `hls.ComplexFixedFormat(int_bits, frac_bits)`. Both components have
that format. A `cfixed<3,5>` word stores two 8-bit components, 16 bits in all.

```python
from apytypes import APyCFixedArray
import apytypes_hls as hls


def correlate(x, y):
    return (x @ y.conj()).cast(4, 8)


x = APyCFixedArray.from_float([1+0.5j, -0.25j], 3, 5)
y = APyCFixedArray.from_float([0.5j, 1-0.5j], 3, 5)
k = hls.compile(correlate, inputs={"x": x, "y": y})
assert k.evaluate(x=x, y=y).is_identical(correlate(x, y))
print(k.export_cpp("catapult"))                    # ac_complex<ac_fixed<...>>
print(k.export_cpp("vitis", complex_layout="split"))  # x_re, x_im, y_re, y_im
```

The IR and MLIR retain complex values. Algorithmic C uses widening
`ac_complex` operators; Vitis uses `std::complex<ap_fixed<...>>` storage
with explicit full-width component arithmetic. Bambu and Dynamatic split
ports, while XLS packs each word with real in the low bits.

Complex division (`x / y`) works on scalars and elementwise on arrays.
All backends share one sum of squares between two signed divisions.
Each component has the same format as a real division of the input
components. A zero divisor raises `ZeroDivisionError` in replay and
produces two zero components in hardware.

Use `k.lower_complex()` to inspect or export a real-only kernel. Each
complex product, including the numerator of a division, uses four real
multiplications by default. `k.lower_complex(multiplication="3m")` uses
three wider multiplications instead. See the [complex fixed-point
guide](docs/numerics.rst#complex-fixed-point) for supported operations and layout.

## Complex floating point

Pass `APyCFloat` or `APyCFloatArray` samples, or specify the format of
each component with `hls.ComplexFloatFormat(exp_bits, man_bits, bias=None)`.

```python
import apytypes_hls as hls


def rotate(x, phase):
    return x * phase.conj()


half = hls.ComplexFloatFormat(5, 10)
k = hls.compile(rotate, inputs={"x": half, "phase": half})
x, phase = half.from_float(1 + 2j), half.from_float(1j)
assert k.evaluate(x=x, phase=phase).is_identical(rotate(x, phase))
print(k.export_cpp("catapult"))  # ac_complex<ac_float<...>>
print(k.export_cpp("vitis", allow_flush_to_zero=True, complex_layout="split"))
```

Multiplication rounds each of four products before combining them.
Division uses the ratio of the divisor components rather than a sum of
squares. See the [complex floating-point guide](docs/numerics.rst#complex-floating-point)
for rounding, port layouts and backend limitations.

## Real floating-point scalars

Pass `APyFloat` samples or `hls.FloatFormat(exp_bits, man_bits, bias=None)`.
The IR shows `float<E,M,B>`: exponent width, stored mantissa width and bias.
The sign bit makes the total width `1 + E + M`. An omitted bias defaults
to `2**(E - 1) - 1`.

```python
import apytypes_hls as hls


def multiply_add(u, v, c):
    return u * v + c


half = hls.FloatFormat(5, 10)
bf16 = hls.FloatFormat(8, 7)
kernel = hls.compile(multiply_add, inputs={"u": half, "v": half, "c": bf16})
kernel.print_ir()
```

```text
func @multiply_add(%u: float<5,10,15>, %v: float<5,10,15>, %c: float<8,7,127>) {
  %0 = fmul {round=TIES_EVEN} %u, %v : float<5,10,15>
  %1 = fadd {round=TIES_EVEN} %0, %c : float<8,10,127>
  return %1
}
```

The product rounds to binary16 **before** the addition produces a 19-bit
result. The [runnable example](examples/mixed_precision.py) shows why:
for `(1 + 2**-6) * (1 - 2**-6) - 1`, ties-to-even gives zero and rounding
toward zero gives `-2**-11`. A fused operation would give `-2**-12`.

The compiler captures the active floating-point mode at compilation, or
you can supply `float_quantization=` to `hls.compile`. Inline
`APyFloatQuantizationContext` blocks override it locally. Arithmetic and casts
replay with their recorded modes even when the caller's mode changes.
An explicit `cast(quantization=...)` takes precedence. Numeric literals and
`APyFloat.from_float` use ties-to-even. Raw constants from `APyFloat.from_bits`
retain their bit patterns.

Supported operations include unary signs, `abs(x)`, `x.is_zero`, `+`, `-`, `*`, `/`,
`cast` and the four standard-format cast helpers. Operands may have different floating
formats and custom biases. Direct arithmetic between `APyFloat` and
`APyFixed` is not supported.

## Fixed-point scalars

The frontend supports scalar `APyFixed` inputs, constants, local assignments,
unary signs, `abs(x)`, `x.is_zero`, addition, subtraction, multiplication,
division, constant shifts and casts. Absolute value adds one integer bit.
Shifts move the binary point without changing the stored bits.
Python numeric operands are converted to the other operand's format.

All hardware backends support real fixed-point division. The quotient
`a / b` has `a.bits + b.bits + 1` bits, including `a.frac_bits + b.int_bits`
fractional bits. The numerator is widened before division and the quotient
truncates toward zero. For example, dividing 1 by 3 with two
`FixedFormat(3, 5)` inputs produces 85/256 in `FixedFormat(9, 8)`.
The full quotient must fit the backend even if cast immediately.
A zero divisor raises `ZeroDivisionError` in replay; generated hardware
returns a zero quotient. Guard the division explicitly if zero is a valid
input and replay must match hardware.

Casts default to `TRN` and `WRAP`. APyTypes 0.5.1 has no public getters for
ambient fixed-point cast settings. When compiling under a different entry
policy, pass `quantization=` and/or `overflow=` to `hls.compile`. Inline
`with APyFixedCastContext(...):` blocks override these settings field by
field. Explicit cast arguments take precedence. Construct contexts directly
in the `with` statement: saved contexts can change the outer cast policy in
APyTypes 0.5.1.

## Control flow

Use Boolean ports and scalar comparisons in `if`/`elif`/`else` statements,
conditional expressions and return values. Chains such as `-1 <= x < 1`
evaluate the middle operand once. Combine Booleans and comparison results
with `and`, `or` and `not`. Chains, `and` and `or` short-circuit.

```python
def in_band(x, enabled, bypass):
    return bypass or (enabled and -1 <= x < 1)


fmt = hls.FixedFormat(3, 5)
kernel = hls.compile(in_band, inputs={"x": fmt, "enabled": bool, "bypass": bool})
assert kernel.evaluate(x=fmt.from_float(0.5), enabled=True, bypass=False) is True
```

Use an explicit comparison such as `x != 0` for numeric inputs. In APyTypes
0.5.1 even an `APyFixed` zero is truthy in Python.

Both paths of a runtime branch are compiled, but only the selected path runs.
Values that meet at a branch widen automatically. For example, choosing
between `x` and `-x` keeps the extra integer bit from fixed-point negation
on both paths. The IR shows the casts, and later operations use that
common format. See the [format rules](docs/numerics.rst) for details.

```python
def feedback(x, step):
    for _ in hls.range(7, unroll=3):
        if x < 0:
            x = (x + step).cast(3, 5)
        else:
            x = (x - step).cast(3, 5)
    return x


fmt = hls.FixedFormat(3, 5)
kernel = hls.compile(feedback, inputs={"x": fmt, "step": fmt})
kernel.print_ir()
```

Ordinary `range` works with static or bounded runtime endpoints. Here
`hls.range` runs like Python `range`, but the compiler emits two groups
of three iterations followed by one remaining iteration. Every cast
stays in order. Index arithmetic and comparisons can stay inside the
loop. For a simple fixed-point sum, the compiler infers a feedback
format wide enough for all iterations. If a cast changes the format on
the first iteration, the compiler can run that iteration separately and
keep the rest as a loop. Format-dependent operations can still require
specializing individual iterations.

`continue` skips the rest of one iteration, `break` exits the innermost
loop, and `return` exits the whole kernel. This also applies inside an
unrolled group. A loop's `else` runs only on normal exhaustion.

### Tuples, pattern matching and iterators

Use tuple assignment to swap values without a temporary. Nested unpacking
also works in loop targets. `match` evaluates its subject once and executes
the first matching case whose guard passes.

```python
def route(x, y, mode):
    for i, (a, b) in enumerate(zip(range(3), reversed(range(3)))):
        match mode:
            case 0 if a < b:
                x, y = y, x
            case 1 | 2 if i == mode:
                return y, x
    return x, y
```

`zip` stops at the shortest input. Combine these iterators with static
ranges, capped runtime ranges and fixed tuples. Tuple results keep their
structure in Python; `kernel.outputs` lists the hardware outputs in
order. See [structured bindings and iterators](docs/numerics.rst) for
supported patterns and output conventions.

### Integer ports and runtime loop bounds

```python
FRAC = 4

def accumulate(x, n, width):
    for i in hls.range(n, max_tripcount=64, unroll=2):
        x = (x + i).cast(width, FRAC)
    return x

fmt = hls.FixedFormat(8, FRAC)
kernel = hls.compile(accumulate, inputs={"x": fmt, "n": hls.IndexFormat(0, 64)},
                     static={"width": 8})
result = kernel.evaluate(x=fmt.from_float(1.5), n=3)
```

`n` is a runtime integer with inclusive bounds. Use `int` for a signed
32-bit input. Integer results are supported too. The compiler binds
`width` and the global `FRAC` at compile time, so neither is a port.

With these bounds, `range(n)` and `hls.range(n, unroll=2)` need no
explicit maximum. The compiler can also prove bounds for monotone integer
loops such as `while n > 0: n -= 1`. When needed, `max_tripcount` caps a
range in both Python and hardware. In contrast, `with hls.max_iterations(64):`
declares a termination promise for one `while`; IR replay checks it.
See [runtime loop bounds](docs/numerics.rst) for examples.

### Helper functions

Ordinary Python helpers are inlined automatically. No decorator is needed.

```python
def scale(x, gain, width=8):
    return (x * gain).cast(width, 4)


def cascade(x, gain, n):
    for _ in range(n):
        x = scale(x, gain)
    return x


fmt = hls.FixedFormat(8, 4)
kernel = hls.compile(cascade, inputs={"x": fmt, "gain": fmt, "n": hls.IndexFormat(0, 12)})
```

The compiler reads the helper's source rather than calling it. It specializes
each call to its arguments and active rounding settings. Recursive calls,
variadic signatures and unsupported side effects are rejected.

## Choosing an exporter

| Target | Fixed point | Floating point |
|---|---|---|
| `kernel.export_cpp()` | Signed `ac_fixed<W,I,true>` | Vitis, opt-in only |
| `kernel.export_cpp("catapult")` | `ac_fixed` | `ac_float` with per-operation precision and rounding |
| `kernel.export_project("bambu")` | `ac_fixed`; C99 for `TO_POS` and `TO_AWAY` | TrueFloat, one format and rounding mode per function |
| `kernel.export_project("dynamatic")` | `_BitInt` up to 32 bits, C99 up to 64 bits | Uniform binary32 or binary64, ties to even |
| `kernel.export_project("xls")` | Native Google XLS IR and a combinational Verilog launcher | Not supported |
| `kernel.export_cpp("vitis")` | `ap_fixed` | `ap_float`, opt-in only |

Catapult export marks the top function. Use `kernel.export_cpp("ac_float")`
for the same floating-point source without the pragma. Algorithmic C ports
carry **numeric values**, not packed APyFloat bits. Use standard biases,
finite normal inputs and intermediates or zero, and nonzero divisors.
Overflow saturates, underflow differs, and zero has no sign.

Width limits apply to **every intermediate**. For standalone fixed-point C99,
use `kernel.export_c(target, force_c99=True)` or pass the same flag to
`export_project`. The integer C paths and XLS use raw two's-complement ports.
For Bambu floating point, use the generated launcher: compiling the C file
alone does **not** implement custom precision. See the
[export guide](docs/portable.rst) for supported modes and simulation limits.

Use `kernel.export_xls()` for [Google XLS](https://google.github.io/xls/) IR
alone. XLS preserves exact bit widths, including products wider than 64 bits.
It lowers branches to selects and fully expands bounded loops. The
[XLS example](examples/xls.py) covers the fixed-point filter; this backend
does not support floating point.

The [export gallery](https://apytypes.github.io/apytypes_hls/auto_examples/)
shows the generated files for each target. Run any of the standalone
examples from the repository root to write the supported kernels under `build/hls`:

```sh
python examples/vitis.py
python examples/bambu.py
python examples/dynamatic.py
python examples/catapult.py
python examples/xls.py
```

Bambu, Dynamatic and XLS projects include a launcher for each kernel:

```sh
sh build/hls/bambu/run.sh       # requires bambu on PATH
sh build/hls/dynamatic/run.sh   # set DYNAMATIC_DIR to the absolute build root
sh build/hls/xls/run.sh         # requires opt_main and codegen_main on PATH
sh build/hls/bambu-float/run.sh       # TrueFloat: E=6, M=12, bias=10
sh build/hls/dynamatic-float/run.sh   # binary32
```

Only the selected shell script invokes an HLS tool. The
[RTL workflow](.github/workflows/rtl.yml) installs each compiler in a
separate job and checks for top-level RTL. For XLS it also simulates the
generated Verilog with Icarus and compares raw output bits with APyTypes.

## Vitis and general limitations

For fixed point, Vitis export supports `WRAP` and `SAT` with `TRN`, `TRN_ZERO`, `RND`,
`RND_ZERO`, `RND_INF`, `RND_MIN_INF` and `RND_CONV` and their equivalent
APyTypes names. It rejects unmapped policies rather than
assuming C++ expression semantics match APyTypes.

Vitis floating-point export is off by default because
[Vitis `ap_float`](https://docs.amd.com/r/en-US/ug1399-vitis-hls/Arbitrary-Precision-Floating-Point-Library-ap_float-int-W-int-E)
flushes subnormal operands and results to zero. If that difference is
acceptable, export the mixed-precision kernel above with:

```python
cpp = kernel.export_cpp(target="vitis", allow_flush_to_zero=True)
```

The flag does **not** change rounding. Every floating-point arithmetic
operation and cast must use `TIES_EVEN` (or `RND_CONV`). Unsupported modes,
widths and custom biases still raise `hls.CompileError`. Python replay
continues to use APyTypes semantics.

Unsupported syntax raises `hls.CompileError`. Unbounded loops, dynamic steps,
dynamic array shapes, saved contexts, stochastic rounding, general scheduling,
MLIR-to-hardware lowering and direct RTL generation
are outside this implementation. See the
[design and implementation plan](APYTYPES_HLS.md) for the roadmap.

## Documentation

The [documentation](https://apytypes.github.io/apytypes_hls/) is built
with Sphinx from [docs/](docs/) and the public API docstrings.
Sphinx-Gallery runs the [export examples](examples/) during the build.
To check the examples and build the HTML site from the repository root:

```sh
python -m pip install -e ".[docs]"
python -m sphinx -M doctest docs build/docs -W
python -m sphinx -M html docs build/docs -W
```

Open `build/docs/html/index.html` in a browser. The
[documentation workflow](.github/workflows/docs.yml) runs both checks on
pushes and pull requests. Successful pushes to `main` and manual runs on
`main` deploy the site to GitHub Pages.

## Testing

```sh
python -m pip install -e ".[test]"
python -m pytest
```

[Python CI](.github/workflows/tests.yml) tests Python 3.11–3.14 on Linux
and 3.13 on Windows and macOS. [C++ CI](.github/workflows/c-simulation.yml)
compares generated C++ with APyTypes over all 128 pairs of two small input
formats and 16 Algorithmic C or 14 Vitis cast policies. To run locally, set
`AC_FIXED_INCLUDE` and `AC_FLOAT_INCLUDE` to the
[HLSLibs headers](https://github.com/hlslibs/ac_types/tree/master/include)
for fixed- and floating-point simulation respectively, or set
`AP_FIXED_INCLUDE` to the `include` directory of the
[Xilinx simulation headers](https://github.com/Xilinx/HLS_arbitrary_Precision_Types)
and rerun pytest with a C++14 compiler (`g++` by default, or set `CXX`).
This checks C simulation, not hardware synthesis.

## License

[MIT](LICENSE)
