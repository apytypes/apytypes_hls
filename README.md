# apytypes_hls

Compile straight-line [APyTypes](https://github.com/apytypes/apytypes)
scalar functions into typed dataflow graphs. Inspect and replay fixed-point
and floating-point kernels. Export fixed-point kernels to Vitis HLS, Bambu
or Dynamatic, or opt in to floating-point export for Vitis. Compilation uses
the input **formats**, not the sample values, and does not run the original
function.

See the [user guide and Python API reference](https://apytypes.github.io/apytypes_hls/)
for worked examples, rounding rules and export limits.

## Quick start

With Python 3.10 or later, from the repository root:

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
print(kernel.export_cpp(target="vitis"))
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
- Inspect `kernel.operations` for operands, result formats and source locations.
  `kernel.operation_counts()` counts IR operations, not hardware resources.
- `kernel.draw_graph()` returns Graphviz DOT text. Neither Graphviz nor Vitis
  is needed to compile, inspect or replay a kernel.

## Floating-point scalars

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

Supported operations include unary signs, `+`, `-`, `*`, `/`, `cast` and
the four standard-format cast helpers. Operands may have different floating
formats and custom biases. Direct arithmetic between `APyFloat` and
`APyFixed` is not supported.

## Fixed-point scalars

The frontend supports scalar `APyFixed` inputs, constants, local assignments,
unary signs, addition, subtraction, multiplication, division, constant shifts
and casts. Shifts move the binary point without changing the stored bits.
Python numeric operands are converted to the other operand's format.

Casts default to `TRN` and `WRAP`. APyTypes 0.5.1 has no public getters for
ambient fixed-point cast settings. When compiling under a different entry
policy, pass `quantization=` and/or `overflow=` to `hls.compile`. Inline
`with APyFixedCastContext(...):` blocks override these settings field by
field. Explicit cast arguments take precedence. Construct contexts directly
in the `with` statement: saved contexts can change the outer cast policy in
APyTypes 0.5.1.

## Bambu and Dynamatic

Use `kernel.export_c("bambu")` or `kernel.export_c("dynamatic")` for standalone
C99 source. Pass each input as `value.to_bits()` and decode the result with
`kernel.output.format.from_bits(raw)`. No vendor headers are required.

The [open-source HLS example](examples/open_source.py) uses
`kernel.export_project(target)` to write the filter kernel and a separate
launch script for each tool. From the repository root:

```sh
python examples/open_source.py
sh build/hls/bambu/run.sh       # requires bambu on PATH
sh build/hls/dynamatic/run.sh   # set DYNAMATIC_DIR to the absolute build root
```

Only the selected shell script invokes an HLS tool. All inputs and
intermediates must fit in 64 bits. See the [C export guide](docs/portable.rst)
for supported cast policies, tool setup and verification. The
[RTL workflow](.github/workflows/rtl.yml) installs each compiler in a
separate job and checks that it produces RTL for the filter.

## Vitis and general limitations

For fixed point, Vitis export supports `WRAP` and `SAT` with `TRN`, `TRN_ZERO`, `RND`,
`RND_ZERO`, `RND_INF`, `RND_MIN_INF` and `RND_CONV` and their equivalent
APyTypes names. It rejects division and unmapped policies rather than
assuming C++ expression semantics match APyTypes.

Floating-point export is off by default because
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

Unsupported syntax raises `hls.CompileError`. Branches, loops, arrays,
saved contexts, stochastic rounding, scheduling, MLIR and direct RTL generation
are outside this implementation. See the
[design and implementation plan](APYTYPES_HLS.md) for the roadmap.

## Documentation

The [documentation](https://apytypes.github.io/apytypes_hls/) is built
with Sphinx from [docs/](docs/) and the public API docstrings. To check
the examples and build the HTML site from the repository root:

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

[Python CI](.github/workflows/tests.yml) tests Python 3.10–3.14 on Linux
and 3.13 on Windows and macOS. [C++ CI](.github/workflows/c-simulation.yml)
compares generated C++ with APyTypes over all 128 pairs of two small input
formats and 14 cast policies. To run that test locally, set
`AP_FIXED_INCLUDE` to the `include` directory of the
[Xilinx simulation headers](https://github.com/Xilinx/HLS_arbitrary_Precision_Types)
and rerun pytest with a C++14 compiler (`g++` by default, or set `CXX`).
This checks C simulation, not hardware synthesis.

## License

[MIT](LICENSE)
