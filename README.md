# apytypes_hls

Compile a straight-line [APyTypes](https://github.com/apytypes/apytypes)
fixed-point function into a typed dataflow graph and Vitis HLS C++. The
original function remains executable as a bit-accurate reference. Compilation
uses the input **formats**, not the sample values, and does not run the function.

## Quick start

With Python 3.10 or later, from the repository root:

```sh
python -m pip install -e .
python examples/filter_step.py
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

## Current scope

The frontend supports scalar `APyFixed` inputs, constants, local assignments,
unary signs, addition, subtraction, multiplication, division, constant shifts
and casts. Shifts move the binary point without changing the stored bits.
Python numeric operands are converted to the other operand's format.

Casts default to `TRN` and `WRAP`. APyTypes 0.5.1 has no public getters for
ambient fixed-point cast settings. When compiling under a different entry
policy, pass `quantization=` and/or `overflow=` to `hls.compile`. Inline
`with APyFixedCastContext(...):` blocks override these settings field by
field. Explicit cast arguments take precedence. Construct contexts directly
in the `with` statement: [saved contexts can change the outer cast policy in
APyTypes 0.5.1](docs/apyfixed-cast-context.md).

The Vitis exporter supports `WRAP` and `SAT` with `TRN`, `TRN_ZERO`, `RND`,
`RND_ZERO`, `RND_INF`, `RND_MIN_INF` and `RND_CONV` and their equivalent
APyTypes names. It rejects division and unmapped policies rather than
assuming C++ expression semantics match APyTypes.

Unsupported syntax raises `hls.CompileError`. Branches, loops, arrays,
floating point, saved contexts, stochastic rounding, scheduling, MLIR and RTL
generation are outside this first implementation. See the
[design and implementation plan](APYTYPES_HLS.md) for the roadmap.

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
