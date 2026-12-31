# High-level synthesis from APyTypes programs

The goal is to synthesize hardware from an ordinary APyTypes function while
keeping that function executable as a bit-accurate reference model. The compiler
should tell the designer which operations it found, the word length at every
intermediate result, and where quantization and overflow occur.

**Status:** The [package](README.md) compiles and replays scalar and array functions with
branches and bounded loops and exports C, C++, Google XLS IR and high-level
MLIR. Lowering MLIR to hardware and general scheduling remain proposals. See the
[implementation and verification plan](#implementation-and-verification-plan)
for current test coverage and remaining work.

## From a Python expression to a typed graph

Consider a multiply, an addition and an explicit cast:

```python
from apytypes import APyFixed


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


x = APyFixed.from_float(1.25, int_bits=3, frac_bits=5)
a = APyFixed.from_float(0.5, int_bits=2, frac_bits=4)
b = APyFixed.from_float(0.25, int_bits=3, frac_bits=5)
```

Here `Q(I,F)` means a signed fixed-point number with `I` integer bits
**including the sign bit**, `F` fractional bits and `W = I + F` total bits.

```text
x Q(3,5) ──┐
           × ── Q(5,9) ──┐
a Q(2,4) ──┘             + ── Q(6,9) ── cast ── Q(3,5)
b Q(3,5) ────────────────┘
```

| Operation | Left input | Right input | Result | Result bits |
|-----------|------------|-------------|--------|-------------|
| Multiply  | Q(3,5)     | Q(2,4)      | Q(5,9) | 14          |
| Add       | Q(5,9)     | Q(3,5)      | Q(6,9) | 15          |
| Cast      | Q(6,9)     | —           | Q(3,5) | 8           |

For two real fixed-point operands, multiplication adds the integer widths and
the fractional widths. Addition aligns the binary points, keeps the greater
fractional width and adds one carry bit to the greater integer width. The
[scalar implementation](src/apyfixed.cc) computes these formats before doing
the arithmetic. The cast is the first point in this expression that can lose
precision or overflow. The example returns 0.875, with raw bits `0x1C`.

## Inspecting an existing program

Each approach answers a different question:

| Approach | What it reveals | Limitation |
|----------|-----------------|------------|
| Python AST | Branches, loops and expressions | Needs format inference |
| Operator tracing | Formats for one execution | Misses untaken paths |
| Native tracing | Arithmetic inside C++ kernels | Needs library changes |

### Runnable operator trace

Run this after the first Python block. It temporarily wraps three methods on
the real class, so the function itself needs no edits.

```python
from unittest.mock import patch


def fmt(value):
    if isinstance(value, APyFixed):
        return (value.bits, value.int_bits, value.frac_bits)
    return type(value).__name__


def trace(name):
    original = getattr(APyFixed, name)

    def logged(*args, **kwargs):
        inputs = [fmt(arg) for arg in args]
        result = original(*args, **kwargs)
        print(name, inputs, "->", fmt(result))
        return result

    return patch.object(APyFixed, name, logged)


reference = filter_step(x, a, b)
with trace("__mul__"), trace("__add__"), trace("cast"):
    result = filter_step(x, a, b)

assert result.is_identical(reference)
assert result.to_bits() == 0x1C
```

The tuples are `(total bits, integer bits, fractional bits)`:

```text
__mul__ [(8, 3, 5), (6, 2, 4)] -> (14, 5, 9)
__add__ [(14, 5, 9), (8, 3, 5)] -> (15, 6, 9)
cast [(15, 6, 9)] -> (8, 3, 5)
```

This is a diagnostic prototype. Patching the class affects other callers in
the process until the context exits. The example does not intercept reflected
operators, constructors, indexing, array methods or implicit conversions. It
reports the result format of a cast, not the effective rounding policy.

### From a log to a dataflow graph

Assign each produced value a unique ID and record its input IDs. Two values
with the same format or numerical value need not have the same producer.
Conversely, using one product twice should create two edges, not two products.
Track versions of mutable arrays and in-place operations, not just Python
object identities. A proposed native interface could look like this:

```python
with APyTraceContext() as trace:
    result = filter_step(x, a, b)

trace.print()
trace.to_graphviz()
trace.to_json()
trace.operation_counts()
```

Record the operation, source location, operand and result IDs, constants,
formats, array shapes, and effective quantization, overflow and accumulator
settings. For floating point, record exponent width, mantissa width and bias;
for complex values, describe each component. The
[Python type stubs](lib/apytypes/_apytypes.pyi) list the available properties.

Distinguish a **kernel operation** from its **arithmetic implementation**.
For example, Python sees one `A @ x`. The
[array implementation](src/apyfixedarray.cc)
selects an inner product and accumulator format internally. A compiler can
keep a dot product as one node with a reduction contract, then expand it later.
An exact trace of what the native kernel actually did needs instrumentation
inside that kernel. Report source operations, dynamic counts and synthesized
hardware resources separately.

## Compiler architecture

Use the abstract syntax tree (AST) to preserve program structure and a typed
intermediate representation (IR) to capture numerical behavior. A dynamic
trace is useful for checking the compiler, but is not a complete specification
of a program with input-dependent control flow.

```text
             Python function + input formats and shapes
                               |
                 AST + compile-time evaluation
                               |
                  Typed APyTypes IR in SSA form
                               |  <── scheduling directives
                 +-------------+-------------+
                 |                           |
           HLS C++ emitter             MLIR lowering
         ap_fixed / ac_fixed       arith, scf, memref
                 |                           |
          Vitis / Catapult          CIRCT HLS flows
                 |                           |
                 +-------------+-------------+
                               |
                              RTL
```

### Specialization and type inference

1. Parse the function and bind each input to a format and, for arrays, a
   shape. Treat sample input **values** as unknown unless explicitly marked
   constant. An example where `x > 0` must not eliminate the other branch.
2. Evaluate static quantities such as coefficient literals, loop bounds and
   format arguments. Resolve supported calls and arithmetic contexts. Reject
   unsupported dynamic behavior with a source location rather than silently
   compiling one observed execution.
3. Infer formats for intermediate expressions. For value-independent rules,
   apply the real APyTypes operator to representative operands and inspect
   the result. For example, `lhs.prototype * rhs.prototype` gives the product
   format without duplicating the multiplication rule in Python.
4. Use dedicated inference rules where dummy execution is unsafe, expensive
   or value-dependent. Examples include division by a zero prototype, dynamic
   shifts, stochastic rounding and large array operations. A longer-term
   option is to expose the C++ format calculations directly.
5. Build static single assignment (SSA) values, explicit branches, loop-carried
   values and memory operations. Keep casts and implicit conversions visible.
   At branch joins, widen each merged value to a common representation.
   Fixed point takes the maximum integer and fractional widths separately;
   floating point covers both exponent ranges and the wider mantissa.
   Insert casts after branch arithmetic. The selected number is preserved,
   but subsequent operations use the common format, not a path-specific one.

For the example above, a human-readable IR could be:

```text
func @filter_step(%x: fixed<3,5>, %a: fixed<2,4>, %b: fixed<3,5>) {
    %p = mul %x, %a                         : fixed<5,9>
    %s = add %p, %b                         : fixed<6,9>
    %r = cast %s {quant=TRN, overflow=WRAP} : fixed<3,5>
    return %r
}
```

Here `fixed<I,F>` follows the Q notation, not the C++ template convention.
The [default fixed-point cast](src/apytypes_common.cc) truncates toward
negative infinity and wraps. Resolve overrides from the
[active context](src/apytypes_context.cc) and explicit cast arguments before
lowering. Equal source and destination widths alone do not describe a cast.

### Proposed compiler API

Keep the initial implementation in a separate package so that numerical
simulation does not depend on a synthesis toolchain.

```python
import apytypes_hls as hls

kernel = hls.compile(filter_step, inputs={"x": x, "a": a, "b": b})
kernel.print_ir()
kernel.draw_graph()
kernel.operation_counts()
kernel.export_cpp(target="vitis")
kernel.export_mlir()
```

## Floating-point formats and rounding

For an `APyFloat`, record `float<E,M,B>`: exponent bits, stored mantissa
bits (excluding the implicit leading bit) and exponent bias. The total width
is `1 + E + M`. A 16-bit value could be binary16 or bfloat16; the width alone
does not identify the arithmetic. For arrays, record the element format and
shape separately. For complex numbers, record the component format and the
order and rounding of the real operations used to implement each complex op.

| Format | E | M | B | Total bits |
|--------|--:|--:|--:|-----------:|
| Binary16 | 5 | 10 | 15 | 16 |
| Bfloat16 | 8 | 7 | 127 | 16 |
| Binary32 | 8 | 23 | 127 | 32 |
| Binary64 | 11 | 52 | 1023 | 64 |

For two real `APyFloat` operands, [scalar arithmetic](src/apyfloat.cc)
(`+`, `-`, `*`, `/`) takes the maximum of the two exponent widths and the
maximum of the two mantissa widths **independently**. Unlike the fixed-point
product, the floating-point product need not grow at all. Each operation
rounds to its own result format, even if there is no explicit cast.

For standard biases the result bias is `2**(E - 1) - 1`. For custom biases,
use the [library's bias calculation](src/apyfloat_util.h). With result
exponent width `E`, scale each input as `S_i = (B_i + 1) << (E - E_i)`;
the new bias is `((S_1 + S_2) >> 1) - 1`. Do not simply pick the larger bias.

### A mixed-precision multiply-add

This runnable example uses two binary16 factors and a bfloat16 addend.
The product remains binary16, but the addition produces a **19-bit** result.

```python
from apytypes import APyFloat, APyFloatQuantizationContext, QuantizationMode

u = APyFloat.from_float(1 + 2**-6, exp_bits=5, man_bits=10)
v = APyFloat.from_float(1 - 2**-6, exp_bits=5, man_bits=10)
c = APyFloat.from_float(-1, exp_bits=8, man_bits=7)

with APyFloatQuantizationContext(QuantizationMode.TIES_EVEN):
    p = u * v
    nearest = p + c
    with APyFloatQuantizationContext(QuantizationMode.TO_ZERO):
        toward_zero = u * v + c
    assert (u * v + c).is_identical(nearest)

assert (p.bits, p.exp_bits, p.man_bits, p.bias) == (16, 5, 10, 15)
assert (nearest.bits, nearest.exp_bits, nearest.man_bits, nearest.bias) == (
    19, 8, 10, 127
)
assert float(nearest) == 0.0
assert float(toward_zero) == -(2**-11)
```

The exact product is `1 - 2**-12`, halfway between two binary16 values.
Ties-to-even rounds it to 1; rounding toward zero selects `1 - 2**-11`.
Adding −1 exposes the difference. A fused multiply-add with only one final
rounding would yield `-2**-12`, a third answer. Neither widening the product
early nor contracting the two operations is generally bit-exact.

In the proposed IR, the first path would read:

```text
%p = fmul %u, %v {round=TIES_EVEN} : float<5,10,15>
%r = fadd %p, %c {round=TIES_EVEN} : float<8,10,127>
```

For dynamic tracing, extend the earlier formatter to report
`(value.bits, value.exp_bits, value.man_bits, value.bias)` and wrap the
floating-point methods as well. Capture the effective rounding mode at the
operation, not by inspecting the returned object: both paths above have the
same result type.

## Accumulation and quantization contexts

APyTypes contexts specify **numerical behavior**, not scheduling hints.
They determine the result even in ordinary Python execution. In particular,
a wider accumulator is not equivalent to a wider cast on the final result.

### What changes inside a dot product?

In the [real floating-point inner product](src/apyfloatarray.cc), an active
accumulator context supplies the result format and rounding mode. The
[inner loop](src/apyfloat_util.h) starts at positive zero, rounds each
product directly into that format, then rounds the running sum in the same
format in index order. There is no intervening narrow product or implied FMA.

```python
from apytypes import (
    APyFloatAccumulatorContext,
    APyFloatArray,
    APyFloatQuantizationContext,
    QuantizationMode,
)

a = APyFloatArray.from_float([1 + 2**-6, -1], exp_bits=5, man_bits=10)
h = APyFloatArray.from_float([1 - 2**-6, 1], exp_bits=5, man_bits=10)

with APyFloatQuantizationContext(QuantizationMode.TIES_EVEN):
    narrow = a @ h
    with APyFloatAccumulatorContext(exp_bits=8, man_bits=23):
        wide = a @ h
    assert (a @ h).is_identical(narrow)

assert narrow.bits == 16 and float(narrow) == 0.0
assert wide.bits == 32 and float(wide) == -(2**-12)
assert float(narrow.cast(exp_bits=8, man_bits=23)) == 0.0
```

The first product is the same halfway case as before. Binary32 retains its
low bit, so the second term cancels the 1 but leaves `-2**-12`. Widening
the already rounded binary16 dot product cannot recover that bit.

A proposed reduction node can retain these details until loop lowering:

```text
%y = dot %a, %h {
    product = float<8,23,127>, accumulator = float<8,23,127>,
    product_round = TIES_EVEN, add_round = TIES_EVEN,
    initial = +0.0, order = increasing_index, fused = false
} : float<8,23,127>
```

The accumulator context applies to kernels that consult it, such as real
array inner products, matrix multiplication and convolution. It does not
rewrite an arbitrary Python loop containing `acc = acc + x[i] * h[i]`.
In particular, starting a scalar loop with a wide accumulator does not
widen the multiplication of two narrow operands. Do not substitute that
loop for `@` without checking the product format.

### Resolving nested contexts in the frontend

Keep separate entries for the four [context types](src/apytypes_context.cc).
The rule for an omitted field depends on the operation and context:

- `APyFloatQuantizationContext` selects the floating arithmetic rounding
  mode. The library default is `TIES_EVEN`.
- `APyFloatAccumulatorContext` sets E and M. An omitted bias uses the
  standard bias for E. Omitted rounding captures the current floating
  mode at construction.
- `APyFixedCastContext` overrides rounding or overflow for fixed casts.
  Omitted fields inherit the outer cast settings on entry.
- `APyFixedAccumulatorContext` sets the accumulator format. Omitted modes
  default to `TRN` and `WRAP`, independently of the fixed cast context.

1. **Specialize the entry state.** Record relevant ambient settings as part
   of the compilation key, or require them as explicit compiler inputs.
   A cached kernel must not silently reuse a different rounding policy.
2. **Distinguish construction from entry.** A floating accumulator built
   under `TO_ZERO` with no explicit rounding still uses `TO_ZERO` when later
   entered under `TIES_EVEN`. Its mode governs that reduction, not unrelated
   scalar arithmetic. Preserve this distinction for saved context objects.
3. **Push on entry, restore on exit.** Propagate the active settings into
   called functions and nested regions. Resolve explicit cast arguments
   before context defaults, field by field. For example, an explicit fixed
   overflow mode need not override inherited quantization. Do not apply a
   generic rule to every constructor: `APyFloat.from_float` uses ties-to-even,
   while a scalar floating `cast` with omitted rounding uses the active mode.
4. **Attach resolved policies to the IR.** For deterministic, static modes,
   the `with` block need not generate hardware state. Record rounding at
   each arithmetic or cast boundary and the reduction policy on each kernel.
   If a runtime input selects a policy, emit supported control logic or
   diagnose the unsupported case rather than specializing to a sample value.

Keep the fixed-point reduction distinct from the explicit FIR loop below.
The [fixed inner product](src/apyfixed_util.h) with a configured accumulator
casts each product before adding it. Do not infer a saturating add after
every term merely because product overflow is set to `SAT`. A cast on the
running sum in the Python source is a different operation.

### Stochastic rounding

A stochastic operation consumes random state. The floating quantization and
accumulator contexts save and restore the random engine as well as the seed.
Model that state explicitly, for example as an extra SSA input and output.
A seed alone is insufficient: the generator, initialization, draw order and
number of draws must agree. Avoid consuming samples during type inference.
Unrolling or sharing operators must preserve the stream seen by each logical
operation. If the backend cannot reproduce it, reject bit-exact synthesis
for that mode rather than silently switching to deterministic rounding.

## Backend A: synthesizable C++

The default fixed-point exporter uses Algorithmic C `ac_fixed<W,I,true>`.
The filter product and sum are `ac_fixed<14,5,true>` and `ac_fixed<15,6,true>`;
only the final cast applies `AC_TRN` and `AC_WRAP`. Bambu uses this path by
default; Catapult export also marks the top function. See the
[export guide](docs/portable.rst) for the C99 fallback, Dynamatic's
`_BitInt` implementation and the floating-point project options.

For Vitis HLS, `ap_fixed<W,I>` takes the **total width first**. Naming the
intermediate types makes unintended narrowing easier to spot.

```cpp
#include <ap_fixed.h>

ap_fixed<8, 3> filter_step(
    ap_fixed<8, 3> x, ap_fixed<6, 2> a, ap_fixed<8, 3> b
) {
    ap_fixed<14, 5> product = x * a;
    ap_fixed<15, 6> sum = product + b;
    return ap_fixed<8, 3, AP_TRN, AP_WRAP>(sum);
}
```

| APyTypes construct | Candidate Vitis representation |
|--------------------|--------------------------------|
| Real fixed-point Q(I,F) | `ap_fixed<I+F,I>` |
| Fixed-point array | Statically shaped array of element types |
| Complex fixed point | `std::complex<ap_fixed<I+F,I>>` or separate real and imaginary ports |
| `QuantizationMode.TRN` | `AP_TRN` |
| `QuantizationMode.TRN_ZERO` | `AP_TRN_ZERO` |
| `OverflowMode.WRAP` | `AP_WRAP` |
| `OverflowMode.SAT` | `AP_SAT` |

Check expression widths as well as destination widths. In Vitis, rounding
and overflow modes apply at assignment or initialization, not throughout the
expression. Widening a result after a narrow computation cannot restore lost
bits. See AMD's [fixed-point reference][amd-fixed].

Do not translate operators purely by spelling. For example, an APyTypes
fixed-point left shift by a constant moves the binary point: it increases
`I` and decreases `F` without changing the stored bits. A backend can often
reinterpret the same wires. An integer left shift in a fixed-width register
would instead discard high bits. Check division, literals, implicit casts,
nonstandard formats and each rounding mode independently for every backend.

### Complex fixed-point lowering

The frontend keeps `APyCFixed` values and `APyCFixedArray` elements as
`cfixed<I,F>`. Each component has `I+F` bits. For operands with formats
`cfixed<Ia,Fa>` and `cfixed<Ib,Fb>`, the product has component format
`fixed<Ia+Ib+1,Fa+Fb>`: one extra integer bit covers the sum or difference
of two real products. A cast acts on both components independently.

The [complex lowering pass](lib/apytypes_hls/_complex.py) preserves that
contract across scalar operations, loop feedback, branches and memories.
Algorithmic C and Catapult use widening `ac_complex` operations. Vitis keeps
complex storage but uses explicitly sized real products instead of relying
on the return type of `std::complex` multiplication. Bambu and Dynamatic
get split component ports. XLS keeps each word packed, real component
first from the least significant end. MLIR retains `!apy.cfixed<I,F>`.

For `(a + jb)(c + jd)`, the default split implementation computes
`(ac - bd, ad + bc)`. With `kernel.lower_complex(multiplication="3m")`,
compute `p = a(c+d)`, `q = (a+b)d`, `r = (b-a)c` and return
`(p-q, p+r)`. Each pre-addition grows by one bit. The last carry bit
is redundant because both results equal the full-precision four-product
expressions. Fewer real multiplications do not guarantee fewer DSP blocks.
The [complex tests](tests/test_complex_fixed.py) exhaust all pairs of
three-bit components for both decompositions. This identity does not
justify reassociating rounded floating-point operations.

### Floating-point C++ operators

For Catapult, the mixed-precision example uses `ac_float<12,2,5,Q>`
for the product and `ac_float<12,2,8,Q>` for the sum. The two extra
mantissa bits store the sign and explicit leading bit. The destination
type records each operation's rounding mode. This mapping targets finite,
normal arithmetic and unsigned zero semantics, not IEEE bit encodings.

Bambu TrueFloat is configured per function, so the exporter rejects the
mixed-precision example rather than widening its product. Dynamatic export
likewise requires a uniform binary32 or binary64 kernel.

For Vitis, a candidate for `float<E,M,B>` with standard bias is
`ap_float<1+E+M,E>`. The example above would use `ap_float<16,5>` for the
product and `ap_float<19,8>` for the sum. Explicitly convert the already
rounded product and the bfloat16 addend to the sum format before adding.
Do not assume C++ mixed-type promotions implement APyTypes inference.

Matching fields do not guarantee matching semantics. AMD's
[Vitis HLS 2026.1 documentation][amd-float] specifies that `ap_float`
flushes subnormal operands and results to zero and only supports nearest
rounding with ties to even. This rules out a direct translation of the
`TO_ZERO` path. Even the nearest path needs a proof that subnormals cannot
matter, or an implementation that handles them. For custom biases or other
unsupported semantics, use a verified custom operator or give a diagnostic.

## Backend B: MLIR

The [APy dialect](lib/apytypes_hls/mlir.py) is registered with xDSL.
`kernel.to_mlir()` constructs and verifies a module; `kernel.export_mlir()`
prints it using generic operation syntax. The [MLIR guide](docs/mlir.rst)
shows how to parse and interpret the result. For example:

```mlir
builtin.module {
  func.func @filter_step(%x: !apy.fixed<3, 5>, %a: !apy.fixed<2, 4>,
                         %b: !apy.fixed<3, 5>) -> !apy.fixed<3, 5> {
    %0 = "apy.mul"(%x, %a) : (!apy.fixed<3, 5>, !apy.fixed<2, 4>) -> !apy.fixed<5, 9>
    %1 = "apy.add"(%0, %b) : (!apy.fixed<5, 9>, !apy.fixed<3, 5>) -> !apy.fixed<6, 9>
    %2 = "apy.cast"(%1) {quantization = "TRN", overflow = "WRAP"}
        : (!apy.fixed<6, 9>) -> !apy.fixed<3, 5>
    func.return %2 : !apy.fixed<3, 5>
  }
}
```

As a future step, lower APy operations to [MLIR integer types][ints]
and the [arithmetic dialect][arith]. The binary point is then implicit in the
compiler's scaling decisions. For this kernel, the product has nine fractional
bits and the addend has five, so align the addend by four places. The final
cast discards four low bits and wraps to eight bits.

```mlir
func.func @filter_step(%x: i8, %a: i6, %b: i8) -> i8 {
  %x14 = arith.extsi %x : i8 to i14
  %a14 = arith.extsi %a : i6 to i14
  %p = arith.muli %x14, %a14 : i14
  %p15 = arith.extsi %p : i14 to i15
  %b15 = arith.extsi %b : i8 to i15
  %four = arith.constant 4 : i15
  %aligned = arith.shli %b15, %four : i15
  %sum = arith.addi %p15, %aligned : i15
  %quantized = arith.shrsi %sum, %four : i15
  %r = arith.trunci %quantized : i15 to i8
  return %r : i8
}
```

The arithmetic right shift implements `TRN`, not truncation toward zero.
Saturation would require range checks before narrowing. Other rounding modes
need their own lowering. MLIR alone does not schedule hardware or emit RTL;
a downstream flow must handle control, memory, timing and resource allocation.

### Floating-point MLIR lowering

Use built-in types such as `f16`, `bf16`, `f32` and `f64` only when their
semantics match. For example, the wide dot product above can extend both
binary16 operands exactly to `f32` before each multiply. The loop body then
uses separate `arith.mulf` and `arith.addf` operations with an `f32` running
sum. This is intentionally different from extending a rounded `f16` product.

The current exporter retains `!apy.float<E,M,B>` for all formats and explicit
rounding attributes until lowering to verified operators or bit-level logic.
Check the entire lowering path for rounding, subnormals, signed zeros,
infinities and NaNs. Do not enable contraction or reassociation through
[fast-math flags][arith] in a bit-exact path. A pipeline request is not
permission to change the reduction order.

## Loops, pragmas and scheduling

A trace of a 32-tap FIR filter might contain 32 multiplies, adds and casts.
Preserving the loop lets a synthesis tool reuse a single unit, replicate the
body, pipeline it or combine these techniques. The numerical algorithm should
remain executable in Python regardless of the requested architecture.

### Function decorators

Use decorators for directives that apply to the entire function:

```python
@hls.kernel
@hls.pipeline(ii=1)
@hls.latency(max=10)
def multiply_add(x, a, b):
    return (x * a + b).cast(int_bits=4, frac_bits=12)
```

A decorator can attach metadata without wrapping or replacing the algorithm.
For example, a minimal function-only implementation is:

```python
def pipeline(*, ii=1):
    def decorate(func):
        directives = getattr(func, "__hls_directives__", ())
        func.__hls_directives__ = (*directives, ("pipeline", {"ii": ii}))
        return func

    return decorate
```

Keep repeated directives, such as interfaces for different ports, rather
than overwriting them in a dictionary keyed only by directive name.

### Loop directives

Python [decorators][decorators] cannot be attached directly to a `for`
statement. Three alternatives work with ordinary Python syntax:

```python
# Iterator wrapper: full unrolling, or partial with factor=4.
for i in hls.unroll(range(32)):
    acc += x[i] * h[i]

# Extended range: combine directives and give the loop a stable name.
for i in hls.range(32, name="taps", unroll=4, pipeline=1):
    acc += x[i] * h[i]

# Context managers: attach directives to exactly one enclosed loop.
with hls.pipeline(ii=1), hls.unroll(factor=4):
    for i in range(32):
        acc += x[i] * h[i]
```

These are alternative spellings, not three consecutive steps. At runtime an
iterator wrapper can simply return its input. The AST frontend recognizes
the call and records the directive. A combined API would have to distinguish
decorator, iterator and context-manager uses. Prefer `hls.range` for loops
and reserve context managers for regions such as:

```python
with hls.dataflow():
    samples = read_input(x)
    filtered = process(samples)
    write_output(filtered, y)
```

### A 32-tap FIR with local directives

The [runnable FIR](examples/arrays.py) uses the implemented subset:
array ports, cyclic partitioning and grouped iterations. The kernel marker,
loop name and pipeline request below are proposals. See the
[memory guide](docs/arrays.rst) for the interface and aliasing rules.

Assume two length-32 arrays of Q(4,12) elements. Each product is Q(8,24);
adding it to the Q(8,24) accumulator produces Q(9,24). The cast restores the
accumulator format **on every iteration**, not just at the output.

```python
@hls.kernel
@hls.partition("h", kind="cyclic", factor=4)
@hls.partition("x", kind="cyclic", factor=4)
def fir(x, h):
    acc = APyFixed(0, int_bits=8, frac_bits=24)
    for i in hls.range(32, name="taps", unroll=4, pipeline=1):
        product = x[i] * h[i]
        acc = (acc + product).cast(int_bits=8, frac_bits=24)
    return acc.cast(int_bits=4, frac_bits=12)
```

One possible Vitis translation under the default cast policy is:

```cpp
#include <ap_fixed.h>

ap_fixed<16, 4> fir(ap_fixed<16, 4> x[32], ap_fixed<16, 4> h[32]) {
    #pragma HLS ARRAY_PARTITION variable=h type=cyclic factor=4 dim=1
    #pragma HLS ARRAY_PARTITION variable=x type=cyclic factor=4 dim=1

    ap_fixed<32, 8> acc = 0;
    taps: for (int i = 0; i < 32; ++i) {
        #pragma HLS UNROLL factor=4
        #pragma HLS PIPELINE II=1
        ap_fixed<32, 8> product = x[i] * h[i];
        ap_fixed<33, 9> sum = acc + product;
        acc = ap_fixed<32, 8, AP_TRN, AP_WRAP>(sum);
    }
    return ap_fixed<16, 4, AP_TRN, AP_WRAP>(acc);
}
```

[Partial unrolling][unroll] requests four copies of the loop body.
[Cyclic partitioning][partition] distributes consecutive samples across
four banks to make concurrent reads possible. An initiation interval (II)
of one requests a new iteration group every cycle. The accumulator dependency,
memory ports and clock target can prevent that. Check the achieved II,
latency and resources in the synthesis report.

### External schedules and design-space exploration

For experiments, keep only the loop name in the algorithm. Remove the two
partition decorators above and use `hls.range(32, name="taps")` without
unroll or pipeline options. Build a fresh schedule for each architecture:

```python
for factor in (1, 2, 4, 8, 16, 32):
    schedule = hls.Schedule(fir)
    if factor > 1:
        schedule.unroll("taps", factor=factor)
        for array in ("x", "h"):
            schedule.partition(array, kind="cyclic", factor=factor)
    if factor < 32:
        schedule.pipeline("taps", ii=1)
    schedule.export_cpp(target="vitis")
    schedule.synthesize(name=f"fir_{factor}")
```

| Unroll factor | Groups of taps | Products per group |
|--------------:|---------------:|-------------------:|
| 1             | 32             | 1                  |
| 2             | 16             | 2                  |
| 4             | 8              | 4                  |
| 8             | 4              | 8                  |
| 16            | 2              | 16                 |
| 32            | 1              | 32                 |

These are logical group sizes, not predicted cycle counts or DSP counts.
For full unrolling there is no remaining tap loop to pipeline; a compiler
should report that the loop-level II no longer applies. For non-divisible
trip counts, preserve a guarded final group or generate a remainder loop.

### Common directive representation

Normalize local syntax and external schedules into the same representation.
Resolve named targets within their function, diagnose ambiguous or conflicting
requests and report ignored or unsupported directives. For example, a loop
could carry these proposed MLIR attributes:

```mlir
{apy.loop_name = "taps", apy.unroll_factor = 4 : i64,
 apy.pipeline_ii = 1 : i64}
```

Attributes describe intent. A pass must interpret them, either by emitting
backend pragmas or by transforming the IR. Do not unroll a loop in the
frontend and then request the same unrolling again in the backend.

| Scope | Proposed directives | Purpose |
|-------|---------------------|---------|
| Function | `kernel`, `inline` | Entry point and call hierarchy |
| Function | `interface`, `latency` | Ports and timing constraints |
| Function or loop | `pipeline` | Target initiation interval |
| Loop | `unroll`, `flatten` | Replicate or combine loop bodies |
| Loop nest | `tile`, `interchange` | Blocking and iteration order |
| Array | `partition`, `reshape` | Memory banks and word layout |
| Operation | `bind` | Select a DSP or logic implementation |
| Region | `dataflow`, `resource_limit` | Concurrency and resource sharing |

## Numerical constraints on optimizations

**Changing widths across iterations.** Without a cast, repeated fixed-point
addition can grow the integer width on every iteration. An [MLIR scf.for][scf]
requires a stable static type for each loop-carried value. For a known trip
count, the compiler can unroll and give each result its own width. Otherwise
it must prove an equivalent fixed representation or diagnose the changing
format. It must not silently insert a narrowing cast.

**Unrolling is not reassociation.** Replicating iterations must preserve the
order of dependent operations. For example, let `sat` clamp a Q(4,0) integer
to the range −8 through 7. Start at zero and accumulate `[7, 7, -7, -7]`,
saturating after each addition:

```text
Sequential: 0 → 7 → 7 → 0 → -7
Pairwise:   sat(sat(7 + 7) + sat(-7 - 7)) = sat(7 - 8) = -1
```

A balanced adder tree changes the result. Treat `reduction_tree(arity=2)` as
a separate transformation requiring an equivalence proof or explicit consent
to different arithmetic. The same issue arises with intermediate rounding,
floating-point addition and accumulator contexts.

## Implementation and verification plan

### Implemented and tested

- **Scalar frontend.** The compiler builds typed IR from fixed-point,
  floating-point, Boolean and integer inputs. It separates runtime ports
  from static parameters and records source locations, intermediate formats,
  rounding modes and overflow policies. The [frontend tests](tests/test_frontend.py)
  compare unnamed intermediates with an operator trace. The
  [floating-point tests](tests/test_float.py) compare replay formats and raw
  bits with APyTypes, including mixed-precision cancellation, nested contexts,
  custom biases, signed zeros, subnormals, infinities and NaNs.
- **Control flow.** Tests cover short-circuit conditions, branch joins,
  signed index arithmetic and descending ranges. [Runtime loop tests](tests/test_dynamic_loops.py)
  exercise capped ranges and bounded `while` loops, including zero trips.
  [Loop inference](tests/test_inference.py) covers bounds from integer intervals
  and monotone counters, growing sums and first iterations that change format.
  [Loop exit tests](tests/test_loop_exits.py) check `continue`, `break`, early
  returns and loop `else` across nested loops and partial unrolls with a remainder.
- **Python constructs.** [Structured syntax tests](tests/test_structured_syntax.py)
  cover tuple unpacking and returns, per-element format joins, guarded
  `match` cases and combinations of `enumerate`, `zip` and `reversed`.
  [Helper inlining](tests/test_inlining.py) preserves local scope, cast
  policies and source locations and rejects recursion.

- **Arrays and reductions.** [Array tests](tests/test_arrays.py) cover typed
  loads and stores, aliasing, local buffers, fixed-length slices, sliding
  windows, broadcasting, sums, matrix products, convolution, accumulator
  contexts and the floating-point cancellation example. The
  [XLS vectors](tests/test_portable.py) include conditional memory updates,
  a broadcast add and an overlapping reversed write.

- **MLIR.** The [exporter](lib/apytypes_hls/_mlir.py) uses standard functions,
  structured control flow and the registered APy dialect. [Round-trip tests](tests/test_mlir.py)
  execute parsed modules against the shared raw-bit vectors and check floating
  point, array updates, memory directives and early exits.

### Exporters and verification coverage

| Target | Implemented | What the tests check |
|---|---|---|
| MLIR | Registered APy dialect, structured control flow and xDSL interpreter | Parse, verify and execute scalar and array kernels with raw-bit comparisons |
| Vitis | `ap_fixed` and opt-in `ap_float` with flush-to-zero | Fixed-point C++ simulation; floating-point source checks and optional header compilation |
| Algorithmic C / Catapult | `ac_fixed` and `ac_float` | Fixed-point C++ simulation and floating-point value comparisons, not packed-bit comparisons |
| Bambu | `ac_fixed`, C99 and TrueFloat | Fixed-point C++ and C simulation; top-level RTL generation for fixed and floating point |
| Dynamatic | `_BitInt`, C99 and native binary32/binary64 | Integer and floating-point C simulation and top-level RTL generation |
| Google XLS | Exact-width IR and a combinational Verilog launcher | Icarus Verilog simulation against APyTypes using the [integer C vectors](tests/test_portable.py) plus signed and wide-product cases |

The [C++ simulation workflow](.github/workflows/c-simulation.yml) checks
raw fixed-point output bits for all 128 pairs of 4-bit and 3-bit
inputs across 16 Algorithmic C and 14 Vitis cast policies. The
[RTL workflow](.github/workflows/rtl.yml) checks output bits only for XLS.
For Bambu and Dynamatic, it checks that the top-level RTL file is nonempty.

### Remaining work

- [ ] **Backend equivalence.** Add numerical simulation for Vitis `ap_float`
  and RTL co-simulation for Bambu, Dynamatic, Vitis and Catapult. Reuse the
  APyTypes vectors within the documented limits for
  [Vitis](docs/vitis.rst) and [Algorithmic C and C](docs/portable.rst).
- [ ] **Tracing.** Turn the example operator logger into a reusable tracing context.
- [ ] **Stochastic rounding.** The compiler currently rejects stochastic modes.
  To support them, model random state explicitly and compare seeded sequences
  before and after unrolling.
- [ ] **Array extensions.** Support floating-point accumulator formats that
  cannot represent the inputs exactly.
- [ ] **MLIR lowering.** Lower APy operations to standard arithmetic and
  memory operations or hardware dialects. Reuse the same bit-level tests
  after each transformation.
- [ ] **Scheduling.** Build on the existing `hls.range` unroll and trip-count
  controls with pipelining, memory directives and external schedules. Check
  bit equivalence and run RTL co-simulation for each schedule before comparing
  achieved initiation interval, latency, clock frequency, memory, DSPs and logic.

## Related projects

- [PyTorch FX](https://docs.pytorch.org/docs/stable/fx.html) illustrates
  graph capture and transformations.
- [Allo](https://cornell-zhang.github.io/allo/gallery/dive_01_data_types.html)
  provides a comparison for Python hardware compilation and fixed-point types.
- [HeteroCL](https://github.com/cornell-zhang/heterocl) explores numerical
  precision and hardware customization in Python.
- [xDSL](https://github.com/xdslproject/xdsl) offers a Python environment
  for prototyping dialects and compiler passes.
- [CIRCT HLS](https://circt.llvm.org/docs/HLS/) and
  [Calyx](https://calyxir.org/)
  are potential downstream hardware compilation paths. Evaluate the supported
  operations and maturity of a specific flow before choosing it.

[amd-fixed]: https://docs.amd.com/r/en-US/ug1399-vitis-hls/Fixed-Point-Identifier-Summary
[amd-float]: https://docs.amd.com/r/en-US/ug1399-vitis-hls/Arbitrary-Precision-Floating-Point-Library-ap_float-int-W-int-E
[ints]: https://mlir.llvm.org/docs/Dialects/Builtin/#integertype
[arith]: https://mlir.llvm.org/docs/Dialects/ArithOps/
[scf]: https://mlir.llvm.org/docs/Dialects/SCFDialect/#scffor-scfforop
[decorators]: https://docs.python.org/3/reference/compound_stmts.html#function-definitions
[unroll]: https://docs.amd.com/r/2025.1-English/ug1399-vitis-hls/pragma-HLS-unroll
[partition]: https://docs.amd.com/r/2025.1-English/ug1399-vitis-hls/pragma-HLS-array_partition
