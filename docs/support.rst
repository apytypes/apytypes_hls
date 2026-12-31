Supported APyTypes operations
=============================

Use the first tables to check what you can write **inside a kernel**.
Then check :ref:`support-backends` for the target you plan to use.
:func:`apytypes_hls.compile` can accept a function for replay and
:doc:`MLIR <mlir>` even when a hardware exporter cannot represent it.
Export generates source or IR; it does not run synthesis.

The reference covers the compiler's subset of APyTypes 0.5.1. A **No**
means the compiler does not support that expression on a runtime value.
You can still use the full APyTypes API in Python to prepare inputs and
check results.

Scalar expressions
------------------

.. list-table::
   :header-rows: 1
   :widths: 36 15 17 15 17

   * - Expression
     - ``APyFixed``
     - ``APyCFixed``
     - ``APyFloat``
     - ``APyCFloat``
   * - Unary ``+x``, ``-x`` and binary ``+``, ``-``, ``*``, ``/``
     - Yes
     - Yes
     - Yes
     - Yes
   * - ``abs(x)``
     - Yes
     - No
     - Yes
     - No
   * - ``x.is_zero``
     - Yes
     - Yes
     - Yes
     - Yes
   * - ``x.cast(...)`` with static format and modes
     - Yes
     - Yes
     - Yes
     - Yes
   * - ``x << n``, ``x >> n`` with a constant integer ``n``
     - Yes
     - Yes
     - No
     - No
   * - ``==``, ``!=``
     - Yes
     - Yes
     - Yes
     - Yes
   * - ``<``, ``<=``, ``>``, ``>=``
     - Yes
     - No
     - Yes
     - No
   * - ``x.real``, ``x.imag``, ``x.conj()``
     - No
     - Yes
     - No
     - Yes
   * - ``x.bits``, ``x.int_bits``, ``x.frac_bits``
     - Yes
     - Per component
     - ``bits`` only
     - Component ``bits`` only
   * - ``x.exp_bits``, ``x.man_bits``, ``x.bias``
     - No
     - No
     - Yes
     - Yes
   * - ``cast_to_half()``, ``cast_to_bfloat16()``,
       ``cast_to_single()``, ``cast_to_double()``
     - No
     - No
     - Yes
     - No
   * - ``x ** 2``, ``x // y``, ``x % y``, bitwise operations
     - No
     - No
     - No
     - No
   * - ``x.to_bits()``, ``x.is_identical(y)``
     - No
     - No
     - No
     - No

For ``APyFixed``, ``abs(x)`` adds one integer bit so the magnitude of the
most negative value fits. For ``APyFloat``, it clears the sign bit without
changing the format. The Boolean property ``x.is_zero`` accepts either sign
of zero. For complex values, both components must be zero.

Use ``x * x`` for a square. A fixed-point shift moves the binary point
without changing the stored bits. Real values promote to complex with a
zero imaginary part in the same family. Fixed and floating point cannot
mix in one arithmetic operation or merge at a branch.

**Format versus data:** ``x.exp_bits`` is known at compile time, but the
compiler cannot read a floating-point value's ``sign``, ``exp`` or ``man``
fields. It also does not implement ``is_nan``, ``is_finite``, ``next_up()``,
``next_down()`` or fixed-point bit counts such as ``leading_zeros``.

For real and complex **fixed-point division**, replay raises
``ZeroDivisionError`` on a zero divisor. Hardware returns zero. Guard
the division explicitly if zero is a valid input. See :doc:`numerics`
for quotient widths, rounding and complex multiplication options.

Constructors and contexts
-------------------------

The compiler recognizes these forms with compile-time arguments:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Class
     - Constructor and class methods
   * - ``APyFixed``
     - ``APyFixed(...)``, ``from_float``
   * - ``APyCFixed``
     - ``APyCFixed(...)``, ``from_float``, ``from_number``, ``from_complex``
   * - ``APyFloat``
     - ``APyFloat(...)``, ``from_float``, ``from_number``, ``from_bits``,
       ``zero``, ``inf``, ``nan``
   * - ``APyCFloat``
     - ``APyCFloat(...)``, ``from_float``, ``from_number``, ``from_complex``,
       ``from_bits`` with a pair of component bit patterns
   * - All four corresponding array classes
     - Direct construction, ``from_float``, ``from_array``, ``zeros``, ``ones``.
       Also ``from_complex`` on complex arrays and ``APyFloatArray.from_bits``.

For real fixed-point constants use ``APyFixed.from_float``, not
``APyFixed.from_number`` or ``APyFixed.from_str``. Floating-point infinity
and NaN constants work in replay, but not in Algorithmic C or the C
floating-point exporters.

For ``APyFixedArray.from_array(coeff, 4, 12)``, define ``coeff`` outside
the kernel as a NumPy array, ``array.array`` or ``memoryview``. The compiler
converts the captured data at compile time. The resulting local array is
writable. Use an APyTypes array port for data that changes at runtime.

A bounded runtime integer can supply the data argument of ``APyFixed(...)``
(raw bits), ``APyFixed.from_float``, ``APyFloat.from_float`` or
``APyFloat.from_number`` (numeric value). It cannot set a width, bias or
array shape. Use ``compile(..., static={...})`` for integer parameters
that determine formats.

Construct contexts directly in a ``with`` statement. Saved contexts,
``with ... as ...`` bindings and stochastic rounding are not supported.

* ``APyFixedCastContext`` sets fixed-point cast quantization and overflow.
* ``APyFloatQuantizationContext`` sets floating-point arithmetic and cast
  rounding. Explicit cast arguments override the active context.
* ``APyFixedAccumulatorContext`` and ``APyFloatAccumulatorContext`` control
  array products and convolution, not explicit scalar accumulation loops.

Arrays and reductions
---------------------

These rules apply to ``APyFixedArray``, ``APyCFixedArray``, ``APyFloatArray``
and ``APyCFloatArray``. Shapes must be static and nonempty. See
:doc:`arrays` for examples of memory ports, slicing and accumulation.

.. list-table::
   :header-rows: 1
   :widths: 24 42 34

   * - Task
     - Supported
     - Not yet supported
   * - Create or copy
     - ``apytypes.zeros``, ``ones``, ``zeros_like``, ``ones_like``,
       ``from_array`` on captured data, ``x.copy()`` and captured read-only arrays
     - ``eye``, ``identity``, ``full``, ``arange``, ``to_numpy()``
   * - Read and write
     - ``x[i, j]``, negative indices, fixed-length slices, one ellipsis,
       slice assignment with matching word format
     - Unproven bounds, runtime slice lengths, masks, selecting array
       references at runtime
   * - Inspect and reshape
     - ``len(x)``, ``x.shape``, ``x.ndim``, ``x.reshape(...)`` with at most
       one inferred dimension, ``x.broadcast_to(...)``
     - ``flatten()``, ``ravel()``, ``squeeze()``, ``swapaxes()``
   * - Elementwise expressions
     - Unary signs, ``abs(x)`` on real arrays, ``+``, ``-``, ``*``, ``/``, casts,
       fixed-point shifts and broadcasting
     - Elementwise comparison masks (including ``x.is_zero``) and whole-array
       ``x += y``
   * - Complex components and transpose
     - Complex arrays: ``.conj()``, ``.T``,
       ``.H``, ``.transpose()``, ``.hermitian_transpose()``
     - Explicit axis permutations and real-array transpose
   * - Reduce
     - ``x.sum()`` or ``x.sum(axis=...)`` with distinct, static,
       nonnegative axes
     - ``prod()``, ``min()``, ``max()``, cumulative and NaN-aware reductions
   * - Multiply and convolve
     - ``x @ y`` for vectors and matrices, ``x.convolve(h)`` or
       ``apytypes.convolve(x, h)`` for vectors in ``full``, ``same`` or
       ``valid`` mode
     - Batched matrix multiplication, ``outer`` and multidimensional
       convolution

For ``@`` and convolution, both arrays must belong to the same numeric
family. A complex dot product does not conjugate either input implicitly:
write ``x @ y.conj()`` when you need the conjugate of ``y``.

Python statements inside a kernel
---------------------------------

* **Assignments and returns:** Local assignments, initialized annotations,
  unpacking, scalar updates such as ``acc += x``, array stores, early
  returns and nested tuple results work. A kernel that writes an array
  port can omit the return. Use ``x = x << 1`` rather than ``x <<= 1``.
* **Branches:** Use ``if``, ``elif``, ``else``, conditional expressions,
  chained comparisons and short-circuit ``and``, ``or``, ``not``. Compare
  numeric values explicitly. ``match`` supports literals, captures,
  wildcards, alternatives, guards and static sequences, not class or
  mapping patterns.
* **Loops:** Use bounded ``for`` and ``while`` loops, ``range``, ``hls.range``,
  array iteration, ``enumerate``, ``zip``, ``reversed`` on ranges and tuples,
  ``break``, ``continue`` and loop
  ``else``. A range step must be static and nonzero. Use
  :func:`~apytypes_hls.max_iterations` when the compiler cannot prove a
  ``while`` bound. Unbounded loops are not supported.
* **Integer operands:** Bounded indices support ``//``, ``%``, bitwise
  operations and constant shifts in addition to ``+``, ``-`` and ``*``.
  These integer rules do not extend to APyTypes scalars.
* **Calls:** Direct calls to source-visible Python helpers are inlined.
  Recursion, indirect dispatch, arbitrary library calls, comprehensions,
  exception handling and I/O are not supported.

.. _support-backends:

Hardware backend differences
----------------------------

All five hardware targets export real and complex fixed-point arithmetic,
including division. The table describes this project's exporters, not
everything the underlying HLS tools can synthesize.

.. list-table::
   :header-rows: 1
   :widths: 20 38 42

   * - Target
     - Fixed point and complex layout
     - Real and complex floating point
   * - :doc:`Vitis <vitis>`
     - ``ap_fixed``; ``std::complex`` storage or split ports.
       Supports ``hls.partition`` and ``hls.interface``.
     - ``ap_float`` requires ``allow_flush_to_zero=True``, standard bias,
       4–16 exponent bits, 4–64 significand bits including the hidden bit,
       and ties-to-even rounding.
   * - :doc:`Catapult <auto_examples/catapult>` / Algorithmic C
     - ``ac_fixed``; ``ac_complex`` or split ports.
     - :ref:`ac_float <ac-float>` allows mixed precision with standard bias.
       Use finite normal values or zero and nonzero divisors. Signed zero,
       overflow and underflow differ from APyTypes.
   * - :doc:`Bambu <auto_examples/bambu>`
     - ``ac_fixed`` by default or portable C99; split complex ports.
     - TrueFloat: one format up to 64 bits and one rounding mode
       (ties-to-even or toward zero). Use the generated launcher.
   * - :doc:`Dynamatic <auto_examples/dynamatic>`
     - ``_BitInt`` through 32 bits, then portable C99; split complex ports.
     - One format throughout: binary32 or binary64, ties to even.
   * - :doc:`Google XLS <auto_examples/xls>`
     - Exact-width bits. Real component in the low bits. Arrays are
       packed, branches become selects and loops are fully expanded.
     - Not supported.

**Complex floating point.** Vitis uses ``std::complex<ap_float<...>>``;
Catapult and Algorithmic C use ``ac_complex<ac_float<...>>``. Both can
also split the ports. Bambu and Dynamatic always split them. Each real
operation follows the target's floating-point rules. See
:ref:`complex-floating-point` for rounding and division details.

**Fixed-point casts.** All targets support ``WRAP`` and ``SAT`` with
``TO_NEG``, ``TO_ZERO``, ``TIES_NEG``, ``TIES_POS``, ``TIES_ZERO``,
``TIES_AWAY`` and ``TIES_EVEN``, including their APyTypes aliases.
All except Vitis also support ``TIES_ODD``. Only the integer C and XLS
paths support ``TO_POS`` and ``TO_AWAY``; Bambu switches to C99 for those
modes. Check :doc:`portable` for saturation and width limits.

**Widths and memory.** The 64-bit C99 limit applies to every fixed-point
intermediate, not just ports. A cast after an oversized product or
division cannot make it fit. C and C++ also require integer indices to
fit in signed 64 bits. Only Vitis accepts explicit memory directives;
omit them to export the same kernel to other hardware targets.

Check a kernel before synthesis
-------------------------------

The :doc:`filter example <getting-started>` has one fixed-point cast.
With ties-to-odd rounding it compiles, but only some targets can export
it. Run this from the ``examples`` directory:

.. doctest::

   >>> import apytypes_hls as hls
   >>> from apytypes import QuantizationMode
   >>> from filter_step import filter_step
   >>> fmt = hls.FixedFormat(3, 5)
   >>> k = hls.compile(filter_step, inputs={"x": fmt, "a": fmt, "b": fmt},
   ...                 quantization=QuantizationMode.TIES_ODD)
   >>> for target in ("vitis", "catapult", "bambu", "dynamatic", "xls"):
   ...     try:
   ...         source = k.export_xls() if target == "xls" else k.export_cpp(target)
   ...     except hls.CompileError:
   ...         print(target, "unsupported")
   ...     else:
   ...         print(target, "exported")
   vitis unsupported
   catapult exported
   bambu exported
   dynamatic exported
   xls exported

To find the failing statement, inspect the :class:`~apytypes_hls.CompileError`
message. It includes a source location when available. Hardware restrictions
also apply to runtime branches that a particular test input does not take.
