MLIR and the APy dialect
========================

Use :meth:`~apytypes_hls.Kernel.to_mlir` to build a verified xDSL module,
or :meth:`~apytypes_hls.Kernel.export_mlir` to get its assembly. Both use
the same lowering. xDSL is installed with the package; neither operation
requires an LLVM installation.

Inspect and replay a filter
---------------------------

.. literalinclude:: ../examples/filter_step.py
   :language: python
   :pyobject: filter_step

.. doctest::

   >>> import apytypes_hls as hls
   >>> from apytypes_hls.mlir import interpret, parse_module
   >>> from filter_step import filter_step
   >>> xfmt, afmt = hls.FixedFormat(3, 5), hls.FixedFormat(2, 4)
   >>> k = hls.compile(filter_step, inputs={"x": xfmt, "a": afmt, "b": xfmt})
   >>> module = k.to_mlir()
   >>> [op.name for op in module.walk() if op.name.startswith("apy.")]
   ['apy.mul', 'apy.add', 'apy.cast']
   >>> text = k.export_mlir()
   >>> print(next(line.strip() for line in text.splitlines() if '"apy.mul"' in line))
   %0 = "apy.mul"(%x, %a) : (!apy.fixed<3, 5>, !apy.fixed<2, 4>) -> !apy.fixed<5, 9>
   >>> parsed = parse_module(text)
   >>> args = xfmt.from_float(1.25), afmt.from_float(0.5), xfmt.from_float(0.25)
   >>> result, = interpret(parsed, *args)
   >>> result.is_identical(filter_step(*args))
   True
   >>> result.to_bits()
   28

:func:`~apytypes_hls.mlir.parse_module` loads the registered dialects and
verifies the module, including the fixed-point result formats, cast modes
and memory accesses. :func:`~apytypes_hls.mlir.interpret` executes the parsed
program using xDSL control flow and APyTypes arithmetic. Supply arguments in
signature order, respecting the original formats and bounds. Results are
always a tuple, with nested results flattened from left to right. A function
that only writes buffers returns an empty tuple.

Representation
--------------

* ``!apy.fixed<I, F>`` stores signed integer and fractional widths.
  ``!apy.float<E, M, B>`` records exponent width, mantissa width and bias.
  Constants carry raw bits in an integer attribute of the exact width;
  a negative printed integer denotes its two's-complement bit pattern.
  Casts and rounded operations carry the recorded numerical policies.
  For real values, ``apy.abs`` adds one fixed-point integer bit and
  ``apy.fabs`` preserves the floating-point format. The ``is_zero`` property
  lowers to equality with zero using ``apy.cmp`` on each component.
* ``!apy.cfixed<I, F>`` describes two signed fixed-point components. Constants
  pack the real component into the low bits. The typed arithmetic operations
  preserve complex words; ``apy.real``, ``apy.imag``, ``apy.complex`` and
  ``apy.conj`` project, construct and conjugate them. The interpreter accepts
  complex fixed-point scalars and arrays directly. To emit real-only MLIR,
  use ``k.lower_complex().export_mlir()``. A complex ``apy.div`` then becomes
  two real ``apy.div`` operations sharing a sum of squares. Their optional
  ``amount`` attribute specifies how many bits to shift the raw numerator
  before truncating toward zero. Without it, real division shifts by the
  full divisor width.
* ``!apy.cfloat<E, M, B>`` holds two floating-point components. It uses
  the same packing and projection operations as ``!apy.cfixed``. Floating
  arithmetic and casts keep their rounding modes. Lowering complex division
  before MLIR export produces scalar arithmetic and ``scf.if`` regions for
  the two divisor orientations.
* ``!apy.index<L, U>`` is a signed integer with inclusive bounds. Logical
  values use ``i1``. An ``apy.induction`` operation maps a zero-based loop
  counter to the original start and stride, including descending ranges.
* ``!apy.array<2, 3, !apy.fixed<4, 4>>`` is a reference to a 2-by-3 memory.
  Stores update the original buffer. Local copies and captured ROMs are
  explicit. Port attributes preserve interface and partition requests as
  metadata, not physical memory implementations.
* ``scf.if`` and ``scf.for`` preserve branch regions, bounded loops and
  loop-carried values. An early exit guards subsequent iterations, including
  stores. As for the other synthesis targets, the final replay-only check
  for a promised while-loop bound is not emitted.

Interoperability and limits
---------------------------

Use ``k.export_mlir(debug=True)`` to include source paths and positions.
For an xDSL pass, load ``apytypes_hls.mlir.APy`` alongside the builtin,
function, arithmetic and SCF dialects. Stock LLVM tools can read the generic
operation syntax using ``mlir-opt --allow-unregistered-dialect kernel.mlir``.
They do not verify APy-specific semantics without a dialect implementation.

This is a high-level representation. It does not yet convert APy operations
to standard arithmetic, schedule memories, or generate RTL from MLIR.
