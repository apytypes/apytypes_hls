Formats, casts and rounding
===========================

What the compiler accepts
-------------------------

Write a straight-line function with named scalar inputs and a single
APyTypes scalar result. Local assignments, unary signs, ``+``, ``-``,
``*``, ``/`` and ``.cast()`` work for both numeric families. Python
numbers in binary expressions convert to the other operand's format first.
Two APyTypes operands can have different widths, but cannot mix fixed and
floating point in one operation.

Cast arguments and shift distances must be known at compile time. For
example, ``x.cast(frac_bits=x.frac_bits - 1)`` uses format information,
whereas a shift by another scalar input depends on runtime data.
Branches, loops, arbitrary helper calls, arrays and stochastic rounding
are not supported. A :class:`~apytypes_hls.CompileError` identifies the
offending source location when available.

Fixed point: match the caller's cast policy
-------------------------------------------

For ``fixed<I,F>``, one step is ``2**-F``. A left shift by one changes
the format to ``fixed<I+1,F-1>`` without changing the stored bits. A
cast, by contrast, may discard fractional bits or overflow.

The compiler resolves :class:`~apytypes.QuantizationMode` and
:class:`~apytypes.OverflowMode` **independently**, in order of precedence:

1. An explicit argument to ``.cast()``.
2. The innermost inline :class:`~apytypes.APyFixedCastContext` in the
   function that specifies that setting.
3. The corresponding keyword to ``hls.compile``, defaulting to ``TRN``
   (round toward negative infinity) and ``WRAP`` (wrap on overflow).

APyTypes 0.5.1 has no public getters for the surrounding fixed-point
cast policy. If the caller uses a non-default context, pass the same
settings to the compiler. Construct contexts directly in the ``with``
statement; the compiler does not support saved context objects.

For example, the filter below computes 5.25, outside the range of
``fixed<3,5>``. Wrapping gives -2.75, while saturation gives the largest
representable value, 3.96875. Run this from the ``examples`` directory:

.. doctest::

   >>> import apytypes_hls as hls
   >>> from apytypes import APyFixedCastContext, OverflowMode
   >>> from filter_step import filter_step
   >>> fmt = hls.FixedFormat(3, 5)
   >>> data = {"x": fmt.from_float(3.5), "a": fmt.from_float(1.5),
   ...         "b": fmt.from_float(0)}
   >>> wrapped = hls.compile(filter_step, inputs=data)
   >>> with APyFixedCastContext(overflow=OverflowMode.SAT):
   ...     saturated = hls.compile(filter_step, inputs=data, overflow=OverflowMode.SAT)
   ...     reference = filter_step(**data)
   >>> float(wrapped.evaluate(**data)), float(saturated.evaluate(**data))
   (-2.75, 3.96875)
   >>> saturated.evaluate(**data).is_identical(reference)
   True

Floating point: inspect each rounding step
------------------------------------------

In ``float<E,M,B>``, *E* and *M* are the stored exponent and mantissa
widths. The sign takes one more bit. The bias *B* defaults to
``2**(E - 1) - 1``. To change formats, use ``.cast()`` or the helpers
``cast_to_half``, ``cast_to_bfloat16``, ``cast_to_single`` and
``cast_to_double``.

Unlike the fixed-point settings, the active floating-point rounding mode
is captured at compilation unless you pass ``float_quantization=``.
An inline :class:`~apytypes.APyFloatQuantizationContext` changes it locally, and an
explicit cast mode wins for that cast. Replay uses the recorded modes.
Literal conversion and ``APyFloat.from_float`` use ties-to-even;
``APyFloat.from_bits`` preserves the supplied bit pattern.

Consider :download:`mixed_precision.py <../examples/mixed_precision.py>`:

.. literalinclude:: ../examples/mixed_precision.py
   :pyobject: multiply_add

.. doctest:: floating

   >>> import apytypes_hls as hls
   >>> from apytypes import QuantizationMode
   >>> from mixed_precision import multiply_add
   >>> half, bf16 = hls.FloatFormat(5, 10), hls.FloatFormat(8, 7)
   >>> data = {"u": half.from_float(1 + 2**-6), "v": half.from_float(1 - 2**-6),
   ...         "c": bf16.from_float(-1)}
   >>> for mode in (QuantizationMode.TIES_EVEN, QuantizationMode.TO_ZERO):
   ...     kernel = hls.compile(multiply_add, inputs=data, float_quantization=mode)
   ...     print(mode.name, float(kernel.evaluate(**data)))
   TIES_EVEN 0.0
   TO_ZERO -0.00048828125
   >>> [str(op.result.format) for op in kernel.operations]
   ['float<5,10,15>', 'float<8,10,127>']

The exact product is ``1 - 2**-12``, halfway between two binary16 values.
Ties-to-even rounds it to 1; rounding toward zero selects ``1 - 2**-11``.
The addition uses a wider, 19-bit format, but it cannot recover bits
already lost in the product. A fused multiply-add would instead give
``-2**-12``.
