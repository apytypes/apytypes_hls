Formats, casts and rounding
===========================

What the compiler accepts
-------------------------

Write a function with named scalar or :doc:`array <arrays>` inputs. Return an
:class:`~apytypes.APyFixed`, :class:`~apytypes.APyCFixed`,
:class:`~apytypes.APyFloat`, :class:`~apytypes.APyCFloat`, Boolean, integer,
array, or a nonempty tuple of such results. A kernel that writes an array
port can also omit the return statement.
Local assignments, unary signs, ``+``, ``-``,
``*``, ``/`` and ``.cast()`` work for both numeric families. Python
numbers in binary expressions convert to the other operand's format first.
Two APyTypes operands can have different widths, but cannot mix fixed and
floating point in one operation.

Cast arguments and shift distances must be known at compile time. For
example, ``x.cast(frac_bits=x.frac_bits - 1)`` uses format information,
whereas a shift by another scalar input depends on runtime data.
Stochastic rounding is not supported.
A :class:`~apytypes_hls.CompileError` identifies the
offending source location when available.

Real fixed-point division
-------------------------

For signed raw integers ``A`` and ``B``, the raw quotient of ``a / b`` is
``(A * 2**b.bits) / B`` truncated toward zero. All hardware exporters
widen before dividing. The result has ``a.int_bits + b.frac_bits + 1``
integer bits and ``a.frac_bits + b.int_bits`` fractional bits. The extra
sign bit accommodates the most negative numerator divided by a raw -1.
Cast modes apply to subsequent casts, not to the division itself.

Replay raises ``ZeroDivisionError`` for a zero divisor. Hardware cannot
raise Python exceptions and produces a zero quotient instead. To specify a
fallback for both, use an explicit guard such as
``return x if y.is_zero else (x / y).cast(x.int_bits, x.frac_bits)``.

Complex fixed point
-------------------

Use :class:`~apytypes_hls.ComplexFixedFormat` for one complex word and
``hls.ArrayFormat(hls.ComplexFixedFormat(3, 5), 32)`` for a 32-word vector.
The widths specify one component, as in :class:`~apytypes.APyCFixed`.
Inside the kernel, ``x.bits`` is the component width (8 here). The format's
``bits`` property counts total storage (16 per word).

Use ``.real``, ``.imag``, ``.conj()``, shifts, casts, addition, subtraction,
multiplication and division. Real fixed-point scalars promote with zero
imaginary part.
Complex scalars support equality and inequality, not ordering. Conjugation
widens both components to accommodate negating the most negative imaginary
value. Array negation widens too. In APyTypes 0.5.1 scalar negation keeps
the original width but can retain an extra internal bit for the minimum
value. Lowering preserves that bit in arithmetic expressions. Ports, array
stores and control-flow boundaries carry only the declared width. Widen
before negating if the positive magnitude must survive those boundaries.

For ``(a + bj) / (c + dj)``, the exporters compute ``ac + bd`` and
``bc - ad`` at full precision and divide both by the same ``c² + d²``.
They retain the carry from adding the squares even if both divisor
components are the most negative representable value. Each signed
numerator is shifted by the original divisor component width, not the
width of the sum of squares. Each quotient truncates toward zero and
has the same format as ``a / c``. A zero complex divisor raises
``ZeroDivisionError`` in replay and produces ``0 + 0j`` in hardware.

The three-product option also applies to the numerator, reducing the
total from six real multiplications to five. For input component widths
``A`` and ``B``, a direct division needs ``A + 2*B + 2`` bits for each
widened real divider. For example, two 16-bit components per operand
require 50-bit dividers and give 33-bit result components.

Complex arrays support indexing, slices, broadcasting, stores, sums, matrix
products and convolution. Use ``x.T`` for transpose and ``x.H`` for conjugate
transpose. The dot product ``x @ y`` does not implicitly conjugate either
operand. The :doc:`fixed accumulator rules <arrays>` apply to each component.

Choose the port representation when exporting:

* ``export_cpp(complex_layout="auto")`` uses native complex storage for
  Algorithmic C, Catapult and Vitis. Use ``"native"`` to require this layout
  or ``"split"`` for separate real and imaginary ports. Vitis partition and
  interface directives follow both split memories.
* Bambu and Dynamatic use split ports. A complex input ``x`` becomes
  ``x_re``, ``x_im`` in that order. Complex results become pairs of output
  parameters. Inspect ``k.lower_complex().inputs`` for the names if a suffix
  collides with another parameter.
* XLS packs the real component in the low bits of each word, the imaginary
  component in the high bits and array element zero in the low word.
  :doc:`MLIR <mlir>` retains the complex type.

:meth:`~apytypes_hls.Kernel.lower_complex` returns a real-only kernel with
split ports. Pass the original samples' real and imaginary components
separately to replay it. Its default four-product implementation and the
optional ``multiplication="3m"`` implementation preserve the same result
format. The three-product version uses wider intermediates, which can
exceed a target's word limit even when the four-product version fits.

.. _complex-floating-point:

Complex floating point
----------------------

Use :class:`~apytypes_hls.ComplexFloatFormat` for an :class:`~apytypes.APyCFloat`
word. Both components share the exponent width, stored mantissa width and
bias. For example, each word in this vector stores two binary16 values:

.. doctest::

   >>> import apytypes_hls as hls
   >>> fmt = hls.ComplexFloatFormat(5, 10)
   >>> vector = hls.ArrayFormat(fmt, 32)
   >>> x = fmt.from_float(1 + 2j)
   >>> x.bits, fmt.bits, fmt.bias
   (16, 32, 15)
   >>> fmt.from_bits(x.to_bits()).is_identical(x)
   True

``from_bits`` accepts a pair of component encodings in real, imaginary
order or a packed integer with the real part in the low bits.
Use ``x.real``, ``x.imag``, ``x.conj()``, signs, arithmetic, ``.cast()``,
``==`` and ``!=`` on complex scalars. Real floating-point operands promote
with a zero imaginary component. For an :class:`~apytypes.APyCFloatArray`,
use ``x[i].real`` or ``x[i].imag`` to read a component. As with complex
fixed point, ``x.H`` conjugates and transposes, while ``x @ y`` does not
conjugate either operand.

The compiler records the floating-point rounding mode for each operation.
For ``(a + bj) * (c + dj)``, it rounds ``ac``, ``bd``, ``ad`` and ``bc``
separately before rounding the subtraction and addition. The fixed-point
``multiplication="3m"`` option would change these rounding steps and is
therefore unavailable. For division, the compiler divides the smaller
divisor component in magnitude by the larger and uses that ratio to
scale both quotients. This avoids squaring the divisor components.
A zero divisor follows APyTypes floating-point behavior in replay, not
the fixed-point zero fallback.

Catapult and Vitis can keep native complex ports or split them with
``complex_layout="split"``. Arithmetic uses real floating-point operations
in either layout. Bambu and Dynamatic always split the ports. XLS does
not support floating point. Check :ref:`support-backends` for each
target's restrictions on formats, rounding and exceptional values.

Calling Python helpers
----------------------

Call a Python function directly; no decorator is required. The compiler
inlines helpers with readable source, including nested definitions. It
binds positional and keyword arguments, applies defaults and specializes
each call independently. A literal or static argument can therefore set
a cast width. A runtime integer port cannot.

.. code-block:: python

   def resize(x, width=4):
       return x.cast(width, 2)

   def two_widths(x):
       return resize(x), resize(x, width=6)

The helper has its own locals. Its returns, including early tuple returns,
continue at the call site. Arithmetic inherits the caller's active cast
and quantization settings. Source locations point into the helper body.
The compiler does not execute the helper. Recursion, indirect dispatch,
variadic arguments and mutation of external state are not supported.

Integer ports and static parameters
-----------------------------------

Use :class:`~apytypes_hls.IndexFormat` with inclusive lower and upper
bounds, or the type ``int`` for a signed 32-bit input. Supply a Python
integer at replay, not a Boolean or a raw bit pattern. The compiler
infers integer result bounds and does not wrap at the input width.

.. code-block:: python

   FRAC = 4

   def offset(x, n, width):
       return (x + n).cast(int_bits=width, frac_bits=FRAC)

   fmt = hls.FixedFormat(6, 4)
   kernel = hls.compile(offset, inputs={"x": fmt, "n": hls.IndexFormat(-4, 3)},
                        static={"width": 5})
   result = kernel.evaluate(x=fmt.from_float(1.5), n=-2)

Only ``x`` and ``n`` are ports. The compiler binds ``width`` and reads the
module constant ``FRAC`` when compiling. Recompile to change either one.
Use ``static`` for integer parameters rather than putting an integer sample
in ``inputs``. A runtime integer cannot set a cast width. To select between
several fixed casts at runtime, branch on the integer and let the results
widen at the join.

Branches and bounded loops
--------------------------

Pass ``bool``, :class:`~apytypes_hls.BoolFormat` instances or Boolean samples
for one-bit logical ports. A sample of ``False`` does not fix that input to
false. Replay requires actual Python Booleans, not integers 0 and 1.
Boolean results are returned as ``bool`` in Python, C and C++.

Use comparisons (``<``, ``<=``, ``>``, ``>=``, ``==`` or ``!=``) individually or
in chains. In ``lo <= x + y < hi`` the sum is computed only once. Chains
and the logical operators ``and`` and ``or`` skip later operands once the
result is known. For example, ``x != 0 and 1 / x > 0`` avoids dividing
by zero. Backend restrictions still apply to operations in guarded code.

Use ``and``, ``or`` and ``not`` only with Booleans or comparison results.
Numeric scalars require an explicit comparison: even a zero-valued
``APyFixed`` is truthy in APyTypes 0.5.1. Boolean and numeric results
cannot merge at a branch.

Static conditions such as
``x.bits > 8`` select a path at compile time. Scalar comparisons retain both
paths; replay and generated code execute only the chosen one. Unlike
arithmetic operands, comparison thresholds must not be rounded to the
input format. A wider constant can affect backend width limits.

Both paths must define each local used after the branch, possibly by
keeping its previous value. For each merged local, conditional expression
or pair of returns, the compiler inserts widening casts at the **ends**
of the paths. Arithmetic inside each path retains its own precision.

* Fixed point takes the larger integer and fractional widths independently.
  For example, ``fixed<4,0>`` and ``fixed<1,3>`` join at ``fixed<4,3>``.
* Floating point takes the larger mantissa width and a common exponent
  range. With standard biases this takes the larger exponent width.
  With custom biases the larger bias covers the lower end; extra exponent
  bits are added if needed to cover the upper end.
* Fixed and floating point cannot join. A Python numeric literal opposite
  an APyTypes scalar is represented exactly before the join.

For example, negation adds one fixed-point integer bit. The compiler
widens the positive path to match, so even the most negative input has
a representable magnitude:

.. code-block:: python

   def magnitude(x):
       if x < 0:
           return -x
       return x

The selected number is preserved, but its format can differ from the
one Python returns on that path. Later operations use the common format,
which can affect their precision and rounding. To compare raw bits with
Python, use the same explicit casts in the reference at each join.

Use ``for i in range(start, stop, step)`` with integer endpoints and a nonzero
static step. Python's one- and two-argument forms also work. When loop-carried
formats stay the same, the compiler can keep the index in a single loop:

.. code-block:: python

   def ramp(x):  # x has format FixedFormat(16, 8)
       for i in range(1024):
           x = (x + (2 * i - 1)).cast(16, 8)
       return x

The IR represents ``i`` as :class:`~apytypes_hls.IndexFormat` with inclusive
bounds 0 through 1023. Integer addition, subtraction, multiplication,
floor division, remainder, bitwise operations and constant shifts use
Python integer semantics. In arithmetic with an APyTypes scalar, the index
converts to that scalar's format first. Comparisons use the full integer
instead. C and C++ use signed ``long long`` carriers and require integer
ports and intermediates to fit in signed 64 bits. XLS uses the inferred
two's-complement width and expands loops when emitting XLS IR. Replay
checks the declared input bounds; hardware callers must respect them.

Loop-carried formats
~~~~~~~~~~~~~~~~~~~~

For a simple fixed-point accumulator such as ``acc += x``, with invariant
``x`` and at most N positive updates, the feedback format uses the larger
fractional width and the larger integer width plus N. This is the format
obtained by applying APyTypes addition N times, not a smaller estimate
based on the magnitude of the sum. A shorter runtime loop still returns
the common format. Conversions into and out of the feedback register are
exact. To round or wrap after each step, write an explicit cast in the loop.

For integer counters the compiler bounds the initial value plus the
possible increments. When formats stabilize after initial iterations,
those iterations can run separately at their original precision. The
remaining iterations share a loop body. If a width keeps changing, or
an index determines a cast width or shift distance, the compiler can
still specialize individual iterations.

To group iterations, use :func:`apytypes_hls.range` with a positive integer
``unroll``. For example, ``hls.range(7, unroll=3)`` runs seven iterations in
Python. For a stable loop the compiler repeats three copies of the body
twice and emits the final iteration separately. It does not reassociate
the arithmetic. :meth:`~apytypes_hls.Kernel.operation_counts` counts those
four copies, not seven executions.

Structured bindings and iterators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Tuple assignment evaluates the entire right-hand side before rebinding
names. For example, ``x, y = y, x`` swaps two values. Nest tuple or list
targets, use a single starred target per level, or index a tuple with
a static integer. Lists here are fixed sequences, not mutable memories.
When tuples meet at a branch, their shapes must agree. Each pair of
corresponding elements widens independently.

.. doctest::

   >>> import apytypes_hls as hls
   >>> def find(x, y, wanted):
   ...     for i, (a, b) in enumerate(zip((x, y), reversed((x, y))), start=1):
   ...         match a, b:
   ...             case (0, _) | (_, 0):
   ...                 continue
   ...             case (value, other) if value == wanted:
   ...                 return i, (value, other)
   ...     return 0, (x, y)
   >>> kernel = hls.compile(find, inputs={"x": int, "y": int, "wanted": int})
   >>> kernel.evaluate(x=3, y=5, wanted=5)
   (2, (5, 3))

``match`` evaluates the subject once. Cases run in order; a guard runs
only after its pattern matches. The first successful case wins. Supported
patterns include numeric and Boolean literals, captures, ``_``, ``as``,
alternatives (``|``) and nested sequences with an optional starred capture.
Class and mapping patterns are not supported.

Use ``enumerate`` with an optional integer start, ``zip`` with any number
of bounded inputs, and ``reversed`` on a range or fixed sequence. As in
Python, ``reversed`` cannot consume a ``zip`` or ``enumerate`` iterator.
``zip`` stops at the shortest input; ``strict=True`` requires provably equal
lengths. Nontrivial unroll factors in a zip must agree. Range-based loops
can retain an induction variable. Fixed sequences specialize each iteration
so elements can have different formats. You can also unpack an iterator
directly into targets when its length is static.

Replay preserves nested tuple results. :attr:`~apytypes_hls.Kernel.outputs`
lists the leaves from left to right. For tuple results, generated
functions return ``void`` and append one output parameter per leaf
(C pointers or C++ references for scalars, arrays for memories). XLS concatenates the raw bits with the
first leaf in the most significant bits. Scalar return conventions are
unchanged.

Runtime loop bounds
~~~~~~~~~~~~~~~~~~~

For ``range`` and ``hls.range``, the compiler infers a maximum trip count
from the inclusive integer intervals of the start and stop. A positive
step uses the smallest start and largest stop; a negative step uses the
opposite endpoints. For example, ``range(1, n, 2)`` with
``IndexFormat(0, 10)`` needs at most five iterations. The actual iteration
count still depends on ``n``. An integer port declared as plain ``int`` is
not itself a loop budget: use explicit bounds or a cap.

An explicit ``hls.range`` with static ``max_tripcount``
caps the number of iterations, not the stop value.
Python and hardware both take the first few elements of the original
range, up to that cap. Bounds are evaluated once on entry. The step must
be a nonzero static integer and can be negative.

.. code-block:: python

   def ramp_until(x, n):
       for i in hls.range(n, max_tripcount=64, unroll=3):
           x = (x + i).cast(8, 4)
       return x

For ``while``, the compiler looks for an integer counter that advances
toward a loop-invariant limit on every continuing path. For example,
``while n > 0: n -= 2`` with ``IndexFormat(0, 9)`` needs at most five
iterations. A zero or wrong-sign increment, a moving limit or a
``continue`` that can bypass the update may prevent this proof.
When no bound can be proven, wrap exactly one ``while`` loop in
:func:`~apytypes_hls.max_iterations`. A zero-trip loop leaves
existing bindings unchanged. Initialize any locals needed after the loop
before entering it.

.. code-block:: python

   def countdown(n):
       with hls.max_iterations(64):
           while n > 0:
               n -= 1
       return n

   kernel = hls.compile(countdown, inputs={"n": hls.IndexFormat(0, 64)})

Unlike the range cap, this bound is a **promise** that the loop terminates
within that many iterations. The context does not interrupt ordinary
Python. Replay raises ``ValueError`` if another iteration would be needed.
Synthesized hardware executes at most the specified number of iterations;
it has no exception output. Only inputs satisfying the promise are valid.

Loop exits
~~~~~~~~~~

Use ``continue`` to skip the rest of one iteration, ``break`` to leave the
innermost loop, or ``return`` to leave the entire kernel. Assignments made
before a ``break`` or ``continue`` take effect. For example:

.. code-block:: python

   def advance(x, step):
       for i in hls.range(7, unroll=3):
           if x == 0:
               return x
           if i == 2:
               continue
           x = (x + step).cast(4, 4)
           if x >= 3:
               break
       else:
           return -x
       return x

Here a ``break`` keeps the updated ``x`` and skips the loop's ``else``.
The ``else`` runs on normal exhaustion, including an empty range.
As with conditional returns, all reachable results widen to a common
format. The return paths must cover every possible input.

The trip count is an upper bound. An exit in the middle of a group
skips the remaining lanes and any tail iterations, except that
``continue`` resumes at the next lane. C and C++ check the stop flag
after writing the group's results. Combinational XLS instead selects
the first exiting iteration's results over all later ones.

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
Literal conversion and :meth:`~apytypes.APyFloat.from_float` use ties-to-even;
:meth:`~apytypes.APyFloat.from_bits` preserves the supplied bit pattern.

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
