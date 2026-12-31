Algorithmic C and C export limits
=================================

For generated source, launchers and tool setup, choose the
:doc:`Bambu <auto_examples/bambu>`, :doc:`Catapult <auto_examples/catapult>`
or :doc:`Dynamatic <auto_examples/dynamatic>` example.

Algorithmic C fixed point
-------------------------

For a fixed-point :class:`~apytypes_hls.Kernel`, :meth:`~apytypes_hls.Kernel.export_cpp`
defaults to the `Algorithmic C datatypes <https://github.com/hlslibs/ac_types>`_.
The ``"catapult"`` target adds a top-function pragma. Bambu uses an
output reference instead of returning the value by default.

Constant shifts copy the stored bits between types with different binary
points. Constants use raw slices, including for values wider than 64 bits.

The exporter supports unary signs, real ``abs(x)``, addition, subtraction,
multiplication, division, constant shifts and casts.
Use ``WRAP`` or ``SAT`` with ``TRN``, ``TRN_ZERO``,
``RND``, ``RND_ZERO``, ``RND_INF``, ``RND_MIN_INF``, ``RND_CONV`` or
``RND_CONV_ODD`` and their equivalent :class:`~apytypes.QuantizationMode` names.
For ``TO_POS`` or ``TO_AWAY``, Bambu falls back to portable C99; explicit
Algorithmic C and Catapult exports reject these modes. A saturating cast
that loses high bits during APyTypes alignment is rejected. Real division
uses widened signed ``ac_int`` slices to preserve the APyTypes quotient.

.. _ac-float:

Algorithmic C floating point
----------------------------

For a floating-point :class:`~apytypes_hls.Kernel`, select ``"catapult"``
for a marked top function or ``"ac_float"`` for the same C++ without
the pragma. Unlike the Bambu TrueFloat path, these targets allow a
different :class:`~apytypes_hls.FloatFormat` at each operation.

The `HLSLibs ac_float type <https://github.com/hlslibs/ac_types/blob/master/include/ac_float.h>`_
uses a signed fixed-point mantissa and signed exponent. For ``float<E,M,B>``
with standard bias, the exporter uses ``ac_float<M+2, 2, E, Q>``. The two
extra bits hold the sign and explicit leading bit.
Unary signs and real ``abs(x)`` are exact within the AC range. Addition,
subtraction, multiplication, division and casts support the eight
rounding modes listed above. Division widens
the numerator before computing the quotient to avoid premature truncation.

**Use numeric values, not raw bit patterns.** Construct AC inputs from
the values of the :class:`~apytypes.APyFloat` samples, not
:meth:`~apytypes.APyFloat.to_bits`.
For example, the AC equivalent of binary16 has a 12-bit mantissa and
a 5-bit exponent, not a 16-bit IEEE layout. Use finite normal operands
and intermediates or zero, with nonzero divisors. AC saturates on overflow,
has a different underflow range and does not distinguish the signs of zero.
The exporter rejects nonstandard biases, exponent widths below two,
unsupported rounding modes, and NaN, infinity and negative-zero constants.
Multiplication and division support up to 29 exponent bits because their
internal AC result needs an additional exponent bit.
It cannot check the range of runtime inputs or intermediate values.

Integer C ports and width limits
--------------------------------

For fixed point, Dynamatic uses Clang's ``unsigned _BitInt(W)`` if every
input and intermediate is at most 32 bits. Arithmetic sign-extends each
operand to the result width before operating. Casts use unsigned 32-bit
scratch values. Wider kernels use portable C99 up to 64 bits.

Use ``kernel.export_c("bambu")`` for the standalone C99 alternative to
Algorithmic C, or ``kernel.export_c("dynamatic", force_c99=True)`` to
avoid ``_BitInt``. Pass ``force_c99=True`` to ``export_project`` to make
the same choice for either tool. For both integer C paths, pass the raw value
from :meth:`~apytypes.APyFixed.to_bits` and decode the result with
``kernel.output.format.from_bits(raw)``.

In portable C99, widths up to 32 bits use a 32-bit port, larger widths use a 64-bit port.
Only the low bits corresponding to the APyTypes format are significant.

The C99 limit applies to every input and intermediate, not just the
return type. For example, multiplying two 40-bit values produces an
80-bit product, even if the next cast narrows it to eight bits. Inspect
``kernel.operations`` before export to find such products. Moving a cast
before the multiplication can change the numerical result.

The integer C backend supports constants, unary signs, real ``abs(x)``, addition,
subtraction, multiplication, division, constant shifts and casts.
Both ``WRAP`` and ``SAT`` support
``TO_NEG``, ``TO_ZERO``, ``TO_POS``, ``TO_AWAY``, ``TIES_NEG``, ``TIES_POS``,
``TIES_ZERO``, ``TIES_AWAY``, ``TIES_EVEN``, ``TIES_ODD`` and their fixed-point
aliases. For saturating casts that increase the fractional width, the
source width plus the added fractional bits must also fit in 64 bits.
APyTypes 0.5.1 can lose high bits before saturation beyond this limit.
Division uses unsigned magnitudes and restores the sign after truncation.
The full real quotient (sum of operand widths plus one) must fit in 64 bits.
For :doc:`complex division <numerics>` this limit applies to both widened
dividers, not just the final components.
Unsupported casts raise :class:`~apytypes_hls.CompileError`.

Floating-point projects
-----------------------

For :doc:`Bambu TrueFloat <auto_examples/bambu>` and
:doc:`Dynamatic <auto_examples/dynamatic>`, use the **same**
:class:`~apytypes_hls.FloatFormat` for all inputs and intermediates.
The exporters reject mixed formats, format-changing casts and rounding
changes rather than silently widening an intermediate.

Both paths emit separate arithmetic statements and request no contraction.
Constants must be finite and exactly representable in the source type.
Host C simulation does not verify custom formats or the selected hardware
IP's treatment of subnormals, NaNs and rounding. Check the synthesized
design against :meth:`~apytypes_hls.Kernel.evaluate` for your application.

Verification
------------

Set ``AC_FIXED_INCLUDE`` and ``AC_FLOAT_INCLUDE`` to the HLSLibs ``include``
directory to enable Algorithmic C simulation with a C++14 compiler. Run
``python -m pytest tests/test_ac_fixed.py tests/test_ac_float.py tests/test_portable.py tests/test_float_c.py``.
The host tests use Clang for ``_BitInt`` and a C99 compiler for portable C.

The RTL workflow installs Bambu and builds Dynamatic in separate Linux jobs.
Each job independently synthesizes the mixed-width filter, a filter with
8-bit operands for both the multiply and the add, and a floating-point
multiply-add. The 8-bit filter casts the full product back to 8 bits before
addition. Each test checks for nonempty top-level Verilog (Bambu) or VHDL
(Dynamatic). To run just these checks locally after configuring the tools:

.. code-block:: console

   $ python -m pytest -v -rs tests/test_portable.py::test_rtl_generation

Locally, an unconfigured tool is skipped. CI requires the selected tool.
The Bambu and Dynamatic checks do not simulate RTL or measure timing.

The :doc:`Google XLS example <auto_examples/xls>` uses native IR rather
than C. Its CI job also runs the generated combinational Verilog against
APyTypes reference vectors. With ``opt_main``, ``codegen_main``, ``iverilog``
and ``vvp`` on your path, run:

.. code-block:: console

   $ python -m pytest -v -rs tests/test_portable.py::test_rtl_generation_xls
