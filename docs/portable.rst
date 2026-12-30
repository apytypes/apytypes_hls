Export for Bambu, Catapult or Dynamatic
=======================================

Algorithmic C fixed point
-------------------------

For a fixed-point :class:`~apytypes_hls.Kernel`, :meth:`~apytypes_hls.Kernel.export_cpp`
defaults to the `Algorithmic C datatypes <https://github.com/hlslibs/ac_types>`_.
Start in the ``examples`` directory:

.. doctest::

   >>> import apytypes_hls as hls
   >>> from filter_step import filter_step
   >>> signal, gain = hls.FixedFormat(3, 5), hls.FixedFormat(2, 4)
   >>> kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})
   >>> print(kernel.export_cpp(), end="")
   #include <ac_fixed.h>
   <BLANKLINE>
   ac_fixed<8, 3, true> filter_step(ac_fixed<8, 3, true> x, ac_fixed<6, 2, true> a, ac_fixed<8, 3, true> b) {
       ac_fixed<14, 5, true> v0 = x * a;
       ac_fixed<15, 6, true> v1 = v0 + b;
       ac_fixed<8, 3, true> v2 = ac_fixed<8, 3, true, AC_TRN, AC_WRAP>(v1);
       return v2;
   }
   >>> "#pragma hls_design top" in kernel.export_cpp("catapult")
   True

The arguments are total width, integer width and signedness. The 14-bit
product and 15-bit sum are exact. Only the cast to eight bits applies
quantization and overflow. Constant shifts copy the stored bits between
types with different binary points. Constants use raw slices, including
for values wider than 64 bits.

The exporter supports unary signs, addition, subtraction, multiplication,
constant shifts and casts. Use ``WRAP`` or ``SAT`` with ``TRN``, ``TRN_ZERO``,
``RND``, ``RND_ZERO``, ``RND_INF``, ``RND_MIN_INF``, ``RND_CONV`` or
``RND_CONV_ODD`` and their equivalent :class:`~apytypes.QuantizationMode` names.
For ``TO_POS`` or ``TO_AWAY``, Bambu falls back to portable C99; explicit
Algorithmic C and Catapult exports reject these modes. A saturating cast
that loses high bits during APyTypes alignment is rejected. Fixed-point
division is not supported.

Generate a project
------------------

For the source and a matching shell script, write the mapping returned
by :meth:`~apytypes_hls.Kernel.export_project` into a new directory:

.. code-block:: python

   from pathlib import Path

   import apytypes_hls as hls
   from filter_step import filter_step

   signal, gain = hls.FixedFormat(3, 5), hls.FixedFormat(2, 4)
   kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})
   target = "bambu"  # or "dynamatic"
   directory = Path(f"filter_step-{target}")
   directory.mkdir()
   for name, text in kernel.export_project(target).items():
       (directory / name).write_text(text, encoding="utf-8", newline="\n")

Alternatively, run ``python examples/open_source.py`` from the repository
root to generate both filter projects under ``build/hls`` and uniform
multiply-add examples in ``bambu-float`` and ``dynamatic-float``. Generating the files
does not require either tool. Run ``sh run.sh`` in the desired project
directory to generate RTL:

* For `Bambu <https://docs.bambuhls.eu/d8/da6/bambu_overview.html>`_,
  put ``bambu`` on your path. The default fixed-point project uses a
  ``.cpp`` file and Bambu's Algorithmic C headers. The script selects the
  top function with ``--top-fname``. On Ubuntu 24.04, install ``g++-multilib`` for the
  32-bit headers used by Bambu 2024.10's bundled compiler.
* For `Dynamatic <https://epfl-lap.github.io/dynamatic/UserGuide/CommandReference.html>`_,
  set ``DYNAMATIC_DIR`` to the absolute path of the built repository containing
  ``bin/dynamatic``. Use a project path without spaces. The script sets the
  source to the matching ``<function>.c`` file, then runs ``compile`` and
  ``write-hdl``. Use a separate directory per kernel because Dynamatic writes
  its results under ``out/`` beside the source.

Integer C ports and width limits
--------------------------------

For fixed point, Dynamatic uses Clang's ``unsigned _BitInt(W)`` if every
input and intermediate is at most 32 bits. Arithmetic sign-extends each
operand to the result width before operating. Casts use unsigned 32-bit
scratch values. Wider kernels use portable C99 up to 64 bits.

Use ``kernel.export_c("bambu")`` for the standalone C99 alternative to
Algorithmic C, or ``kernel.export_c("dynamatic", force_c99=True)`` to
avoid ``_BitInt``. Pass ``force_c99=True`` to ``export_project`` to make
the same choice for either tool. For both integer C paths, pass
``x.to_bits()`` and decode the result with ``kernel.output.format.from_bits(raw)``.

For the filter example, the integer C call ``filter_step(40, 8, 8)`` returns 28:
these are the raw bits of inputs 1.25, 0.5 and 0.25 and output 0.875.
In portable C99, widths up to 32 bits use a 32-bit port, larger widths use a 64-bit port.
Only the low bits corresponding to the APyTypes format are significant.

The C99 limit applies to every input and intermediate, not just the
return type. For example, multiplying two 40-bit values produces an
80-bit product, even if the next cast narrows it to eight bits. Inspect
``kernel.operations`` before export to find such products. Moving a cast
before the multiplication can change the numerical result.

The integer C backend supports constants, unary signs, addition, subtraction,
multiplication, constant shifts and casts. Both ``WRAP`` and ``SAT`` support
``TO_NEG``, ``TO_ZERO``, ``TO_POS``, ``TO_AWAY``, ``TIES_NEG``, ``TIES_POS``,
``TIES_ZERO``, ``TIES_AWAY``, ``TIES_EVEN``, ``TIES_ODD`` and their fixed-point
aliases. For saturating casts that increase the fractional width, the
source width plus the added fractional bits must also fit in 64 bits.
APyTypes 0.5.1 can lose high bits before saturation beyond this limit.
Division and unsupported casts raise :class:`~apytypes_hls.CompileError`.

Floating-point projects
-----------------------

Use the **same** :class:`~apytypes_hls.FloatFormat` for all inputs and
intermediates. The exporters reject mixed formats, format-changing casts
and rounding changes rather than silently widening an intermediate.

.. doctest::

   >>> from mixed_precision import multiply_add
   >>> def uniform(fmt):
   ...     return hls.compile(multiply_add, inputs=dict.fromkeys(("u", "v", "c"), fmt))
   >>> project = uniform(hls.FloatFormat(5, 10)).export_project("bambu")
   >>> print(project["run.sh"].splitlines()[-1])
   exec bambu multiply_add.c --top-fname=multiply_add '--fp-format=@*e5m10b-15nihs' --fp-format-interface --fp-subnormal
   >>> project = uniform(hls.FloatFormat(8, 23)).export_project("dynamatic")
   >>> "float multiply_add(float u, float v, float c)" in project["multiply_add.c"]
   True

* `Bambu TrueFloat <https://panda.deib.polimi.it/?page_id=916>`_ applies
  one format to the whole function and its ports. The example requests
  five exponent bits, ten fraction bits, bias 15, nearest-even rounding,
  IEEE exceptions, an implicit leading one and subnormals. Bambu adds the
  signed offset ``-15``. The exporter also accepts custom biases and
  ``TO_ZERO`` rounding. It requires at least two exponent bits, one stored
  fraction bit and at most 64 total bits. **Use the generated launcher**:
  the C source alone uses host ``float`` or ``double``, not TrueFloat.
* `Dynamatic floating-point units <https://epfl-lap.github.io/dynamatic/DeveloperGuide/Specs/FloatingPointUnits.html>`_
  use the tool's default IP generator. Export accepts standard binary32 or
  binary64 and ties-to-even rounding, not arbitrary exponent layouts.

Both paths emit separate arithmetic statements and request no contraction.
Constants must be finite and exactly representable in the source type.
Host C simulation does not verify custom formats or the selected hardware
IP's treatment of subnormals, NaNs and rounding. Check the synthesized
design against :meth:`~apytypes_hls.Kernel.evaluate` for your application.

Verification
------------

Set ``AC_FIXED_INCLUDE`` to the HLSLibs ``include`` directory to enable
Algorithmic C simulation with a C++14 compiler. Run
``python -m pytest tests/test_ac_fixed.py tests/test_portable.py tests/test_float_c.py``.
The host tests use Clang for ``_BitInt`` and a C99 compiler for portable C.

The RTL workflow installs Bambu and builds Dynamatic in separate Linux jobs.
Each job runs the filter and floating-point multiply-add launchers and checks for
nonempty top-level Verilog (Bambu) or VHDL (Dynamatic). To run just these
checks locally after configuring the tools as above:

.. code-block:: console

   $ python -m pytest -v -rs tests/test_portable.py::test_rtl_generation

Locally, an unconfigured tool is skipped. CI requires the selected tool.
These checks do not simulate RTL or measure timing.
