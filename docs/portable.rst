Export C for Bambu or Dynamatic
===============================

Choose this backend for a standalone C99 function that uses standard
integer types instead of the Vitis ``ap_fixed`` library. The ports carry
raw two's-complement bits in ``uint32_t`` or ``uint64_t``. For example,
pass ``x.to_bits()`` for a fixed-point input and interpret the returned
integer with ``kernel.output.format.from_bits(raw)``.

Generate a project
------------------

Start Python in the ``examples`` directory. For just the C source, use
``kernel.export_c(target)``. To include a shell script that invokes the
selected tool, write the mapping returned by ``export_project`` into a
new directory:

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
root to generate both projects under ``build/hls``. Generating the files
does not require either tool. Run ``sh run.sh`` in the desired project
directory to generate RTL:

* For `Bambu <https://docs.bambuhls.eu/d8/da6/bambu_overview.html>`_,
  put ``bambu`` on your path. The script selects the top function with
  ``--top-fname``. On Ubuntu 24.04, install ``gcc-multilib`` for the
  32-bit headers used by Bambu 2024.10's bundled compiler.
* For `Dynamatic <https://epfl-lap.github.io/dynamatic/UserGuide/CommandReference.html>`_,
  set ``DYNAMATIC_DIR`` to the absolute path of the built repository containing
  ``bin/dynamatic``. Use a project path without spaces. The script sets the
  source to the matching ``<function>.c`` file, then runs ``compile`` and
  ``write-hdl``. Use a separate directory per kernel because Dynamatic writes
  its results under ``out/`` beside the source.

For the filter example, the C call ``filter_step(40, 8, 8)`` returns 28:
these are the raw bits of inputs 1.25, 0.5 and 0.25 and output 0.875.
Widths up to 32 bits use a 32-bit port, larger widths use a 64-bit port.
Only the low bits corresponding to the APyTypes format are significant.

Check intermediate widths
-------------------------

The 64-bit limit applies to every input and intermediate, not just the
return type. For example, multiplying two 40-bit values produces an
80-bit product, even if the next cast narrows it to eight bits. Inspect
``kernel.operations`` before export to find such products. Moving a cast
before the multiplication can change the numerical result.

The C backend supports constants, unary signs, addition, subtraction,
multiplication, constant shifts and casts. Both ``WRAP`` and ``SAT`` support
``TO_NEG``, ``TO_ZERO``, ``TO_POS``, ``TO_AWAY``, ``TIES_NEG``, ``TIES_POS``,
``TIES_ZERO``, ``TIES_AWAY``, ``TIES_EVEN``, ``TIES_ODD`` and their fixed-point
aliases. For saturating casts that increase the fractional width, the
source width plus the added fractional bits must also fit in 64 bits.
APyTypes 0.5.1 can lose high bits before saturation beyond this limit.
Floating point, division and unsupported casts raise ``CompileError``.

Verification
------------

Run ``python -m pytest tests/test_portable.py`` with a C compiler available
(``CC``, ``cc`` or ``gcc``). The host tests compare raw results with APyTypes.

The RTL workflow installs Bambu and builds Dynamatic in separate Linux jobs.
Each job generates the filter project, runs its ``run.sh`` and checks for
nonempty top-level Verilog (Bambu) or VHDL (Dynamatic). To run just these
checks locally after configuring the tools as above:

.. code-block:: console

   $ python -m pytest -v -rs tests/test_portable.py::test_rtl_generation

Locally, an unconfigured tool is skipped. CI requires the selected tool.
These checks do not simulate RTL or measure timing.
