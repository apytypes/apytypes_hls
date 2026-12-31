"""
Google XLS
==========

Generate a fixed-point filter for `Google XLS <https://google.github.io/xls/>`_.
The exporter writes native XLS IR, so no DSLX or C++ frontend is needed.
Use :meth:`~apytypes_hls.Kernel.export_xls` for the IR string alone, or
:meth:`~apytypes_hls.Kernel.export_project` for the IR and a shell launcher.

Fixed point
-----------

The ports carry raw two's-complement bits. For example, the input patterns
``40, 8, 8`` encode ``1.25, 0.5, 0.25``. The output pattern is ``28``,
which represents ``0.875`` with five fractional bits.
"""

from pathlib import Path

import apytypes_hls as hls


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


signal = hls.FixedFormat(3, 5)
gain = hls.FixedFormat(2, 4)
kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})

directory = Path("build/hls/xls")
directory.mkdir(parents=True, exist_ok=True)
for name, text in kernel.export_project("xls").items():
    (directory / name).write_text(text, encoding="utf-8", newline="\n")

# %%
# .. literalinclude:: ../../examples/build/hls/xls/filter_step.ir
#    :language: text
#    :caption: :download:`filter_step.ir <../../examples/build/hls/xls/filter_step.ir>`
#
# The signed multiply produces 14 bits with nine fractional bits. Appending
# four zeros aligns ``b`` with the product. Both operands are sign-extended
# to 15 bits for addition. The final cast shifts right arithmetically
# (``TRN``) and keeps the low eight bits (``WRAP``).
#
# Generate Verilog
# ----------------
#
# .. literalinclude:: ../../examples/build/hls/xls/run.sh
#    :language: sh
#    :caption: :download:`run.sh <../../examples/build/hls/xls/run.sh>`
#
# Put ``opt_main`` and ``codegen_main`` from an
# `XLS release <https://github.com/google/xls/releases>`_ on your path.
# From the directory where you ran this example, run:
#
# .. code-block:: console
#
#    $ sh build/hls/xls/run.sh
#
# The launcher writes optimized IR and combinational ``filter_step.v``
# beside the input. Branches become selects and loops are fully expanded,
# so a large trip count can produce a large circuit. Boolean ports use
# one bit. Fixed-point casts support the same rounding modes as the
# :doc:`integer C backend </portable>` with ``WRAP`` or ``SAT``. Real division
# scales the numerator before signed integer division (``sdiv``). The exporter
# uses two such divisions for a complex quotient. Floating point and
# unsupported cast policies are rejected.
