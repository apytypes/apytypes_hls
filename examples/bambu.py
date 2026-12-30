"""
Bambu
=====

Generate a fixed-point Algorithmic C++ project and a floating-point
TrueFloat project for `Bambu <https://docs.bambuhls.eu/d8/da6/bambu_overview.html>`_.
Each call to :meth:`~apytypes_hls.Kernel.export_project` returns the source
and its matching shell script. Save them together with LF line endings.

Fixed point
-----------

The filter uses signed ``ac_fixed`` values. The final
:meth:`~apytypes.APyFixed.cast` truncates the sum and wraps on overflow.
"""

from pathlib import Path

import apytypes_hls as hls


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


signal = hls.FixedFormat(3, 5)
gain = hls.FixedFormat(2, 4)
kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})


def write_project(kernel, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in kernel.export_project("bambu").items():
        (directory / name).write_text(text, encoding="utf-8", newline="\n")


write_project(kernel, Path("build/hls/bambu"))

# %%
# .. literalinclude:: ../../examples/build/hls/bambu/filter_step.cpp
#    :language: cpp
#    :caption: :download:`filter_step.cpp <../../examples/build/hls/bambu/filter_step.cpp>`
#
# Bambu writes the result through a final reference parameter. Declare
# ``ac_fixed<8, 3, true> result;`` and call ``filter_step(x, a, b, result);``.
# This avoids a hidden return parameter that Bambu 2024.10 cannot analyze.
# The launcher requests scalar ports at their declared widths instead of
# a memory interface.
#
# .. literalinclude:: ../../examples/build/hls/bambu/run.sh
#    :language: sh
#    :caption: :download:`run.sh <../../examples/build/hls/bambu/run.sh>`
#
# For cast modes that require portable C99, the exporter changes both
# the source and launcher. See :doc:`/portable` for the raw integer ports.
#
# Floating point
# --------------
#
# `Bambu TrueFloat <https://panda.deib.polimi.it/?page_id=916>`_ uses one
# format for all ports and operations. Choose six exponent bits, twelve
# stored fraction bits and a custom bias of ten for :class:`~apytypes.APyFloat`.


def multiply_add(u, v, c):
    return u * v + c


fmt = hls.FloatFormat(exp_bits=6, man_bits=12, bias=10)
floating = hls.compile(multiply_add, inputs={"u": fmt, "v": fmt, "c": fmt})
write_project(floating, Path("build/hls/bambu-float"))

# %%
# .. literalinclude:: ../../examples/build/hls/bambu-float/multiply_add.c
#    :language: c
#    :caption: :download:`multiply_add.c <../../examples/build/hls/bambu-float/multiply_add.c>`
#
# .. literalinclude:: ../../examples/build/hls/bambu-float/run.sh
#    :language: sh
#    :caption: :download:`run.sh <../../examples/build/hls/bambu-float/run.sh>`
#
# **Use the generated launcher.** Host C uses ``double`` here. The launcher
# specifies the custom precision, signed exponent offset of −10, nearest-even
# rounding, IEEE exceptions, an implicit leading one and subnormals.
# TrueFloat also accepts ``TO_ZERO`` rounding. The format needs at least two
# exponent bits, one stored fraction bit and at most 64 total bits.
#
# Synthesize the projects
# -----------------------
#
# Put ``bambu`` on your path. On Ubuntu 24.04, install ``g++-multilib`` for
# the 32-bit headers used by Bambu 2024.10's bundled compiler. Run either
# command from the directory where you ran this example:
#
# .. code-block:: console
#
#    $ sh build/hls/bambu/run.sh
#    $ sh build/hls/bambu-float/run.sh
