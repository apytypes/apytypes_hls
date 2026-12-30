"""
Dynamatic
=========

Generate two C projects for
`Dynamatic <https://epfl-lap.github.io/dynamatic/UserGuide/CommandReference.html>`_.
Save each kernel and its launcher in a separate directory because Dynamatic
writes its results under ``out/`` beside the source.

Fixed point
-----------

The filter takes raw two's-complement bits at its ports. Every intermediate
fits in 32 bits, so :meth:`~apytypes_hls.Kernel.export_project` can use
Clang's ``unsigned _BitInt(W)`` to match the inferred widths.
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
    for name, text in kernel.export_project("dynamatic").items():
        (directory / name).write_text(text, encoding="utf-8", newline="\n")


write_project(kernel, Path("build/hls/dynamatic"))

# %%
# .. literalinclude:: ../../examples/build/hls/dynamatic/filter_step.c
#    :language: c
#    :caption: :download:`filter_step.c <../../examples/build/hls/dynamatic/filter_step.c>`
#
# The arithmetic sign-extends each operand to the result width before
# operating. The cast uses unsigned 32-bit scratch values. Wider kernels
# use :doc:`portable C99 </portable>` up to 64 bits.
#
# Use :meth:`~apytypes.APyFixed.to_bits` for the inputs and
# :meth:`~apytypes_hls.FixedFormat.from_bits` to decode the result.
# For example, the C call ``filter_step(40, 8, 8)`` returns 28, representing
# ``1.25 * 0.5 + 0.25 = 0.875``.
#
# .. literalinclude:: ../../examples/build/hls/dynamatic/run.sh
#    :language: sh
#    :caption: :download:`run.sh <../../examples/build/hls/dynamatic/run.sh>`
#
# Floating point
# --------------
#
# The `Dynamatic floating-point units <https://epfl-lap.github.io/dynamatic/DeveloperGuide/Specs/FloatingPointUnits.html>`_
# use the tool's default IP generator. Choose standard binary32 or binary64
# for all inputs and intermediates, with ties-to-even rounding. Here the
# :class:`~apytypes.APyFloat` format corresponds to C ``float``.


def multiply_add(u, v, c):
    return u * v + c


fmt = hls.FloatFormat(exp_bits=8, man_bits=23)
floating = hls.compile(multiply_add, inputs={"u": fmt, "v": fmt, "c": fmt})
write_project(floating, Path("build/hls/dynamatic-float"))

# %%
# .. literalinclude:: ../../examples/build/hls/dynamatic-float/multiply_add.c
#    :language: c
#    :caption: :download:`multiply_add.c <../../examples/build/hls/dynamatic-float/multiply_add.c>`
#
# .. literalinclude:: ../../examples/build/hls/dynamatic-float/run.sh
#    :language: sh
#    :caption: :download:`run.sh <../../examples/build/hls/dynamatic-float/run.sh>`
#
# Synthesize the projects
# -----------------------
#
# Set ``DYNAMATIC_DIR`` to the absolute path of the built repository containing
# ``bin/dynamatic``. Use a project path without spaces. Run either command from
# the directory where you ran this example:
#
# .. code-block:: console
#
#    $ sh build/hls/dynamatic/run.sh
#    $ sh build/hls/dynamatic-float/run.sh
