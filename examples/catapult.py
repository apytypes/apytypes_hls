"""
Catapult
========

Export two C++ kernels using the
`Algorithmic C datatypes <https://github.com/hlslibs/ac_types>`_.
Selecting ``"catapult"`` marks each top function with a synthesis pragma.

Fixed point
-----------

The filter multiplies an eight-bit signal by a six-bit gain and adds
an eight-bit offset. Only the final :meth:`~apytypes.APyFixed.cast`
narrows the result.
"""

from pathlib import Path

import apytypes_hls as hls


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


signal = hls.FixedFormat(3, 5)
gain = hls.FixedFormat(2, 4)
kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})

directory = Path("build/hls/catapult")
directory.mkdir(parents=True, exist_ok=True)
cpp = kernel.export_cpp("catapult")
(directory / "filter_step.cpp").write_text(cpp, encoding="utf-8")

# %%
# .. literalinclude:: ../../examples/build/hls/catapult/filter_step.cpp
#    :language: cpp
#    :caption: :download:`filter_step.cpp <../../examples/build/hls/catapult/filter_step.cpp>`
#
# The arguments to ``ac_fixed`` are total width, integer width and
# signedness. The 14-bit product and 15-bit sum are exact. To use the
# same types without the pragma, call :meth:`~apytypes_hls.Kernel.export_cpp`
# without a target on this fixed-point kernel.
#
# Floating point
# --------------
#
# Catapult can use a different format at each operation. Multiply two
# binary16 values, then add a bfloat16 value. The product rounds before
# the addition, whose destination supplies its own rounding mode.


def multiply_add(u, v, c):
    return u * v + c


half = hls.FloatFormat(5, 10)
bf16 = hls.FloatFormat(8, 7)
floating = hls.compile(multiply_add, inputs={"u": half, "v": half, "c": bf16})
cpp = floating.export_cpp("catapult")
(directory / "multiply_add.cpp").write_text(cpp, encoding="utf-8")

# %%
# .. literalinclude:: ../../examples/build/hls/catapult/multiply_add.cpp
#    :language: cpp
#    :caption: :download:`multiply_add.cpp <../../examples/build/hls/catapult/multiply_add.cpp>`
#
# Pass **numeric values**, not :meth:`~apytypes.APyFloat.to_bits`.
# The binary16 inputs use a 12-bit signed mantissa and a 5-bit signed
# exponent, not the IEEE bit layout. Use finite normal values or zero.
# See :ref:`ac-float` for range limits and :doc:`/portable` for simulation.
