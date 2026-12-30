"""
Vitis HLS
=========

Generate two C++ source files for Vitis HLS without invoking synthesis.
The fixed-point filter uses ``ap_fixed``; the mixed-precision multiply-add
uses ``ap_float`` with explicit permission to flush subnormals to zero.

Fixed point
-----------

The :meth:`~apytypes.APyFixed.cast` at the end of the filter is the only
operation that discards bits. Export the kernel with
:meth:`~apytypes_hls.Kernel.export_cpp` and save the returned source.
"""

from pathlib import Path

import apytypes_hls as hls


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


signal = hls.FixedFormat(3, 5)
gain = hls.FixedFormat(2, 4)
kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})

directory = Path("build/hls/vitis")
directory.mkdir(parents=True, exist_ok=True)
cpp = kernel.export_cpp("vitis")
(directory / "filter_step.cpp").write_text(cpp, encoding="utf-8")

# %%
# .. literalinclude:: ../../examples/build/hls/vitis/filter_step.cpp
#    :language: cpp
#    :caption: :download:`filter_step.cpp <../../examples/build/hls/vitis/filter_step.cpp>`
#
# The first parameter of ``ap_fixed<W,I>`` is the **total** width. The
# signal has three integer and five fractional bits, so it becomes
# ``ap_fixed<8, 3>``. The product needs 14 bits and the sum needs 15.
# The final constructor applies the quantization and overflow modes.
#
# Floating point
# --------------
#
# Multiply two binary16 values, then add a bfloat16 value. Unlike
# :class:`~apytypes.APyFloat`, Vitis flushes subnormal operands and results
# to zero. Read :ref:`vitis-float` before opting in. The flag changes
# export only, not the result of :meth:`~apytypes_hls.Kernel.evaluate`.


def multiply_add(u, v, c):
    return u * v + c


half = hls.FloatFormat(5, 10)
bf16 = hls.FloatFormat(8, 7)
floating = hls.compile(multiply_add, inputs={"u": half, "v": half, "c": bf16})
cpp = floating.export_cpp("vitis", allow_flush_to_zero=True)
(directory / "multiply_add.cpp").write_text(cpp, encoding="utf-8")

# %%
# .. literalinclude:: ../../examples/build/hls/vitis/multiply_add.cpp
#    :language: cpp
#    :caption: :download:`multiply_add.cpp <../../examples/build/hls/vitis/multiply_add.cpp>`
#
# The product rounds to binary16 **before** the addition. Both operands
# of the addition are converted to the inferred 19-bit format instead of
# relying on C++ promotion rules. See :doc:`/vitis` for supported modes
# and instructions for checking the generated code against APyTypes.
