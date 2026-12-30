Export Vitis HLS C++
====================

Generate source
---------------

From the ``examples`` directory, compile the filter and inspect its
generated signature. Export returns a string; it does not invoke Vitis.

.. doctest::

   >>> import apytypes_hls as hls
   >>> from filter_step import filter_step
   >>> signal, gain = hls.FixedFormat(3, 5), hls.FixedFormat(2, 4)
   >>> kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})
   >>> cpp = kernel.export_cpp(target="vitis")
   >>> print(cpp, end="")
   #include <ap_fixed.h>
   <BLANKLINE>
   ap_fixed<8, 3> filter_step(ap_fixed<8, 3> x, ap_fixed<6, 2> a, ap_fixed<8, 3> b) {
       ap_fixed<14, 5> v0 = x * a;
       ap_fixed<15, 6> v1 = v0 + b;
       ap_fixed<8, 3> v2 = ap_fixed<8, 3, AP_TRN, AP_WRAP>(v1);
       return v2;
   }

Save the source for your HLS project:

.. code-block:: python

   from pathlib import Path

   Path("filter_step.cpp").write_text(cpp, encoding="utf-8")

The first parameter of ``ap_fixed<W,I>`` is the **total** width, so
``fixed<3,5>`` becomes ``ap_fixed<8,3>``. The cast constructor on the
last assignment applies the quantization and overflow modes. A fixed-point
shift copies the raw bit range into a differently scaled type instead of
shifting the stored word.

Fixed-point operations
----------------------

The exporter handles signed fixed-point constants, unary signs, addition,
subtraction, multiplication, constant shifts and casts. All the rounding
modes below work with both ``WRAP`` (AP_WRAP) and ``SAT`` (AP_SAT).

.. list-table::
   :header-rows: 1

   * - APyTypes mode
     - Equivalent name
     - Vitis mode
   * - TRN
     - TO_NEG
     - AP_TRN
   * - TRN_ZERO
     - TO_ZERO
     - AP_TRN_ZERO
   * - RND
     - TIES_POS
     - AP_RND
   * - RND_ZERO
     - TIES_ZERO
     - AP_RND_ZERO
   * - RND_INF
     - TIES_AWAY
     - AP_RND_INF
   * - RND_MIN_INF
     - TIES_NEG
     - AP_RND_MIN_INF
   * - RND_CONV
     - TIES_EVEN
     - AP_RND_CONV

Fixed-point division and unmapped cast policies raise
:class:`~apytypes_hls.CompileError` at export.

.. _vitis-float:

Floating point: opt in to flush-to-zero
---------------------------------------

By default, the exporter rejects floating-point kernels.
`Vitis ap_float <https://docs.amd.com/r/en-US/ug1399-vitis-hls/Arbitrary-Precision-Floating-Point-Library-ap_float-int-W-int-E>`_
flushes subnormal operands and results to zero and treats NaNs as quiet.
Even normal inputs can produce subnormal intermediate results. If you can
accept these differences, opt in **at export**. The flag does not change
the graph or make Python replay flush subnormals.

.. doctest:: floating

   >>> import apytypes_hls as hls
   >>> from apytypes import QuantizationMode
   >>> from mixed_precision import multiply_add
   >>> half, bf16 = hls.FloatFormat(5, 10), hls.FloatFormat(8, 7)
   >>> kernel = hls.compile(multiply_add, inputs={"u": half, "v": half, "c": bf16},
   ...                      float_quantization=QuantizationMode.TIES_EVEN)
   >>> cpp = kernel.export_cpp(allow_flush_to_zero=True)
   >>> print(cpp, end="")
   #include <ap_float.h>
   // Vitis ap_float flushes subnormal operands and results to zero.
   <BLANKLINE>
   ap_float<19, 8> multiply_add(ap_float<16, 5> u, ap_float<16, 5> v, ap_float<16, 8> c) {
       ap_float<16, 5> vv0 = u * v;
       ap_float<19, 8> vv1 = ap_float<19, 8>(vv0) + ap_float<19, 8>(c);
       return vv1;
   }

The product rounds to binary16 before the addition. The exporter converts
both operands to the inferred addition format rather than relying on C++
promotion rules. It supports floating-point constants, unary signs,
``+``, ``-``, ``*``, ``/`` and casts, subject to these checks:

* Each binary operation and cast must round to nearest with ties to even
  (``TIES_EVEN`` or ``RND_CONV``). A different mode, including one set by
  an inline context, raises ``CompileError`` at that expression. The exporter
  never substitutes a supported mode.
* Inputs and intermediate results must use the standard exponent bias,
  4–16 exponent bits and 4–64 significand bits including the implicit bit.
  APyTypes counts only the stored fraction in ``man_bits``.
* Raw constants use ``bits_ref()`` rather than a conversion through a host
  floating-point literal. Use a Vitis header that provides this API.

Check against APyTypes
----------------------

For C++ simulation, install a C++14 compiler and set ``AP_FIXED_INCLUDE``
to the directory containing ``ap_fixed.h`` from the
`Xilinx simulation headers <https://github.com/Xilinx/HLS_arbitrary_Precision_Types>`_.
The test uses ``g++`` unless you set ``CXX``. From the repository root:

.. code-block:: console

   $ python -m pip install -e ".[test]"
   $ python -m pytest -v tests/test_vitis.py::test_c_simulation

The test compares raw output bits for 128 input pairs and 14 cast policies.
It skips when ``AP_FIXED_INCLUDE`` is unset. It does not synthesize hardware
or measure timing or resource use.

To syntax-check generated floating-point C++ with a C++17 compiler, set
``AP_FLOAT_INCLUDE`` to the Vitis include directory containing ``ap_float.h``
and run ``python -m pytest tests/test_vitis.py::test_ap_float_header_compilation``.
This checks compatibility with the headers, not numerical equivalence.
