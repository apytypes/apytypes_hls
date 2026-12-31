Vitis HLS export limits
=======================

See the :doc:`Vitis HLS example <auto_examples/vitis>` to generate and
download both source files. Export does not invoke Vitis.

Fixed-point operations
----------------------

The exporter handles signed fixed-point constants, unary signs, real ``abs(x)``,
addition, subtraction, multiplication, division, constant shifts and casts. A shift copies the
raw bit range into a differently scaled type instead of shifting the stored word.

Each :class:`~apytypes.QuantizationMode` below works with both supported
:class:`~apytypes.OverflowMode` settings: ``WRAP`` (AP_WRAP) and ``SAT`` (AP_SAT).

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

Real division uses widened signed ``ap_int`` operands so that the native
``ap_fixed`` division operator cannot discard fractional bits. Complex
division uses two such divisions with a shared denominator.
Unmapped cast policies raise
:class:`~apytypes_hls.CompileError` at export.

.. _vitis-float:

Floating point: opt in to flush-to-zero
---------------------------------------

By default, the exporter rejects floating-point kernels.
`Vitis ap_float <https://docs.amd.com/r/en-US/ug1399-vitis-hls/Arbitrary-Precision-Floating-Point-Library-ap_float-int-W-int-E>`_
flushes subnormal operands and results to zero and treats NaNs as quiet.
Even normal inputs can produce subnormal intermediate results. If you can
accept these differences, pass ``allow_flush_to_zero=True`` to
:meth:`~apytypes_hls.Kernel.export_cpp`. The flag does not change the
graph or make Python replay flush subnormals.

The exporter supports floating-point constants, unary signs, real ``abs(x)``,
``+``, ``-``, ``*``, ``/`` and casts, subject to these checks:

* Each binary operation and cast must round to nearest with ties to even
  (``TIES_EVEN`` or ``RND_CONV``). A different mode, including one set by
  an inline context, raises ``CompileError`` at that expression. The exporter
  never substitutes a supported mode.
* Inputs and intermediate results must use the standard exponent bias,
  4–16 exponent bits and 4–64 significand bits including the implicit bit.
  :attr:`apytypes.APyFloat.man_bits` counts only the stored fraction.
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
