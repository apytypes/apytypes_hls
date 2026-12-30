apytypes_hls
============

Use the same Python function as a numerical reference and as the source for
a hardware datapath. :func:`apytypes_hls.compile` reads the function and input
formats, then records each operation, its result format and where it appears
in the source. It does not run the function or specialize it to sample values.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Task
     - Fixed point
     - Floating point
   * - Inspect intermediate widths and replay with new inputs
     - Yes
     - Yes
   * - Inspect rounding
     - At casts
     - At arithmetic operations and casts
   * - Export Vitis HLS C++
     - :doc:`Supported subset <vitis>`
     - :ref:`Opt in to flush-to-zero <vitis-float>`
   * - Export :doc:`Algorithmic C++ <portable>` or Catapult
     - Signed ``ac_fixed`` (default)
     - :ref:`Finite ac_float arithmetic <ac-float>`
   * - Export a Bambu project
     - ``ac_fixed`` or portable C99
     - Uniform TrueFloat format
   * - Export a Dynamatic project
     - ``_BitInt`` or portable C99
     - Binary32 or binary64

Start with :doc:`getting-started` to follow an eight-bit filter step from
Python source to raw output bits. The
`source repository <https://github.com/apytypes/apytypes_hls>`_ includes
runnable examples. For the underlying scalar types and
rounding rules, see the `APyTypes documentation <https://apytypes.org/>`_.

.. toctree::
   :maxdepth: 2

   getting-started
   numerics
   vitis
   portable
   api
