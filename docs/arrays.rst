Arrays and memory ports
=======================

An array port has a fixed shape and a scalar word format. Supply an
:class:`~apytypes.APyFixedArray` or :class:`~apytypes.APyFloatArray` sample,
or describe the port with :class:`~apytypes_hls.ArrayFormat`. The compiler
reads only the shape and bit specifiers of samples, never the coefficients
or signal values.

A filter with four banks
------------------------

.. literalinclude:: ../examples/arrays.py
   :language: python
   :start-at: from apytypes import
   :end-before: def difference

Each loop group uses four consecutive words from each input. Cyclic
partitioning places those addresses in different banks. Unrolling changes
the loop structure, not the order of the four accumulator casts. These
directives request a layout; they do not guarantee an initiation interval.

.. doctest::

   >>> import apytypes_hls as hls
   >>> from apytypes import APyFixedArray
   >>> from arrays import fir, difference
   >>> word = hls.FixedFormat(4, 12)
   >>> vector = hls.ArrayFormat(word, 32)
   >>> k = hls.compile(fir, inputs={"x": vector, "h": vector})
   >>> x = APyFixedArray.from_float([1, 2, 0, -1] * 8, 4, 12)
   >>> h = APyFixedArray.from_float([0.03125] * 32, 4, 12)
   >>> float(k.evaluate(x=x, h=h))
   0.5
   >>> "const ap_fixed<16, 4> x[32]" in k.export_cpp("vitis")
   True

For a portable kernel, leave off the decorators. C and C++ exporters keep
array dimensions and mark read-only inputs ``const``. For example, a matrix
of shape ``(3, 5)`` becomes a port ``x[3][5]``, not fifteen scalar parameters.
The tool infers storage and access ports from the loops and subscripts.

Use :func:`~apytypes_hls.interface` to request a Vitis interface, for example
``@hls.interface("x", mode="bram", storage_type="ram_2p")``. The
``ap_memory`` and ``bram`` modes accept ``ram_1p``, ``ram_2p``, ``ram_s2p``,
``ram_t2p``, ``rom_1p`` or ``rom_2p``. A ROM cannot be written.
Use ``mode="m_axi"`` for an external AXI master, without a storage type
or partition. :func:`~apytypes_hls.partition` supports complete, block and
cyclic partitioning on a one-based dimension. Other exporters reject these
Vitis directives rather than silently dropping them.

Writing a buffer
----------------

.. literalinclude:: ../examples/arrays.py
   :language: python
   :pyobject: difference

.. doctest::

   >>> output = hls.ArrayFormat(word, 31)
   >>> k = hls.compile(difference, inputs={"x": x, "y": output})
   >>> y = output.zeros()
   >>> k.evaluate(x=x, y=y)
   >>> [float(y[i]) for i in range(4)]
   [1.0, -2.0, -1.0, 2.0]
   >>> "void difference(const uint32_t x[32], uint32_t y[31])" in k.export_c("bambu")
   True

* Stores change the supplied array in place, even through a local alias or
  inlined helper. Use ``x.copy()`` for independent storage. Distinct ports
  must not alias if either is writable. Use separate buffers for returned
  arrays, which become extra output parameters in C and C++.
* Use ``x[i, j]`` for a matrix store. Like APyTypes, ``x[i]`` on a matrix
  produces a copy. Cast to the exact element format before storing.
* ``len(x)``, ``x.shape``, ``x.ndim`` and word widths are static. Every
  index must be provably in bounds, including negative indices. For example,
  use ``hls.IndexFormat(0, 31)`` for a runtime address
  into a 32-word memory. Vector iteration, ``zip`` and ``enumerate`` load
  words in loop order.
* Local arrays can be built with ``zeros``, ``ones``, ``zeros_like``,
  ``ones_like`` or static APyTypes array constructors. A captured coefficient
  array is a read-only snapshot taken at compile time. Use a port to change
  coefficients at runtime.
* XLS is combinational: it packs each fixed-point array into one bit vector,
  with the first row-major word in the least significant bits. Written ports
  not already returned are appended after explicit results in parameter order.
  This is not a RAM interface.

Arithmetic and reductions
-------------------------

Equal-shaped arrays and scalar operands support elementwise arithmetic
and casts. Use ``x.sum()`` or a static nonnegative reduction axis, ``@`` for
vector and matrix products, and ``x.convolve(h)`` for one-dimensional
``full``, ``same`` or ``valid`` convolution. These operations lower to counted
loops with explicit loads, stores and scalar arithmetic. Slices, broadcasting
between different shapes and runtime selection of memory references are
not supported.

The default fixed-point sum adds enough integer bits for the number of
terms. For products and convolution, an inline
:class:`~apytypes.APyFixedAccumulatorContext` casts each product before
addition. The running sum retains the declared bits, not a saturating add
per term. APyTypes 0.5.1 can retain extra internal bits on overflow. Avoid
overflow when subsequent operations need the numeric value rather than
just the declared output bits.

Floating products and sums round separately, in order, starting at positive
zero. An inline :class:`~apytypes.APyFloatAccumulatorContext` can widen
operands before multiplication; a final widening cast is not equivalent.
If the requested product format differs from the ordinary one, it must
represent both input formats exactly. Pass accumulator settings inside
the kernel, not as ambient contexts. These contexts do not change explicit
scalar loops. The usual :doc:`export restrictions <portable>` still apply.
