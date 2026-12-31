Python API
==========

.. currentmodule:: apytypes_hls

Import the public API with ``import apytypes_hls as hls``. Pass
:class:`~apytypes.APyFixed`, :class:`~apytypes.APyCFixed`, :class:`~apytypes.APyFloat`,
:class:`~apytypes.APyCFloat` or Boolean samples to
:func:`compile`, or describe the same bit layouts with :class:`FixedFormat`,
:class:`ComplexFixedFormat`, :class:`FloatFormat`, :class:`ComplexFloatFormat`
or :class:`BoolFormat`. For integer ports, use
:class:`IndexFormat` or the type ``int``. For :doc:`array ports <arrays>`, pass
:class:`~apytypes.APyFixedArray`, :class:`~apytypes.APyCFixedArray`,
:class:`~apytypes.APyFloatArray`, :class:`~apytypes.APyCFloatArray` or
:class:`ArrayFormat`. The resulting :class:`Kernel` records scalar operations,
memory accesses and structured control flow.

Compilation
-----------

.. autofunction:: compile

.. autofunction:: range

.. autofunction:: max_iterations

.. autofunction:: partition

.. autofunction:: interface

Input formats
-------------

.. autoclass:: BoolFormat

.. autoclass:: IndexFormat
   :members:

.. autoclass:: FixedFormat
   :members:

.. autoclass:: ComplexFixedFormat
   :members:

.. autoclass:: FloatFormat
   :members:

.. autoclass:: ComplexFloatFormat
   :members:

.. autoclass:: ArrayFormat
   :members:

Compiled kernel
---------------

.. autoclass:: Kernel
   :members:

MLIR
----

See :doc:`mlir` for the dialect, calling convention and worked example.

.. autofunction:: apytypes_hls.mlir.parse_module

.. autofunction:: apytypes_hls.mlir.interpret

.. autoclass:: apytypes_hls.mlir.FixedType

.. autoclass:: apytypes_hls.mlir.ComplexFixedType

.. autoclass:: apytypes_hls.mlir.FloatType

.. autoclass:: apytypes_hls.mlir.ComplexFloatType

.. autoclass:: apytypes_hls.mlir.BoundedIndexType

.. autoclass:: apytypes_hls.mlir.ArrayType

Graph inspection
----------------

.. autoclass:: Value
   :members:

.. autoclass:: Store

.. autoclass:: Operation
   :members:

.. autoclass:: Comparison

.. autoclass:: Region

.. autoclass:: If

.. autoclass:: For

.. autoclass:: CheckBound

Diagnostics
-----------

.. autoexception:: CompileError

.. autoclass:: SourceLocation
