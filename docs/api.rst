Python API
==========

.. currentmodule:: apytypes_hls

Import the public API with ``import apytypes_hls as hls``. Pass
:class:`~apytypes.APyFixed`, :class:`~apytypes.APyFloat` or Boolean samples to
:func:`compile`, or describe the same bit layouts with :class:`FixedFormat`,
:class:`FloatFormat` or :class:`BoolFormat`. For integer ports, use
:class:`IndexFormat` or the type ``int``. For :doc:`array ports <arrays>`, pass
:class:`~apytypes.APyFixedArray`, :class:`~apytypes.APyFloatArray` or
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

.. autoclass:: FloatFormat
   :members:

.. autoclass:: ArrayFormat
   :members:

Compiled kernel
---------------

.. autoclass:: Kernel
   :members:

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
