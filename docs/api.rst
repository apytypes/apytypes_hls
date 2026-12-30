Python API
==========

.. currentmodule:: apytypes_hls

Import the public API with ``import apytypes_hls as hls``. Pass
:class:`~apytypes.APyFixed`, :class:`~apytypes.APyFloat` or Boolean samples to
:func:`compile`, or describe the same bit layouts with :class:`FixedFormat`,
:class:`FloatFormat` or :class:`BoolFormat`. For integer ports, use
:class:`IndexFormat` or the type ``int``. The resulting :class:`Kernel` records scalar
operations and structured control flow.

Compilation
-----------

.. autofunction:: compile

.. autofunction:: range

.. autofunction:: max_iterations

Input formats
-------------

.. autoclass:: BoolFormat

.. autoclass:: IndexFormat
   :members:

.. autoclass:: FixedFormat
   :members:

.. autoclass:: FloatFormat
   :members:

Compiled kernel
---------------

.. autoclass:: Kernel
   :members:

Graph inspection
----------------

.. autoclass:: Value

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
