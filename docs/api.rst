Python API
==========

.. currentmodule:: apytypes_hls

Import the public API with ``import apytypes_hls as hls``. Pass
:class:`~apytypes.APyFixed`, :class:`~apytypes.APyFloat` or Boolean samples to
:func:`compile`, or describe the same bit layouts with :class:`FixedFormat`,
:class:`FloatFormat` or :class:`BoolFormat`. The resulting :class:`Kernel` records scalar
operations and structured control flow.

Compilation
-----------

.. autofunction:: compile

.. autofunction:: range

Input formats
-------------

.. autoclass:: BoolFormat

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

.. autoclass:: IndexFormat
   :members:

.. autoclass:: Value

.. autoclass:: Operation
   :members:

.. autoclass:: Comparison

.. autoclass:: Region

.. autoclass:: If

.. autoclass:: For

Diagnostics
-----------

.. autoexception:: CompileError

.. autoclass:: SourceLocation
