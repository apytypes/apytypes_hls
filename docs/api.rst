Python API
==========

.. currentmodule:: apytypes_hls

Import the public API with ``import apytypes_hls as hls``. Pass
:class:`~apytypes.APyFixed` or :class:`~apytypes.APyFloat` samples to
:func:`compile`, or describe the same bit layouts with :class:`FixedFormat`
or :class:`FloatFormat`. The resulting :class:`Kernel` records each
:class:`Operation` and its result :class:`Value`.

Compilation
-----------

.. autofunction:: compile

Input formats
-------------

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

Diagnostics
-----------

.. autoexception:: CompileError

.. autoclass:: SourceLocation
