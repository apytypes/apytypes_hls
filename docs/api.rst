Python API
==========

.. currentmodule:: apytypes_hls

Import the public API with ``import apytypes_hls as hls``. A scalar is an
APyTypes ``APyFixed`` or ``APyFloat`` value. Its format describes the bit
layout independently of the stored value.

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
