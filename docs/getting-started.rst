Compile and replay a filter step
================================

Install and run
---------------

Use Python 3.10 or later. From the repository root, install the package
and run the fixed-point example:

.. code-block:: console

   $ python -m pip install -e .
   $ python examples/filter_step.py

You do not need Vitis or Graphviz for this example. The script prints the
intermediate representation (IR), operation counts and C++ source, then
checks the result against the Python function.

See the :doc:`HLS export examples <auto_examples/index>` for standalone
scripts and the files they generate for Vitis, Bambu, Dynamatic and
Catapult. Generating the files does not require the HLS tools.

Compile from formats
--------------------

The function in :download:`filter_step.py <../examples/filter_step.py>`
multiplies two inputs, adds a third and narrows the result with
:meth:`~apytypes.APyFixed.cast`:

.. literalinclude:: ../examples/filter_step.py
   :pyobject: filter_step

Keep the function in a Python file so the compiler can read its source.
For the interactive examples in this guide, start Python in the
``examples`` directory. Pass one :class:`~apytypes_hls.FixedFormat` for each parameter:

.. doctest::

   >>> import apytypes_hls as hls
   >>> from filter_step import filter_step
   >>> signal = hls.FixedFormat(3, 5)
   >>> gain = hls.FixedFormat(2, 4)
   >>> formats = {"x": signal, "a": gain, "b": signal}
   >>> kernel = hls.compile(filter_step, inputs=formats)
   >>> kernel.print_ir()
   func @filter_step(%x: fixed<3,5>, %a: fixed<2,4>, %b: fixed<3,5>) {
     %0 = mul %x, %a : fixed<5,9>
     %1 = add %0, %b : fixed<6,9>
     %2 = cast {quant=TRN, overflow=WRAP} %1 : fixed<3,5>
     return %2
   }

Read ``fixed<I,F>`` as *I* integer bits (including the sign) and *F*
fractional bits. The product has 14 bits. The addition keeps all nine
fractional bits and reserves another integer bit for a carry. Only the
last operation reduces the sum to eight bits.

Check the result
----------------

Supply :class:`~apytypes.APyFixed` scalars with the same names and formats
for each replay. Use :meth:`~apytypes.APyFixed.is_identical` to compare
the format and stored bits, or :meth:`~apytypes.APyFixed.to_bits` to
inspect the raw word.
The output is 0.875, stored as the integer 28 with five fractional bits.

.. doctest::

   >>> inputs = {"x": signal.from_float(1.25), "a": gain.from_float(0.5),
   ...           "b": signal.from_float(0.25)}
   >>> result = kernel.evaluate(**inputs)
   >>> result.is_identical(filter_step(**inputs))
   True
   >>> float(result), hex(result.to_bits())
   (0.875, '0x1c')
   >>> inputs["x"] = signal.from_float(-1)
   >>> float(kernel.evaluate(**inputs))
   -0.25

You can also pass the sample mapping to ``compile``. Changing a sample's
value does not change the graph. Changing its **format** requires a new
compilation.

Inspect the graph
-----------------

.. doctest::

   >>> kernel.operation_counts()
   {'mul': 1, 'add': 1, 'cast': 1}
   >>> product, total, cast = kernel.operations
   >>> total.operands[0] == product.result
   True
   >>> cast.result.format.bits
   8

These are counts of operations, not estimates of DSP blocks or latency.
Use ``print(cast.location)`` to find the cast in the source. To render the
graph, save the DOT text and run Graphviz's optional ``dot`` command:

.. code-block:: python

   from pathlib import Path

   Path("filter.dot").write_text(kernel.draw_graph(), encoding="utf-8")

.. code-block:: console

   $ dot -Tsvg filter.dot -o filter.svg

The edge labels are operand positions starting at zero. If an expression
uses the same value twice, the graph contains two edges.
