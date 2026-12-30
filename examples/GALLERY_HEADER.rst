HLS export examples
===================

Choose a target to see the filter exported as C, C++ or Google XLS IR. Each
example includes the generated files and a standalone Python script.
Run the script with ``apytypes_hls`` installed to write the files under
``build/hls`` in the current directory. You only need the HLS tool for
synthesis.

The :doc:`fixed-point filter </getting-started>` narrows the sum to eight
bits. The C and C++ examples also include a
:doc:`floating-point multiply-add </numerics>` that rounds the product
before adding the third input. Compare the intermediate types in the
generated source to see where each tool applies those rules.
