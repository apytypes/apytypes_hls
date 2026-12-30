"""Inspect a multiply-add and its explicit quantization boundary."""

from apytypes import APyFixed

import apytypes_hls as hls


def filter_step(x, a, b):
    return (x * a + b).cast(int_bits=3, frac_bits=5)


if __name__ == "__main__":
    inputs = {
        "x": APyFixed.from_float(1.25, int_bits=3, frac_bits=5),
        "a": APyFixed.from_float(0.5, int_bits=2, frac_bits=4),
        "b": APyFixed.from_float(0.25, int_bits=3, frac_bits=5),
    }
    kernel = hls.compile(filter_step, inputs=inputs)
    kernel.print_ir()
    print(kernel.operation_counts())
    print(kernel.export_cpp())
    result = kernel.evaluate(**inputs)
    assert result.is_identical(filter_step(**inputs))
    assert result.to_bits() == 0x1C
