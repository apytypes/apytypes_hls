"""Two rounding policies for the same mixed-precision multiply-add."""

from apytypes import APyFloat, APyFloatQuantizationContext, QuantizationMode

import apytypes_hls as hls


def multiply_add(u, v, c):
    return u * v + c


if __name__ == "__main__":
    inputs = {
        "u": APyFloat.from_float(1 + 2**-6, exp_bits=5, man_bits=10),
        "v": APyFloat.from_float(1 - 2**-6, exp_bits=5, man_bits=10),
        "c": APyFloat.from_float(-1, exp_bits=8, man_bits=7),
    }
    for mode, expected in (
        (QuantizationMode.TIES_EVEN, 0.0),
        (QuantizationMode.TO_ZERO, -(2**-11)),
    ):
        with APyFloatQuantizationContext(mode):
            kernel = hls.compile(multiply_add, inputs=inputs)
            reference = multiply_add(**inputs)
        kernel.print_ir()
        # Catapult can use a different ac_float type at each rounding site.
        print(kernel.export_cpp("catapult"))
        if mode == QuantizationMode.TIES_EVEN:
            # Vitis can flush subnormals; the TO_ZERO rounding mode is unsupported.
            print(kernel.export_cpp(allow_flush_to_zero=True))
        result = kernel.evaluate(**inputs)
        print(f"{mode.name}: {float(result)} (raw bits: {result.to_bits():#x})")
        assert result.is_identical(reference)
        assert float(result) == expected
