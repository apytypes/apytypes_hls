"""A banked FIR, an output memory and a per-channel offset correction."""

from apytypes import APyFixed, APyFixedArray

import apytypes_hls as hls


@hls.partition("x", kind="cyclic", factor=4)
@hls.partition("h", kind="cyclic", factor=4)
def fir(x, h):
    acc = APyFixed(0, int_bits=8, frac_bits=24)
    for i in hls.range(len(x), unroll=4):
        acc = (acc + x[i] * h[i]).cast(int_bits=8, frac_bits=24)
    return acc.cast(int_bits=4, frac_bits=12)


def difference(x, y):
    for i in range(1, len(x)):
        y[i - 1] = (x[i] - x[i - 1]).cast(x.int_bits, x.frac_bits)


def correct_offsets(samples, offsets):
    # Keep every other row, then subtract one offset per channel.
    return samples[::2, :] - offsets


if __name__ == "__main__":
    x = APyFixedArray.from_float([1, 2, 0, -1] * 8, int_bits=4, frac_bits=12)
    h = APyFixedArray.from_float([0.03125] * 32, int_bits=4, frac_bits=12)
    kernel = hls.compile(fir, inputs={"x": x, "h": h})
    assert kernel.evaluate(x=x, h=h).is_identical(fir(x, h))
    print(kernel.export_cpp("vitis"))

    y = hls.ArrayFormat(hls.FixedFormat(4, 12), 31)
    kernel = hls.compile(difference, inputs={"x": x, "y": y})
    result = y.zeros()
    kernel.evaluate(x=x, y=result)
    expected = y.zeros()
    difference(x, expected)
    assert result.is_identical(expected)
    print(kernel.export_c("bambu"))
