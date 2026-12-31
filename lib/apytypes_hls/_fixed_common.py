"""Arithmetic rules shared by fixed-point exporters."""

from apytypes import QuantizationMode

from .ir import CompileError, Operation


def division_shift(op: Operation) -> int:
    """Scale raw numerators before division, including complex components."""
    return op.operands[1].format.bits if op.immediate is None else op.immediate


def integer_rounding(op: Operation, target: str) -> str:
    """Canonicalize fixed-point aliases for the integer implementations."""
    mode = QuantizationMode(op.quantization.value).name
    if mode not in {
        "TO_NEG",
        "TO_ZERO",
        "TO_POS",
        "TO_AWAY",
        "TIES_POS",
        "TIES_NEG",
        "TIES_ZERO",
        "TIES_AWAY",
        "TIES_EVEN",
        "TIES_ODD",
    } or op.overflow.name not in ("WRAP", "SAT"):
        raise CompileError(f"unsupported {target} {op.label()}", op.location)
    return mode


def check_saturation(op: Operation) -> None:
    """Check that APyTypes itself retains high bits during alignment."""
    src, dst = op.operands[0].format, op.result.format
    if (
        op.overflow.name == "SAT"
        and dst.frac_bits > src.frac_bits
        and src.int_bits > dst.int_bits
    ):
        # APyTypes 0.5.1 can discard high bits before saturation. Probe
        # the actual library rather than assuming a limb size.
        minimum = src.from_bits(1 << (src.bits - 1))
        clamped = minimum.cast(
            dst.int_bits, dst.frac_bits, op.quantization, op.overflow
        )
        if clamped.to_bits() != 1 << (dst.bits - 1):
            raise CompileError("APyTypes loses bits before saturation", op.location)
