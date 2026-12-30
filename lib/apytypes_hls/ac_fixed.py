"""Signed Algorithmic C fixed-point code for Bambu and Catapult."""

from apytypes import QuantizationMode

from ._ac_common import RESERVED, raw_fixed, rounding
from ._c_common import emit_block, temporary_prefix
from .ir import BoolFormat, CompileError, FixedFormat, FloatFormat, Kernel, Operation

_BINARY = {"add": "+", "sub": "-", "mul": "*"}
_OVERFLOW = {"WRAP": "AC_WRAP", "SAT": "AC_SAT"}


def needs_c99(kernel: Kernel) -> bool:
    """Only fall back for directed rounding modes implemented by portable C."""
    return any(
        op.opcode == "cast"
        and QuantizationMode(op.quantization.value).name in ("TO_POS", "TO_AWAY")
        for op in kernel.scalar_operations()
    )


def _type(fmt: FixedFormat | BoolFormat, *modes: str) -> str:
    if isinstance(fmt, BoolFormat):
        return "bool"
    params = ", ".join((str(fmt.bits), str(fmt.int_bits), "true", *modes))
    return f"ac_fixed<{params}>"


def _cast(op: Operation, arg: str) -> str:
    quant = rounding(op, "ac_fixed")
    overflow = _OVERFLOW.get(op.overflow.name)
    if not overflow:
        raise CompileError(f"unsupported ac_fixed {op.label()}", op.location)
    src, dst = op.operands[0].format, op.result.format
    shift = dst.frac_bits - src.frac_bits
    if overflow == "AC_SAT" and shift > 0 and src.int_bits > dst.int_bits:
        # APyTypes 0.5.1 can discard high bits during alignment, before
        # saturation. Probe the actual library rather than assuming a limb size.
        minimum = src.from_bits(1 << (src.bits - 1))
        clamped = minimum.cast(
            dst.int_bits, dst.frac_bits, op.quantization, op.overflow
        )
        if clamped.to_bits() != 1 << (dst.bits - 1):
            raise CompileError("APyTypes loses bits before saturation", op.location)
    return f"{_type(dst, quant, overflow)}({arg})"


def emit_cpp(kernel: Kernel, target: str) -> str:
    """Emit a typed function, preserving the binary point of every result."""
    prefix = temporary_prefix(kernel, reserved=RESERVED)
    uses_fixed = any(isinstance(v.format, FixedFormat) for v in kernel.inputs)
    for op in kernel.scalar_operations():
        uses_fixed |= isinstance(op.result.format, FixedFormat)
        if isinstance(op.result.format, FloatFormat):
            raise CompileError(
                "ac_fixed cannot export floating-point operations", op.location
            )
    if any(isinstance(v.format, FloatFormat) for v in kernel.inputs):
        raise CompileError("ac_fixed cannot export floating-point ports")

    lines = ["#include <ac_fixed.h>", ""] if uses_fixed else []
    params = [f"{_type(v.format)} {v.name}" for v in kernel.inputs]
    result_type = _type(kernel.output.format)
    if target == "catapult":
        lines.append("#pragma hls_design top")
    if target == "bambu":
        # A class return adds an unnamed ABI parameter (P0) that Bambu
        # 2024.10 cannot match to a port during interface analysis.
        lines.append('extern "C"')
        if result_type != "bool":
            params.append(f"{result_type}& {prefix}out")
            result_type = "void"
    lines.append(f"{result_type} {kernel.name}({', '.join(params)}) {{")
    names = {v: v.name for v in kernel.inputs}

    def scalar(op, name, args):
        fmt = op.result.format
        decl = f"    {_type(fmt)} {name}"
        if op.opcode == "const":
            lines.extend(raw_fixed(name, fmt.bits, fmt.int_bits, op.immediate))
            return
        if op.opcode in ("shl", "shr"):
            lines.extend(
                [f"{decl};", f"    {name}.set_slc(0, {args[0]}.slc<{fmt.bits}>(0));"]
            )
            return
        if op.opcode in _BINARY:
            expr = f"{args[0]} {_BINARY[op.opcode]} {args[1]}"
        elif op.opcode in ("pos", "neg"):
            expr = ("-" if op.opcode == "neg" else "") + args[0]
        elif op.opcode == "cast":
            expr = _cast(op, args[0])
        else:
            raise CompileError(
                f"unsupported ac_fixed operation: {op.opcode}", op.location
            )
        lines.append(f"{decl} = {expr};")

    emit_block(kernel, lines, names, prefix, lambda v: _type(v.format), scalar)
    result = f"{prefix}out =" if result_type == "void" else "return"
    return "\n".join([*lines, f"    {result} {names[kernel.output]};", "}", ""])
