"""Signed Algorithmic C fixed-point code for Bambu and Catapult."""

from apytypes import QuantizationMode

from ._c_common import temporary_prefix
from .ir import CompileError, FixedFormat, Kernel, Operation

_BINARY = {"add": "+", "sub": "-", "mul": "*"}
_ROUNDING = {
    "TO_NEG": "AC_TRN",
    "TO_ZERO": "AC_TRN_ZERO",
    "TIES_POS": "AC_RND",
    "TIES_NEG": "AC_RND_MIN_INF",
    "TIES_ZERO": "AC_RND_ZERO",
    "TIES_AWAY": "AC_RND_INF",
    "TIES_EVEN": "AC_RND_CONV",
    "TIES_ODD": "AC_RND_CONV_ODD",
}
_OVERFLOW = {"WRAP": "AC_WRAP", "SAT": "AC_SAT"}


def needs_c99(kernel: Kernel) -> bool:
    """Only fall back for directed rounding modes implemented by portable C."""
    return any(
        op.opcode == "cast"
        and QuantizationMode(op.quantization.value).name in ("TO_POS", "TO_AWAY")
        for op in kernel.operations
    )


def _type(fmt: FixedFormat, *modes: str) -> str:
    params = ", ".join((str(fmt.bits), str(fmt.int_bits), "true", *modes))
    return f"ac_fixed<{params}>"


def _cast(op: Operation, arg: str) -> str:
    quant = _ROUNDING.get(QuantizationMode(op.quantization.value).name)
    overflow = _OVERFLOW.get(op.overflow.name)
    if not quant or not overflow:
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
    reserved = {"main", "ac_fixed", "ac_int", *_ROUNDING.values(), *_OVERFLOW.values()}
    prefix = temporary_prefix(kernel, reserved=reserved)
    for op in kernel.operations:
        if not isinstance(op.result.format, FixedFormat):
            raise CompileError(
                "ac_fixed cannot export floating-point operations", op.location
            )
    if any(not isinstance(v.format, FixedFormat) for v in kernel.inputs):
        raise CompileError("ac_fixed cannot export floating-point ports")

    lines = ["#include <ac_fixed.h>", ""]
    if target == "catapult":
        lines.append("#pragma hls_design top")
    if target == "bambu":
        lines.append('extern "C"')
    params = ", ".join(f"{_type(v.format)} {v.name}" for v in kernel.inputs)
    lines.append(f"{_type(kernel.output.format)} {kernel.name}({params}) {{")
    names = {v: v.name for v in kernel.inputs}
    for op in kernel.operations:
        args = [names[v] for v in op.operands]
        name = names[op.result] = prefix + op.result.name
        fmt = op.result.format
        decl = f"    {_type(fmt)} {name}"
        if op.opcode == "const":
            # Use word slices, not a host float or an oversized integer literal.
            lines.append(f"{decl} = 0;")
            for offset in range(0, fmt.bits, 32):
                width = min(32, fmt.bits - offset)
                word = (op.immediate >> offset) & 0xFFFFFFFF
                if word:
                    lines.append(
                        f"    {name}.set_slc({offset}, ac_int<{width}, false>(0x{word:x}u));"
                    )
            continue
        if op.opcode in ("shl", "shr"):
            lines.extend(
                [f"{decl};", f"    {name}.set_slc(0, {args[0]}.slc<{fmt.bits}>(0));"]
            )
            continue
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
    return "\n".join([*lines, f"    return {names[kernel.output]};", "}", ""])
