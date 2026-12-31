"""Algorithmic C floating-point export for finite, normal arithmetic."""

from ._ac_common import RESERVED, raw_fixed, rounding
from ._c_common import (
    cpp_abs,
    emit_block,
    finish,
    input_ports,
    output_ports,
    temporary_prefix,
)
from ._complex import has_complex
from .ir import (
    BoolFormat,
    CompileError,
    ComplexFloatFormat,
    FloatFormat,
    Format,
    IndexFormat,
    Kernel,
    Operation,
)


def _type(fmt: Format, op: Operation | None = None) -> str:
    if isinstance(fmt, ComplexFloatFormat):
        return f"ac_complex<{_type(fmt.component)}>"
    if isinstance(fmt, IndexFormat):
        return "long long"
    if isinstance(fmt, BoolFormat):
        return "bool"
    location = op.location if op else None
    if not isinstance(fmt, FloatFormat):
        raise CompileError("ac_float cannot export fixed-point values", location)
    if fmt.exp_bits < 2:
        raise CompileError(
            f"ac_float requires at least two exponent bits: {fmt}", location
        )
    # These operators grow the exponent by one. At E=31 HLSLibs' internal
    # fixed-point width (W + MAX_EXP - MIN_EXP) overflows a signed int.
    if op and op.opcode in ("fmul", "fdiv") and fmt.exp_bits > 29:
        raise CompileError(
            f"ac_float {op.opcode} supports at most 29 exponent bits", location
        )
    if fmt.bias != (1 << (fmt.exp_bits - 1)) - 1:
        raise CompileError(f"ac_float requires standard bias: {fmt}", location)
    mode = (
        rounding(op, "ac_float")
        if op and op.quantization is not None
        else "AC_RND_CONV"
    )
    # One sign bit and one explicit leading bit in the signed AC mantissa.
    return f"ac_float<{fmt.man_bits + 2}, 2, {fmt.exp_bits}, {mode}>"


def _constant(op: Operation, name: str, decl: str) -> list[str]:
    fmt = op.result.format
    value = fmt.from_bits(op.immediate)
    if not value.is_finite or (value.is_zero and value.sign):
        raise CompileError(
            "ac_float cannot represent NaN, infinity or negative zero", op.location
        )
    # Decode the APyFloat fields exactly, even beyond binary64 precision.
    mantissa = value.man + ((1 << fmt.man_bits) if value.exp else 0)
    exponent = max(1, value.exp) - fmt.bias
    raw = -mantissa if value.sign else mantissa
    lines = raw_fixed(name + "_m", fmt.man_bits + 2, 2, raw)
    lines.append(f"    {decl}({name}_m, ac_int<{fmt.exp_bits}, true>({exponent}));")
    return lines


def emit_cpp(kernel: Kernel, target: str) -> str:
    """Emit ac_float operations with one destination rounding per IR result."""
    complex_words = has_complex(kernel)
    prefix = temporary_prefix(
        kernel,
        reserved=RESERVED | {"ac_float"} | ({"ac_complex"} if complex_words else set()),
    )
    types = {
        op.result: _type(op.result.word, op)
        for op in kernel.scalar_operations()
        if not isinstance(op.result.format, IndexFormat)
    }
    types.update((v, _type(v.word)) for v in kernel.inputs)
    params = input_ports(kernel, types.__getitem__)
    lines = [
        "#include <ac_float.h>",
        *(["#include <ac_complex.h>"] if complex_words else []),
        "// Numeric ac_float ports, not packed APyFloat bits. Use finite normal",
        "// arithmetic or zero and nonzero divisors. Overflow saturates; zero is unsigned.",
        "",
    ]
    if target == "catapult":
        lines.append("#pragma hls_design top")
    result_type, destinations = output_ports(
        kernel, prefix, params, lambda v: types.get(v) or _type(v.word)
    )
    lines.append(f"{result_type} {kernel.name}({', '.join(params)}) {{")
    names = {v: v.name for v in kernel.inputs}
    zero_constants = set()

    def scalar(op, name, args):
        decl = f"{types[op.result]} {name}"
        if op.opcode == "const":
            lines.extend(_constant(op, name, decl))
            if op.immediate == 0:
                zero_constants.add(op.result)
            return
        if op.opcode in ("fadd", "fsub"):
            # Binary +/- are experimental in HLSLibs. The destination methods
            # use its precision and rounding during alignment and normalization.
            lines.append(f"    {decl};")
            lines.append(f"    {name}.{op.opcode[1:]}({args[0]}, {args[1]});")
            return
        if op.opcode == "complex":
            expr = f"{types[op.result]}({args[0]}, {args[1]})"
        elif op.opcode in ("real", "imag"):
            method = "r" if op.opcode == "real" else "i"
            expr = f"{args[0]}.{method}()"
        elif op.opcode == "from_index":
            expr = f"{types[op.result]}({args[0]})"
        elif op.opcode == "fmul":
            expr = f"{args[0]} * {args[1]}"
        elif op.opcode == "fdiv":
            # AC division truncates to the numerator's fractional width.
            # Preserve enough quotient bits to distinguish a nonzero remainder
            # from a tie, including one normalization shift for ratios below 1.
            lhs, rhs = op.operands
            if rhs in zero_constants:
                raise CompileError("ac_float division by zero", op.location)
            width = op.result.format.man_bits + rhs.format.man_bits + 6
            wide = f"ac_float<{width}, 2, {lhs.format.exp_bits}>"
            expr = f"{wide}({args[0]}) / {args[1]}"
        elif op.opcode in ("fpos", "fcast", "fneg"):
            expr = ("-" if op.opcode == "fneg" else "") + args[0]
        elif op.opcode == "fabs":
            expr = cpp_abs(args[0], types[op.result])
        else:
            raise CompileError(
                f"unsupported ac_float operation: {op.opcode}", op.location
            )
        lines.append(f"    {decl} = {expr};")

    emit_block(kernel, lines, names, prefix, lambda v: _type(v.word), scalar)
    return finish(kernel, lines, destinations, names.__getitem__)
