"""C arithmetic for Bambu TrueFloat and Dynamatic's native floating-point IP."""

import math

from apytypes import QuantizationMode

from ._c_common import emit_block, finish, input_ports, output_ports, temporary_prefix
from .ir import BoolFormat, CompileError, FloatFormat, IndexFormat, Kernel, Operation

_BINARY = {"fadd": "+", "fsub": "-", "fmul": "*", "fdiv": "/"}


def _literal(op: Operation, ctype: str) -> str:
    fmt = op.result.format
    value = float(fmt.from_bits(op.immediate))
    if not math.isfinite(value) or fmt.from_float(value).to_bits() != op.immediate:
        raise CompileError("floating-point constant not exact in C source", op.location)
    return repr(value) + ("f" if ctype == "float" else "")


def emit_float(kernel: Kernel, target: str, fmt: FloatFormat) -> tuple[str, str]:
    """Return C source together with the required synthesis options."""
    needs_math = any(op.opcode == "fabs" for op in kernel.scalar_operations())
    reserved = {"main", "fabs", "fabsf"} if needs_math else {"main"}
    prefix = temporary_prefix(kernel, reserved=reserved)
    # A TrueFloat specification applies to the whole function, including ports.
    # A wider result type must not silently widen an earlier product.
    rounding = None
    for op in kernel.scalar_operations():
        if isinstance(op.result.format, (BoolFormat, IndexFormat)):
            continue
        if op.result.word != fmt or (
            op.opcode not in ("from_index", "load")
            and any(v.word != fmt for v in op.operands)
        ):
            raise CompileError(
                f"{target}: floating-point export requires one format throughout the kernel",
                op.location,
            )
        if op.quantization is not None:
            mode = QuantizationMode(op.quantization.value).name
            if mode != "TIES_EVEN" and not (target == "bambu" and mode == "TO_ZERO"):
                raise CompileError(f"unsupported {target} {op.label()}", op.location)
            if rounding is not None and mode != rounding:
                raise CompileError(
                    "TrueFloat requires one rounding mode per function", op.location
                )
            rounding = mode
    if any(
        v.word != fmt and not isinstance(v.format, (BoolFormat, IndexFormat))
        for v in kernel.inputs
    ):
        raise CompileError(f"{target}: floating-point ports must all have format {fmt}")

    single = fmt == FloatFormat(8, 23)
    ctype = "float" if single else "double"
    options = ""
    if target == "bambu":
        if fmt.bits > 64 or fmt.exp_bits < 2 or fmt.man_bits < 1:
            raise CompileError(f"unsupported TrueFloat widths: {fmt}")
        rnd = "t" if rounding == "TO_ZERO" else "n"
        # Bambu adds a signed offset; APyTypes subtracts a positive bias.
        spec = f"e{fmt.exp_bits}m{fmt.man_bits}b{-fmt.bias}{rnd}ihs"
        options = f"'--fp-format=@*{spec}' --fp-format-interface --fp-subnormal"
        comment = f"/* Bambu TrueFloat requires {options}. Host C uses {ctype}. */"
    else:
        if not single and fmt != FloatFormat(11, 52):
            raise CompileError(
                f"Dynamatic requires binary32 or binary64 floating-point ports, got {fmt}"
            )
        comment = "/* Dynamatic: verify subnormals and special values against the selected IP. */"

    def port(v):
        if isinstance(v.format, IndexFormat):
            return "long long"
        return "bool" if isinstance(v.format, BoolFormat) else ctype

    params = input_ports(kernel, port)
    result_type, destinations = output_ports(kernel, prefix, params, port, cpp=False)
    lines = [
        comment,
        "#include <stdbool.h>",
        *(["#include <math.h>"] if needs_math else []),
        "#pragma STDC FP_CONTRACT OFF",
        "#ifdef __cplusplus",
        'extern "C"',
        "#endif",
        f"{result_type} {kernel.name}({', '.join(params) or 'void'}) {{",
    ]
    names = {v: v.name for v in kernel.inputs}

    def scalar(op, name, args):
        if op.opcode == "const":
            expr = _literal(op, ctype)
        elif op.opcode == "from_index":
            expr = f"({ctype}){args[0]}"
        elif op.opcode in _BINARY:
            expr = f"{args[0]} {_BINARY[op.opcode]} {args[1]}"
        elif op.opcode in ("fpos", "fcast", "fneg"):
            expr = ("-" if op.opcode == "fneg" else "") + args[0]
        elif op.opcode == "fabs":
            fn = "fabsf" if single else "fabs"
            expr = f"{fn}({args[0]})"
        else:
            raise CompileError(
                f"unsupported {target} operation: {op.opcode}", op.location
            )
        lines.append(f"    {ctype} {name} = {expr};")

    emit_block(kernel, lines, names, prefix, lambda v: ctype, scalar)
    return finish(kernel, lines, destinations, names.__getitem__), options
