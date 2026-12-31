"""Signed Algorithmic C fixed-point code for Bambu and Catapult."""

from apytypes import QuantizationMode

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
from ._fixed_common import check_saturation, division_shift
from .ir import (
    BoolFormat,
    CompileError,
    ComplexFixedFormat,
    FixedFormat,
    FloatingFormat,
    IndexFormat,
    Kernel,
    Operation,
)

_BINARY = {"add": "+", "sub": "-", "mul": "*"}
_OVERFLOW = {"WRAP": "AC_WRAP", "SAT": "AC_SAT"}


def needs_c99(kernel: Kernel) -> bool:
    """Only fall back for directed rounding modes implemented by portable C."""
    return any(
        op.opcode == "cast"
        and QuantizationMode(op.quantization.value).name in ("TO_POS", "TO_AWAY")
        for op in kernel.scalar_operations()
    )


def _type(
    fmt: FixedFormat | ComplexFixedFormat | BoolFormat | IndexFormat, *modes: str
) -> str:
    if isinstance(fmt, ComplexFixedFormat):
        return f"ac_complex<{_type(fmt.component)}>"
    if isinstance(fmt, IndexFormat):
        return "long long"
    if isinstance(fmt, BoolFormat):
        return "bool"
    params = ", ".join((str(fmt.bits), str(fmt.int_bits), "true", *modes))
    return f"ac_fixed<{params}>"


def _cast(op: Operation, arg: str) -> str:
    quant = rounding(op, "ac_fixed")
    overflow = _OVERFLOW.get(op.overflow.name)
    if not overflow:
        raise CompileError(f"unsupported ac_fixed {op.label()}", op.location)
    check_saturation(op)
    return f"{_type(op.result.format, quant, overflow)}({arg})"


def emit_cpp(kernel: Kernel, target: str) -> str:
    """Emit a typed function, preserving the binary point of every result."""
    complex_words = has_complex(kernel)
    prefix = temporary_prefix(
        kernel, reserved=RESERVED | ({"ac_complex"} if complex_words else set())
    )
    uses_fixed = any(isinstance(v.word, FixedFormat) for v in kernel.inputs)
    for op in kernel.scalar_operations():
        uses_fixed |= isinstance(op.result.word, FixedFormat)
        if isinstance(op.result.word, FloatingFormat):
            raise CompileError(
                "ac_fixed cannot export floating-point operations", op.location
            )
    if any(isinstance(v.word, FloatingFormat) for v in kernel.inputs):
        raise CompileError("ac_fixed cannot export floating-point ports")

    lines = ["#include <ac_fixed.h>", ""] if uses_fixed else []
    if complex_words:
        lines = ["#include <ac_fixed.h>", "#include <ac_complex.h>", ""]
    params = input_ports(kernel, lambda v: _type(v.word))
    result_type, destinations = output_ports(
        kernel,
        prefix,
        params,
        lambda v: _type(v.word),
        reference=target == "bambu"
        and bool(kernel.outputs)
        and isinstance(kernel.outputs[0].format, FixedFormat),
    )
    if target == "catapult":
        lines.append("#pragma hls_design top")
    if target == "bambu":
        # A class return adds an unnamed ABI parameter (P0) that Bambu
        # 2024.10 cannot match to a port during interface analysis.
        lines.append('extern "C"')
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
        if op.opcode == "div":
            # Signed slices preserve the raw operands even for negative
            # fractional widths. Scale before dividing, not after truncation.
            a, b = (v.format.bits for v in op.operands)
            wide = f"ac_int<{fmt.bits}, true>"
            lines.extend(
                [
                    f"    {wide} {name}_num = {args[0]}.slc<{a}>(0);",
                    f"    ac_int<{b}, true> {name}_den = {args[1]}.slc<{b}>(0);",
                    f"{decl} = 0;",
                    f"    if ({name}_den != 0)",
                    f"        {name}.set_slc(0, {wide}(({name}_num << {division_shift(op)}) / {name}_den));",
                ]
            )
            return
        if op.opcode == "complex":
            expr = f"{_type(fmt)}({args[0]}, {args[1]})"
        elif op.opcode in ("real", "imag", "conj"):
            method = {"real": "r", "imag": "i", "conj": "conj"}[op.opcode]
            expr = f"{args[0]}.{method}()"
        elif op.opcode == "from_index":
            expr = f"{_type(fmt)}({args[0]})"
        elif op.opcode in _BINARY:
            expr = f"{args[0]} {_BINARY[op.opcode]} {args[1]}"
        elif op.opcode in ("pos", "neg"):
            expr = ("-" if op.opcode == "neg" else "") + args[0]
        elif op.opcode == "abs":
            expr = cpp_abs(args[0], _type(fmt))
        elif op.opcode == "cast":
            expr = _cast(op, args[0])
        else:
            raise CompileError(
                f"unsupported ac_fixed operation: {op.opcode}", op.location
            )
        lines.append(f"{decl} = {expr};")

    emit_block(kernel, lines, names, prefix, lambda v: _type(v.word), scalar)
    return finish(kernel, lines, destinations, names.__getitem__)
