"""Vitis HLS C++ emission for ap_fixed and opt-in ap_float kernels."""

from apytypes import QuantizationMode

from ._c_common import (
    cpp_abs,
    emit_block,
    finish,
    input_ports,
    output_ports,
    temporary_prefix,
)
from ._fixed_common import division_shift
from .ir import (
    BoolFormat,
    CompileError,
    ComplexFixedFormat,
    ComplexFloatFormat,
    ComplexFormat,
    FixedFormat,
    FloatFormat,
    Format,
    IndexFormat,
    Kernel,
    Operation,
)

_BINARY = {"mul": "*", "add": "+", "sub": "-"}
_FLOAT_BINARY = {"fmul": "*", "fadd": "+", "fsub": "-", "fdiv": "/"}
_QUANTIZATION = {
    "TRN": "AP_TRN",
    "TO_NEG": "AP_TRN",
    "TRN_ZERO": "AP_TRN_ZERO",
    "TO_ZERO": "AP_TRN_ZERO",
    "RND": "AP_RND",
    "TIES_POS": "AP_RND",
    "RND_ZERO": "AP_RND_ZERO",
    "TIES_ZERO": "AP_RND_ZERO",
    "RND_INF": "AP_RND_INF",
    "TIES_AWAY": "AP_RND_INF",
    "RND_MIN_INF": "AP_RND_MIN_INF",
    "TIES_NEG": "AP_RND_MIN_INF",
    "RND_CONV": "AP_RND_CONV",
    "TIES_EVEN": "AP_RND_CONV",
}
_OVERFLOW = {"WRAP": "AP_WRAP", "SAT": "AP_SAT"}


def _type(fmt: Format, *modes: str) -> str:
    if isinstance(fmt, ComplexFormat):
        return f"std::complex<{_type(fmt.component)}>"
    if isinstance(fmt, IndexFormat):
        return "long long"
    if isinstance(fmt, BoolFormat):
        return "bool"
    if isinstance(fmt, FloatFormat):
        return f"ap_float<{fmt.bits}, {fmt.exp_bits}>"
    params = ", ".join((str(fmt.bits), str(fmt.int_bits), *modes))
    return f"ap_fixed<{params}>"


def _check_float(
    fmt: FloatFormat, allow_flush_to_zero: bool, op: Operation | None = None
) -> None:
    location = op.location if op else None
    if not allow_flush_to_zero:
        raise CompileError(
            "Vitis floating-point ports and operations require "
            "allow_flush_to_zero=True: ap_float does not preserve subnormals",
            location,
        )
    if op and (op.opcode in _FLOAT_BINARY or op.opcode == "fcast"):
        if op.quantization not in (
            QuantizationMode.TIES_EVEN,
            QuantizationMode.RND_CONV,
        ):
            raise CompileError(
                f"unsupported Vitis {op.label()}: ap_float requires TIES_EVEN",
                location,
            )
    if fmt.bias != (1 << (fmt.exp_bits - 1)) - 1:
        raise CompileError(f"Vitis ap_float requires standard bias: {fmt}", location)
    # UG1399 counts the implicit leading bit in the significand width W - E.
    if not (4 <= fmt.exp_bits <= 16 and 4 <= fmt.man_bits + 1 <= 64):
        raise CompileError(f"unsupported Vitis ap_float widths: {fmt}", location)


def emit_cpp(kernel: Kernel, *, allow_flush_to_zero: bool = False) -> str:
    # Check operations first so failures point at the offending expression.
    formats = set()
    for op in kernel.scalar_operations():
        fmt = op.result.word
        formats.add(type(fmt))
        if isinstance(fmt, ComplexFloatFormat):
            _check_float(fmt.component, allow_flush_to_zero, op)
        if isinstance(fmt, FloatFormat):
            _check_float(fmt, allow_flush_to_zero, op)
    for v in kernel.inputs:
        formats.add(type(v.word))
        if isinstance(v.word, ComplexFloatFormat):
            _check_float(v.word.component, allow_flush_to_zero)
        if isinstance(v.word, FloatFormat):
            _check_float(v.word, allow_flush_to_zero)

    headers = []
    reserved = {"ap_fixed", "ap_ufixed", "ap_int", "ap_uint"}
    if ComplexFixedFormat in formats or ComplexFloatFormat in formats:
        headers.append("#include <complex>")
        reserved.add("std")
    if FixedFormat in formats or ComplexFixedFormat in formats:
        headers.append("#include <ap_fixed.h>")
    if FloatFormat in formats or ComplexFloatFormat in formats:
        reserved.add("ap_float")
        headers.extend(
            [
                "#include <ap_float.h>",
                "// Vitis ap_float flushes subnormal operands and results to zero.",
            ]
        )
    names = {v: v.name for v in kernel.inputs}
    prefix = temporary_prefix(kernel, reserved=reserved)
    params = input_ports(kernel, lambda v: _type(v.word), vitis=True)
    result_type, destinations = output_ports(
        kernel, prefix, params, lambda v: _type(v.word)
    )
    lines = [
        *headers,
        "",
        f"{result_type} {kernel.name}({', '.join(params)}) {{",
    ]

    for d in kernel.memory_directives:
        if d.dim is not None:
            factor = f" factor={d.factor}" if d.factor else ""
            lines.append(
                f"    #pragma HLS ARRAY_PARTITION variable={d.port} type={d.kind}{factor} dim={d.dim}"
            )
        else:
            storage = f" storage_type={d.storage_type}" if d.storage_type else ""
            lines.append(
                f"    #pragma HLS INTERFACE mode={d.kind} port={d.port}{storage}"
            )

    def scalar(op, name, args):
        fmt = op.result.format
        decl = f"    {_type(fmt)} {name}"
        if op.opcode == "complex":
            expr = f"{_type(fmt)}({args[0]}, {args[1]})"
        elif op.opcode in ("real", "imag"):
            expr = f"{args[0]}.{op.opcode}()"
        elif op.opcode in _FLOAT_BINARY:
            # Convert before arithmetic: C++ promotions need not match APyTypes.
            left, right = (
                arg if operand.format == fmt else f"{_type(fmt)}({arg})"
                for arg, operand in zip(args, op.operands)
            )
            expr = f"{left} {_FLOAT_BINARY[op.opcode]} {right}"
        elif op.opcode in ("fcast", "from_index"):
            expr = f"{_type(fmt)}({args[0]})"
        elif op.opcode == "div":
            # range() is unsigned: restore the operand sign before widening.
            a, b = (v.format.bits for v in op.operands)
            lines.extend(
                [
                    f"    ap_int<{fmt.bits}> {name}_num = ap_int<{a}>({args[0]}.range());",
                    f"    ap_int<{b}> {name}_den = {args[1]}.range();",
                    f"{decl} = 0;",
                    f"    if ({name}_den != 0)",
                    f"        {name}.range() = ({name}_num << {division_shift(op)}) / {name}_den;",
                ]
            )
            return
        elif op.opcode in _BINARY:
            expr = f"{args[0]} {_BINARY[op.opcode]} {args[1]}"
        elif op.opcode in ("neg", "pos", "fneg", "fpos"):
            expr = ("-" if op.opcode in ("neg", "fneg") else "") + args[0]
        elif op.opcode == "abs":
            expr = cpp_abs(args[0], _type(fmt))
        elif op.opcode == "fabs":
            lines.append(f"{decl} = {args[0]};")
            lines.append(f"    {name}.bits_ref()[{fmt.bits - 1}] = 0;")
            return
        elif op.opcode in ("shl", "shr", "const"):
            # APyFixed shifts move the binary point; never shift the stored word.
            if op.opcode == "const":
                raw = f'ap_uint<{fmt.bits}>("0x{op.immediate:x}")'
            else:
                raw = f"{args[0]}.range()"
            accessor = "bits_ref" if isinstance(fmt, FloatFormat) else "range"
            lines.extend([f"{decl};", f"    {name}.{accessor}() = {raw};"])
            return
        elif op.opcode == "cast":
            quant = _QUANTIZATION.get(op.quantization.name)
            overflow = _OVERFLOW.get(op.overflow.name)
            if not quant or not overflow:
                raise CompileError(f"unsupported Vitis {op.label()}", op.location)
            expr = f"{_type(fmt, quant, overflow)}({args[0]})"
        else:
            raise CompileError(f"unsupported Vitis operation: {op.opcode}", op.location)
        lines.append(f"{decl} = {expr};")

    emit_block(kernel, lines, names, prefix, lambda v: _type(v.word), scalar)
    return finish(kernel, lines, destinations, names.__getitem__)
