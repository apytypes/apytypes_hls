"""Vitis HLS C++ emission for signed scalar fixed-point kernels."""

from .ir import CompileError, FixedFormat, Kernel

_BINARY = {"mul": "*", "add": "+", "sub": "-"}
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

_RESERVED = set(
    """
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char
    char8_t char16_t char32_t class compl concept const consteval constexpr
    constinit const_cast continue co_await co_return co_yield decltype default
    delete do double dynamic_cast else enum explicit export extern false float
    for friend goto if inline int long mutable namespace new noexcept not not_eq
    nullptr operator or or_eq private protected public register reinterpret_cast
    requires return short signed sizeof static static_assert static_cast struct
    switch template this thread_local throw true try typedef typeid typename
    union unsigned using virtual void volatile wchar_t while xor xor_eq
    ap_fixed ap_ufixed ap_int ap_uint
""".split()
)


def _type(fmt: FixedFormat) -> str:
    return f"ap_fixed<{fmt.bits}, {fmt.int_bits}>"


def emit_cpp(kernel: Kernel) -> str:
    names = {v: v.name for v in kernel.inputs}
    for name in [kernel.name, *names.values()]:
        if not name.isascii() or name in _RESERVED or "__" in name:
            raise CompileError(f"unsupported C++ identifier: {name}")
    prefix = "v"
    while any(name.startswith(prefix) for name in names.values()):
        prefix += "v"
    params = ", ".join(f"{_type(v.format)} {v.name}" for v in kernel.inputs)
    lines = [
        "#include <ap_fixed.h>",
        "",
        f"{_type(kernel.output.format)} {kernel.name}({params}) {{",
    ]
    for op in kernel.operations:
        args = [names[v] for v in op.operands]
        name = names[op.result] = prefix + op.result.name
        fmt = op.result.format
        decl = f"    {_type(fmt)} {name}"
        if op.opcode in _BINARY:
            expr = f"{args[0]} {_BINARY[op.opcode]} {args[1]}"
        elif op.opcode in ("neg", "pos"):
            expr = ("-" if op.opcode == "neg" else "") + args[0]
        elif op.opcode in ("shl", "shr", "const"):
            # APyFixed shifts move the binary point; never shift the stored word.
            if op.opcode == "const":
                raw = f'ap_uint<{fmt.bits}>("0x{op.immediate:x}")'
            else:
                raw = f"{args[0]}.range()"
            lines.extend([f"{decl};", f"    {name}.range() = {raw};"])
            continue
        elif op.opcode == "cast":
            quant = _QUANTIZATION.get(op.quantization.name)
            overflow = _OVERFLOW.get(op.overflow.name)
            if not quant or not overflow:
                raise CompileError(f"unsupported Vitis {op.label()}", op.location)
            expr = (
                f"ap_fixed<{fmt.bits}, {fmt.int_bits}, {quant}, {overflow}>({args[0]})"
            )
        else:
            raise CompileError(f"unsupported Vitis operation: {op.opcode}", op.location)
        lines.append(f"{decl} = {expr};")
    return "\n".join([*lines, f"    return {names[kernel.output]};", "}", ""])
