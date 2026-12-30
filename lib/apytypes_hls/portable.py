"""Bit-exact fixed-point C for the Bambu and Dynamatic frontends.

Every temporary is a sign-extended two's-complement word in an *unsigned*
carrier. Modular arithmetic is defined in C even at the 64-bit boundary.
Only casts discard information; shifts in the source just move the point.
"""

from apytypes import QuantizationMode

from ._c_common import temporary_prefix
from .ir import CompileError, FloatFormat, Kernel, Operation

_TARGETS = ("bambu", "dynamatic")


def _uint(bits: int) -> str:
    return "uint32_t" if bits <= 32 else "uint64_t"


def _hex(value: int) -> str:
    return f"0x{value:x}u"


def _extend(expr: str, bits: int, word: int) -> str:
    """Wrap to bits, then sign-extend without a signed conversion."""
    if bits == word:
        return expr
    sign = _hex(1 << (bits - 1))
    mask = _hex((1 << bits) - 1)
    return f"((({expr}) & {mask}) ^ {sign}) - {sign}"


def _left(expr: str, shift: int) -> str:
    return f"({expr} << {shift})" if shift else expr


class _Emitter:
    def __init__(self, word: int):
        self.word = word
        self.lines: list[str] = []

    def let(self, name: str, expr: str, comment: str = "") -> str:
        suffix = f"  /* {comment} */" if comment else ""
        self.lines.append(f"    {_uint(self.word)} {name} = {expr};{suffix}")
        return name

    def round(self, name: str, x: str, drop: int, mode: str) -> str:
        """Round x / 2**drop via floor plus a possible one-ULP increment."""
        negative = f"({x} >> {self.word - 1})"
        if drop >= self.word:
            # At exactly one word the most negative input is a half-way case.
            if drop > self.word and mode.startswith("TIES_"):
                return self.let(name + "_rounded", "0u")
            floor = f"0u - {negative}"
        else:
            sign = _hex(1 << (self.word - drop - 1))
            floor = f"(({x} >> {drop}) ^ {sign}) - {sign}"
        base = self.let(name + "_floor", floor)
        if mode == "TO_NEG":
            return base
        tail = x if drop >= self.word else f"{x} & {_hex((1 << drop) - 1)}"
        rem = self.let(name + "_rem", tail)
        if mode == "TO_ZERO":
            inc = f"{negative} & ({rem} != 0u)"
        elif mode == "TO_POS":
            inc = f"{rem} != 0u"
        elif mode == "TO_AWAY":
            inc = f"({negative} == 0u) & ({rem} != 0u)"
        else:
            half = _hex(1 << (drop - 1))
            tie = {
                "TIES_POS": "1u",
                "TIES_NEG": "0u",
                "TIES_ZERO": negative,
                "TIES_AWAY": f"({negative} == 0u)",
                "TIES_EVEN": f"({base} & 1u)",
                "TIES_ODD": f"(({base} & 1u) == 0u)",
            }[mode]
            inc = f"({rem} > {half}) | (({rem} == {half}) & {tie})"
        return self.let(name + "_rounded", f"{base} + ({inc})")

    def cast(self, op: Operation, name: str, x: str) -> str:
        src, dst = op.operands[0].format, op.result.format
        # APyTypes gives the fixed and floating spellings the same enum value.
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
            raise CompileError(f"unsupported C {op.label()}", op.location)
        shift = dst.frac_bits - src.frac_bits
        if op.overflow.name == "SAT" and src.bits + shift > 64:
            # APyTypes 0.5.1 can lose the high bits before clamping here.
            raise CompileError(
                "saturating cast requires more than 64 bits before saturation",
                op.location,
            )
        if shift < 0:
            x = self.round(name, x, -shift, mode)
            shift = 0

        # Test saturation *before* scaling up: the shifted result might not
        # fit even the carrier. If no bits fit, only zero is representable.
        fit = dst.bits - shift
        scaled = _left(x, shift) if fit > 0 else "0u"
        if op.overflow.name == "WRAP":
            return _extend(scaled, dst.bits, self.word)
        if fit >= src.bits:
            return scaled
        limit = 1 << (dst.bits - 1)
        minimum = _hex((1 << self.word) - limit)
        maximum = _hex(limit - 1)
        clamp = f"(({x} >> {self.word - 1}) ? {minimum} : {maximum})"
        if fit <= 0:
            return f"({x} != 0u) ? {clamp} : 0u"
        # Adding half the interval maps the signed range onto [0, 2**fit).
        outside = f"({x} + {_hex(1 << (fit - 1))}) >= {_hex(1 << fit)}"
        return f"({outside}) ? {clamp} : {scaled}"

    def expression(self, op: Operation, name: str, args: list[str]) -> str:
        if op.opcode == "const":
            sign = 1 << (op.result.format.bits - 1)
            signed = (op.immediate ^ sign) - sign
            return _hex(signed & ((1 << self.word) - 1))
        if op.opcode == "cast":
            return self.cast(op, name, args[0])
        if op.opcode in ("pos", "shl", "shr"):
            return args[0]
        if op.opcode == "neg":
            return f"0u - {args[0]}"
        if op.opcode == "mul":
            return f"{args[0]} * {args[1]}"
        if op.opcode in ("add", "sub"):
            frac = op.result.format.frac_bits
            lhs, rhs = (
                _left(arg, frac - v.format.frac_bits)
                for arg, v in zip(args, op.operands)
            )
            symbol = "+" if op.opcode == "add" else "-"
            return f"{lhs} {symbol} {rhs}"
        raise CompileError(f"unsupported C operation: {op.opcode}", op.location)


def emit_c(kernel: Kernel, target: str) -> str:
    if target not in _TARGETS:
        raise ValueError(f"unsupported C target: {target}")
    prefix = temporary_prefix(kernel, reserved={"main", "uint32_t", "uint64_t"})
    widest = 0
    for value, loc in [
        *((v, None) for v in kernel.inputs),
        *((op.result, op.location) for op in kernel.operations),
    ]:
        if isinstance(value.format, FloatFormat):
            raise CompileError(
                f"{target}: no bit-exact floating-point lowering for {value}", loc
            )
        if value.format.bits > 64:
            raise CompileError(
                f"{target}: {value} needs {value.format.bits} bits; C backend supports at most 64",
                loc,
            )
        widest = max(widest, value.format.bits)
    emitter = _Emitter(32 if widest <= 32 else 64)
    params = (
        ", ".join(f"{_uint(v.format.bits)} {v.name}" for v in kernel.inputs) or "void"
    )
    out = kernel.output.format
    lines = [
        f"/* {target}: {kernel.name}.c; ports contain raw two's-complement bits. */",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C"',
        "#endif",
        f"{_uint(out.bits)} {kernel.name}({params}) {{",
    ]
    names = {}
    for i, v in enumerate(kernel.inputs):
        raw = f"({_uint(emitter.word)}){v.name}"
        expr = _extend(raw, v.format.bits, emitter.word)
        names[v] = emitter.let(f"{prefix}in{i}", expr, f"{v.name}: {v.format}")
    for op in kernel.operations:
        name = prefix + op.result.name
        expr = emitter.expression(op, name, [names[v] for v in op.operands])
        names[op.result] = emitter.let(name, expr, f"{op.label()} : {op.result.format}")
    result = names[kernel.output]
    if out.bits < emitter.word:
        result += f" & {_hex((1 << out.bits) - 1)}"
    return "\n".join([*lines, *emitter.lines, f"    return {result};", "}", ""])


def emit_project(kernel: Kernel, target: str) -> dict[str, str]:
    """Provide each frontend's source naming convention and RTL invocation."""
    source = emit_c(kernel, target)
    filename = f"{kernel.name}.c"
    script = '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\n'
    if target == "bambu":
        script += f"exec bambu {filename} --top-fname={kernel.name}\n"
    else:
        script += f"""\
: "${{DYNAMATIC_DIR:?Set DYNAMATIC_DIR to the Dynamatic installation root}}"
project=$(pwd)
cd "$DYNAMATIC_DIR"
cat > "$project/run.dyn" <<EOF
set-src $project/{filename}
compile
write-hdl
exit
EOF
exec ./bin/dynamatic --run "$project/run.dyn" --exit-on-failure
"""
    return {filename: source, "run.sh": script}
