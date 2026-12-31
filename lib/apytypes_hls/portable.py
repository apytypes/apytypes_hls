"""Fixed-point C with portable unsigned words or exact-width Clang integers."""

from ._c_common import emit_block, finish, input_ports, output_ports, temporary_prefix
from ._fixed_common import division_shift, integer_rounding
from .ir import (
    ArrayFormat,
    BoolFormat,
    CompileError,
    FloatFormat,
    IndexFormat,
    Kernel,
    Operation,
)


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

    def compare(self, condition, names, location):
        operands = (condition.left, condition.right)
        frac = max(v.format.frac_bits for v in operands)
        width = frac + max(v.format.int_bits for v in operands)
        if width > 64:
            raise CompileError(
                "C comparison alignment requires more than 64 bits", location
            )
        word = 32 if width <= 32 else 64

        def key(v):
            # Align signed values, then flip the carrier sign bit so unsigned
            # comparison has signed ordering. Works for one-bit ports too.
            raw = f"({_uint(word)}){names[v]}"
            signed = _extend(raw, v.format.bits, word)
            aligned = _left(f"({signed})", frac - v.format.frac_bits)
            return f"({aligned} ^ {_hex(1 << (word - 1))})"

        return f"{key(condition.left)} {condition.symbol} {key(condition.right)}"

    def let(self, name: str, expr: str, comment: str = "", *, ctype: str = "") -> str:
        suffix = f"  /* {comment} */" if comment else ""
        self.lines.append(f"    {ctype or _uint(self.word)} {name} = {expr};{suffix}")
        return name

    def divide(self, op: Operation, name: str, args: list[str], *, exact: bool) -> str:
        # Divide unsigned magnitudes, then restore the sign for truncation
        # toward zero. Neither a negative left shift nor signed overflow is
        # defined in C99. _BitInt inputs aren't sign-extended to the carrier.
        x, y = args
        a, b = (v.format.bits for v in op.operands)
        wide = _bitint(op.result.format.bits) if exact else _uint(self.word)
        sx = f"({x} >> {(a if exact else self.word) - 1})"
        sy = f"({y} >> {(b if exact else self.word) - 1})"
        num = self.let(
            name + "_num",
            f"({wide})({sx} ? -{x} : {x}) << {division_shift(op)}",
            ctype=wide,
        )
        den = self.let(
            name + "_den", f"{sy} ? -{y} : {y}", ctype=_bitint(b) if exact else ""
        )
        q = self.let(name + "_quot", f"{den} ? {num} / {den} : 0u", ctype=wide)
        return f"({sx} != {sy}) ? -{q} : {q}"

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
        mode = integer_rounding(op, "C")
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


def _bitint(bits: int) -> str:
    return f"unsigned _BitInt({bits})"


class _BitIntEmitter(_Emitter):
    def expression(self, op: Operation, name: str, args: list[str]) -> str:
        if op.opcode == "const":
            return _hex(op.immediate)
        if op.opcode in ("pos", "shl", "shr"):
            return args[0]
        # _BitInt does not promote like int. Sign-extend *before* arithmetic,
        # including one-bit operands for which signed _BitInt(1) is invalid.
        if op.opcode == "cast":
            raw = f"(uint32_t){args[0]}"
            signed = _extend(raw, op.operands[0].format.bits, self.word)
            return self.cast(op, name, self.let(name + "_src", signed))
        dst = _bitint(op.result.format.bits)
        widened = [
            f"({dst})({_extend(arg, v.format.bits, self.word)})"
            for arg, v in zip(args, op.operands)
        ]
        if op.opcode == "neg":
            return f"-{widened[0]}"
        return super().expression(op, name, widened)


def emit_c(kernel: Kernel, target: str, *, force_c99: bool = False) -> str:
    prefix = temporary_prefix(
        kernel, reserved={"main", "uint32_t", "uint64_t", "_BitInt"}
    )
    widest = 0
    for value, loc in [
        *((v, None) for v in kernel.inputs),
        *((op.result, op.location) for op in kernel.scalar_operations()),
    ]:
        if isinstance(value.format, IndexFormat):
            continue
        if isinstance(value.word, FloatFormat):
            raise CompileError(
                f"{target}: no bit-exact floating-point lowering for {value}", loc
            )
        if value.word.bits > 64:
            raise CompileError(
                f"{target}: {value} needs {value.word.bits} bits; C backend supports at most 64",
                loc,
            )
        widest = max(widest, value.word.bits)
    bitint = target == "dynamatic" and widest <= 32 and not force_c99
    ctype = _bitint if bitint else _uint
    emitter = _BitIntEmitter(32) if bitint else _Emitter(32 if widest <= 32 else 64)

    def port(fmt):
        if isinstance(fmt, IndexFormat):
            return "long long"
        return "bool" if isinstance(fmt, BoolFormat) else ctype(fmt.bits)

    params = input_ports(kernel, lambda v: port(v.word))
    result_type, destinations = output_ports(
        kernel, prefix, params, lambda v: port(v.word), cpp=False
    )
    lines = [
        f"/* {target}: {kernel.name}.c; ports contain raw two's-complement bits. */",
        "#include <stdint.h>",
        "#include <stdbool.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C"',
        "#endif",
        f"{result_type} {kernel.name}({', '.join(params) or 'void'}) {{",
    ]
    names = {}
    for i, v in enumerate(kernel.inputs):
        if bitint or isinstance(v.format, (BoolFormat, IndexFormat, ArrayFormat)):
            names[v] = v.name
            continue
        raw = f"({_uint(emitter.word)}){v.name}"
        expr = _extend(raw, v.format.bits, emitter.word)
        names[v] = emitter.let(f"{prefix}in{i}", expr, f"{v.name}: {v.format}")

    def scalar(op, name, args):
        # from_index first produces an exact Q(bits,0) integer. Assignment
        # to an unsigned carrier gives its two's-complement representation.
        if op.opcode == "from_index":
            expr = args[0]
        elif op.opcode == "div":
            expr = emitter.divide(op, name, args, exact=bitint)
        elif op.opcode == "abs":
            # Unsigned negation fits even for the minimum input: its
            # magnitude needs all the input bits, but not the new sign bit.
            sign = op.operands[0].format.bits - 1
            expr = f"({args[0]} >> {sign}) ? -{args[0]} : {args[0]}"
        else:
            expr = emitter.expression(op, name, args)
        emitter.let(
            name,
            expr,
            f"{op.label()} : {op.result.format}",
            ctype=_bitint(op.result.format.bits) if bitint else "",
        )

    def load_word(expr, fmt):
        return _extend(f"({_uint(emitter.word)}){expr}", fmt.bits, emitter.word)

    def store_word(expr, fmt):
        return f"{expr} & {_hex((1 << fmt.bits) - 1)}"

    emit_block(
        kernel,
        emitter.lines,
        names,
        prefix,
        lambda v: _bitint(v.format.bits) if bitint else _uint(emitter.word),
        scalar,
        emitter.compare,
        memory_type=lambda v: port(v.word),
        load_word=None if bitint else load_word,
        store_word=None if bitint else store_word,
    )

    def output(v):
        result = names[v]
        out = v.format
        if (
            not isinstance(out, (BoolFormat, IndexFormat, ArrayFormat))
            and not bitint
            and out.bits < emitter.word
        ):
            result += f" & {_hex((1 << out.bits) - 1)}"
        return result

    return finish(kernel, [*lines, *emitter.lines], destinations, output)
