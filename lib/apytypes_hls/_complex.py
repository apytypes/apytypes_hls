"""Lower complex arithmetic without committing every target to the same ABI."""

from dataclasses import replace

from apytypes import OverflowMode, QuantizationMode

from .ir import (
    ARITHMETIC,
    COMPLEX_OPS,
    ArrayFormat,
    CheckBound,
    Comparison,
    CompileError,
    ComplexFixedFormat,
    ComplexFloatFormat,
    ComplexFormat,
    FixedFormat,
    FloatFormat,
    For,
    If,
    Kernel,
    Operation,
    Region,
    Store,
    Value,
    _map_tuple,
    scalar_format,
)


def has_complex(kernel, kind=ComplexFormat):
    return any(isinstance(v.word, kind) for v in kernel.inputs) or any(
        isinstance(op.result.word, kind) for op in kernel.scalar_operations()
    )


def _float_arithmetic(op, operands, re, im, temp):
    """Keep the individual rounding boundaries of APyCFloat arithmetic."""
    loc = op.location
    a, b = operands[0]
    if op.opcode == "conj":
        yield Operation("fpos", (a,), re, loc)
        yield Operation("fneg", (b,), im, loc)
    elif op.opcode in ("fpos", "fneg", "fcast", "fadd", "fsub"):
        for dst, args in zip((re, im), zip(*operands)):
            yield replace(op, result=dst, operands=args)
    elif op.opcode == "fmul":
        c, d = operands[1]
        ac, bd, ad, bc = (temp(s) for s in ("ac", "bd", "ad", "bc"))
        for x, y, dst in ((a, c, ac), (b, d, bd), (a, d, ad), (b, c, bc)):
            yield replace(op, operands=(x, y), result=dst)
        yield replace(op, opcode="fsub", operands=(ac, bd), result=re)
        yield replace(op, opcode="fadd", operands=(ad, bc), result=im)
    elif op.opcode == "fdiv":
        yield from _float_division(op, (*operands[0], *operands[1]), re, im, temp)
    else:
        raise CompileError(
            f"unsupported complex floating-point operation: {op.opcode}", loc
        )


def _float_division(op, args, re, im, temp):
    """Divide by a ratio of components rather than potentially overflowing squares."""
    loc = op.location
    promoted = []
    for suffix, src in zip("abcd", args):
        if src.format != re.format:
            dst = temp(suffix)
            yield replace(op, opcode="fcast", operands=(src,), result=dst)
            src = dst
        promoted.append(src)
    a, b, c, d = promoted
    zero = temp("zero")
    yield Operation("const", (), zero, loc, immediate=0)

    def magnitude(x, dst):
        neg = Value(dst.name + "_neg", dst.format)
        return If(
            Comparison(x, "<", zero),
            Region((Operation("fneg", (x,), neg, loc),), (neg,)),
            Region((), (x,)),
            (dst,),
            loc,
        )

    abs_c, abs_d = temp("abs_c"), temp("abs_d")
    yield magnitude(c, abs_c)
    yield magnitude(d, abs_d)
    dominant = Comparison(abs_c, ">=", abs_d)
    major, minor = temp("major"), temp("minor")
    yield If(dominant, Region((), (c, d)), Region((), (d, c)), (major, minor), loc)

    def binary(code, x, y, dst):
        return replace(op, opcode=code, operands=(x, y), result=dst)

    # Share the ratio and three products across the two orientations.
    ratio, ar, br, mr = (temp(s) for s in ("ratio", "ar", "br", "mr"))
    nr, ni, den = (temp(s) for s in ("nr", "ni", "den"))

    def orientation(suffix, real, imag, divisor):
        outputs = tuple(temp(s + suffix) for s in ("nr", "ni", "den"))
        return Region(
            (
                binary("fadd", *real, outputs[0]),
                binary("fsub", *imag, outputs[1]),
                binary("fadd", *divisor, outputs[2]),
            ),
            outputs,
        )

    regular = Region(
        (
            binary("fdiv", minor, major, ratio),
            binary("fmul", a, ratio, ar),
            binary("fmul", b, ratio, br),
            binary("fmul", minor, ratio, mr),
            If(
                dominant,
                orientation("_c", (a, br), (b, ar), (c, mr)),
                orientation("_d", (ar, b), (br, a), (mr, d)),
                (nr, ni, den),
                loc,
            ),
        ),
        (nr, ni, den),
    )
    # APyTypes uses the signed real zero for both component divisions.
    # For an unordered divisor, NaN / NaN yields the canonical positive
    # NaN without embedding a non-finite constant in finite-only targets.
    selected = tuple(temp(s) for s in ("x", "y", "z"))
    branch = If(
        Comparison(major, "==", zero), Region((), (a, b, c)), regular, selected, loc
    )
    for suffix, component in (("d", d), ("c", c)):
        outputs = tuple(temp(s + suffix) for s in ("x", "y", "z"))
        branch = If(
            Comparison(component, "==", component),
            Region((branch,), selected),
            Region((), (component,) * 3),
            outputs,
            loc,
        )
        selected = outputs
    yield branch
    x, y, z = selected
    yield binary("fdiv", x, z, re)
    yield binary("fdiv", y, z, im)


def _guard_negation(operations, extended):
    """Keep the internal sign bit APyTypes can expose after scalar negation.

    In 0.5.1, -min has the same *declared* bits as min, but can behave
    as a positive value in subsequent expressions. Keep a wide SSA value
    for arithmetic consumers and a declared-width copy for ports, storage
    and region yields. Casts and bit reinterpretations end the extra precision.
    """

    def numeric(v):
        return extended.get(v, v)

    for op in operations:
        if isinstance(op, If) and isinstance(op.condition, Comparison):
            c = op.condition
            yield replace(
                op, condition=Comparison(numeric(c.left), c.symbol, numeric(c.right))
            )
            continue
        if not isinstance(op, Operation):
            yield op
            continue
        fmt = op.result.format
        code = op.opcode
        args = tuple(map(numeric, op.operands))
        if code == "neg" and isinstance(fmt, ComplexFixedFormat):
            # At a limb boundary even the native negation wraps. Probe
            # the library, not the sample, to distinguish the two cases.
            minimum = fmt.from_bits(1 << (fmt.component.bits - 1))
            if (-minimum).is_identical(minimum):
                yield op
                continue
            zero = Value(op.result.name + "_zero", fmt)
            yield Operation("const", (), zero, op.location, immediate=0)
            code, args = "sub", (zero, *args)
        elif args == op.operands or code in ("shl", "shr", "array", "rom"):
            yield op
            continue
        elif code == "complex":
            # Real-to-complex promotion pairs the real part with a zero
            # of the same format, including any extra internal bit.
            zero = Value(op.result.name + "_zero", args[0].format)
            yield Operation("const", (), zero, op.location, immediate=0)
            args = (args[0], zero)
        elif code == "div" or (code not in ARITHMETIC and code not in COMPLEX_OPS):
            yield replace(op, operands=args)
            continue

        fn = ARITHMETIC.get(code) or COMPLEX_OPS[code]
        wide_fmt = scalar_format(fn(*(v.format.from_bits(0) for v in args)))
        if wide_fmt == fmt:
            yield replace(op, opcode=code, operands=args)
            continue
        wide = Value(op.result.name + "_guard", wide_fmt)
        extended[op.result] = wide
        yield replace(op, opcode=code, operands=args, result=wide)
        yield Operation(
            "cast",
            (wide,),
            op.result,
            op.location,
            quantization=QuantizationMode.TRN,
            overflow=OverflowMode.WRAP,
        )


def lower_complex(
    kernel: Kernel, *, split: bool, native_arithmetic=False, multiplication="4m"
) -> Kernel:
    """Split all SSA bindings, or retain complex storage and project at each op.

    Only Algorithmic C has widening binary operators. For packed XLS words
    and std::complex, explicitly compute full-width real intermediates.
    """
    if not has_complex(kernel):
        return kernel
    if multiplication == "3m" and has_complex(kernel, ComplexFloatFormat):
        raise CompileError("3m changes complex floating-point rounding; use 4m")
    ports = {v.name: v for v in kernel.inputs}
    taken = {*ports, kernel.name}
    pairs = {}
    extended = {}

    def parts(v):
        if v not in pairs:
            fmt = v.word.component
            if isinstance(v.format, ArrayFormat):
                fmt = ArrayFormat(fmt, v.format.shape)
            names = []
            for suffix in ("re", "im"):
                name = f"{v.name}_{suffix}"
                if v.name in ports:
                    while name in taken:
                        name += "x"
                    taken.add(name)
                names.append(Value(name, fmt))
            pairs[v] = tuple(names)
        return pairs[v]

    def expand(v):
        return parts(v) if split and isinstance(v.word, ComplexFormat) else (v,)

    def flatten(values):
        return tuple(part for v in values for part in expand(v))

    def region(body):
        return Region(tuple(block(body.operations)), flatten(body.outputs))

    def block(operations):
        for op in _guard_negation(operations, extended):
            if isinstance(op, If):
                yield replace(
                    op,
                    results=flatten(op.results),
                    then_body=region(op.then_body),
                    else_body=region(op.else_body),
                )
            elif isinstance(op, For):
                yield replace(
                    op,
                    initial=flatten(op.initial),
                    arguments=flatten(op.arguments),
                    results=flatten(op.results),
                    body=region(op.body),
                )
            elif isinstance(op, CheckBound):
                yield replace(op, test=region(op.test))
            elif isinstance(op, Store):
                for mem, value in zip(expand(op.memory), expand(op.value), strict=True):
                    yield replace(op, memory=mem, value=value)
            elif op.opcode in ("real", "imag") and split:
                src = parts(op.operands[0])[op.opcode == "imag"]
                code = "fpos" if isinstance(src.format, FloatFormat) else "pos"
                yield replace(op, opcode=code, operands=(src,))
            elif not isinstance(op.result.word, ComplexFormat):
                yield op
            elif isinstance(op.result.format, ArrayFormat) or op.opcode == "load":
                for i, result in enumerate(expand(op.result)):
                    operands = tuple(
                        parts(v)[i]
                        if split and isinstance(v.word, ComplexFormat)
                        else v
                        for v in op.operands
                    )
                    yield replace(op, result=result, operands=operands)
            elif not split and (
                op.opcode == "complex"
                or (
                    native_arithmetic
                    and isinstance(op.result.word, ComplexFixedFormat)
                    and op.opcode in ("add", "sub", "mul", "conj")
                )
            ):
                yield op
            else:
                yield from arithmetic(op)

    def arithmetic(op):
        loc = op.location
        code = op.opcode
        result = op.result
        re, im = parts(result)
        fmt = re.format

        def temp(suffix, word=fmt):
            return Value(f"{result.name}_{suffix}", word)

        def cast(src, dst):
            return Operation(
                "cast",
                (src,),
                dst,
                loc,
                quantization=QuantizationMode.TRN,
                overflow=OverflowMode.WRAP,
            )

        if code == "const":
            raw = op.immediate
            yield replace(op, result=re, immediate=raw & ((1 << fmt.bits) - 1))
            yield replace(op, result=im, immediate=raw >> fmt.bits)
        elif code == "complex":
            for src, dst in zip(op.operands, (re, im)):
                yield Operation(
                    "fpos" if isinstance(fmt, FloatFormat) else "pos", (src,), dst, loc
                )
        else:
            operands = []
            for i, value in enumerate(op.operands):
                if split:
                    operands.append(parts(value))
                else:
                    x, y = (
                        temp(f"{i}_{part}", value.format.component)
                        for part in ("real", "imag")
                    )
                    yield Operation("real", (value,), x, loc)
                    yield Operation("imag", (value,), y, loc)
                    operands.append((x, y))
            a, b = operands[0]
            if isinstance(fmt, FloatFormat):
                yield from _float_arithmetic(op, operands, re, im, temp)
            elif code in ("mul", "div"):
                c, d = operands[1]
                # Division multiplies by the conjugate. Change the signs
                # in the adders, rather than negating a minimum-width d.
                divide = code == "div"
                product = FixedFormat(
                    a.format.int_bits + c.format.int_bits,
                    a.format.frac_bits + c.format.frac_bits,
                )
                full = wider(product)
                real = temp("num_re", full) if divide else re
                imag = temp("num_im", full) if divide else im
                if multiplication == "3m":
                    cd = temp("cd", wider(c.format))
                    ab = temp("ab", wider(a.format))
                    ba = temp("ba", wider(a.format))
                    yield Operation("sub" if divide else "add", (c, d), cd, loc)
                    yield Operation("add", (a, b), ab, loc)
                    yield Operation("sub", (b, a), ba, loc)
                    p, q, r = (temp(s, full) for s in ("p", "q", "r"))
                    yield Operation("mul", (a, cd), p, loc)
                    yield Operation("mul", (ab, d), q, loc)
                    yield Operation("mul", (ba, c), r, loc)
                    # The exact components fit in full despite the extra
                    # carry bit on the final adders.
                    combine = "add" if divide else "sub"
                    for op_name, rhs, dst in ((combine, q, real), ("add", r, imag)):
                        wide = Value(dst.name + "_wide", wider(full))
                        yield Operation(op_name, (p, rhs), wide, loc)
                        yield cast(wide, dst)
                else:
                    ac, bd, ad, bc = (
                        temp(s, product) for s in ("ac", "bd", "ad", "bc")
                    )
                    yield Operation("mul", (a, c), ac, loc)
                    yield Operation("mul", (b, d), bd, loc)
                    yield Operation("add" if divide else "sub", (ac, bd), real, loc)
                    yield Operation("mul", (a, d), ad, loc)
                    yield Operation("mul", (b, c), bc, loc)
                    yield Operation("sub" if divide else "add", (bc, ad), imag, loc)
                if divide:
                    square = FixedFormat(2 * c.format.int_bits, 2 * c.format.frac_bits)
                    cc, dd = temp("cc", square), temp("dd", square)
                    den = temp("den", wider(square))
                    yield Operation("mul", (c, c), cc, loc)
                    yield Operation("mul", (d, d), dd, loc)
                    yield Operation("add", (cc, dd), den, loc)
                    # Scale by the original divisor's component width, not
                    # the width of the sum of squares. Derive it from the
                    # result binary point so negation guard bits don't count.
                    shift = fmt.frac_bits + den.format.frac_bits - full.frac_bits
                    quotient = FixedFormat(
                        full.int_bits + den.format.frac_bits + 1, fmt.frac_bits
                    )
                    for numerator, dst in ((real, re), (imag, im)):
                        wide = Value(dst.name + "_quot", quotient)
                        yield Operation(
                            "div", (numerator, den), wide, loc, immediate=shift
                        )
                        yield cast(wide, dst)
            elif code == "conj":
                yield cast(a, re)
                yield Operation("neg", (b,), im, loc)
            elif code == "neg":
                # APyFixed negation grows, APyCFixed scalar negation wraps.
                for src, dst in ((a, re), (b, im)):
                    wide = Value(
                        dst.name + "_wide", FixedFormat(fmt.int_bits + 1, fmt.frac_bits)
                    )
                    yield Operation("neg", (src,), wide, loc)
                    yield cast(wide, dst)
            elif code in ("add", "sub", "cast", "pos", "shl", "shr"):
                for dst, args in zip((re, im), zip(*operands)):
                    yield replace(op, result=dst, operands=args)
            else:
                raise CompileError(
                    f"unsupported complex fixed-point operation: {code}", loc
                )
        if not split:
            yield Operation("complex", (re, im), result, loc)

    def wider(f):
        return FixedFormat(f.int_bits + 1, f.frac_bits)

    def output(v):
        return parts(v) if split and isinstance(v.word, ComplexFormat) else v

    return replace(
        kernel,
        inputs=flatten(kernel.inputs),
        operations=tuple(block(kernel.operations)),
        output=_map_tuple(kernel.output, output),
        memory_directives=tuple(
            replace(d, port=v.name)
            for d in kernel.memory_directives
            for v in expand(ports[d.port])
        ),
    )
