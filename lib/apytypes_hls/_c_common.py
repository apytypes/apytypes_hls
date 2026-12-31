"""Names and structured control flow shared by the C and C++ exporters."""

from .ir import (
    ArrayFormat,
    BoolFormat,
    CheckBound,
    Comparison,
    CompileError,
    FloatFormat,
    If,
    IndexFormat,
    Kernel,
    Operation,
    Store,
    Value,
)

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
    restrict _Alignas _Alignof _Atomic _Bool _Complex _Generic _Imaginary
    _Noreturn _Static_assert _Thread_local
""".split()
)


def temporary_prefix(kernel: Kernel, *, reserved: set[str]) -> str:
    """Keep the external names and allocate a disjoint namespace for temporaries."""
    for v in (*kernel.inputs, *kernel.outputs):
        if isinstance(v.format, IndexFormat) and v.format.bits > 64:
            raise CompileError(f"C/C++ integer port {v} exceeds signed 64-bit range")
    names = [kernel.name, *(v.name for v in kernel.inputs)]
    for name in names:
        if (
            not name.isascii()
            or not name.isidentifier()
            or name in _RESERVED
            or name in reserved
            or "__" in name
        ):
            raise CompileError(f"unsupported C/C++ identifier: {name}")
    prefix = "v"
    while any(name.startswith(prefix) for name in names):
        prefix += "v"
    return prefix


def cpp_abs(arg: str, result_type: str) -> str:
    # Unary minus can widen. Give both arms the same type instead of
    # relying on implicit conversions between different HLS widths.
    return f"{arg} < 0 ? {result_type}(-{arg}) : {result_type}({arg})"


def _dimensions(fmt):
    return "".join(f"[{n}]" for n in fmt.shape) if isinstance(fmt, ArrayFormat) else ""


def input_ports(kernel, port, *, vitis=False):
    """Keep array dimensions visible to interface inference, including depth."""
    if kernel.memory_directives and not vitis:
        raise CompileError("explicit memory directives require Vitis")
    written = kernel.written_memories
    params = []
    for v in kernel.inputs:
        const = (
            "const " if isinstance(v.format, ArrayFormat) and v not in written else ""
        )
        params.append(f"{const}{port(v)} {v.name}{_dimensions(v.format)}")
    return params


def output_ports(kernel, prefix, params, port, *, cpp=True, reference=False):
    """Keep scalar returns; flatten tuple leaves to distinct output parameters."""
    multiple = isinstance(kernel.output, tuple)
    if (
        not multiple
        and not reference
        and not isinstance(kernel.output.format, ArrayFormat)
    ):
        return port(kernel.output), ["return"]
    destinations = []
    for i, v in enumerate(kernel.outputs):
        name = f"{prefix}out{i}" if multiple else f"{prefix}out"
        if isinstance(v.format, ArrayFormat):
            params.append(f"{port(v)} {name}{_dimensions(v.format)}")
            destinations.append(name)
            continue
        params.append(f"{port(v)}& {name}" if cpp else f"{port(v)} *{name}")
        destinations.append(f"{name} =" if cpp else f"*{name} =")
    return "void", destinations


def _array_assignment(lines, fmt, dest, source):
    suffix = ""
    indent = "    "
    for dim, n in enumerate(fmt.shape):
        i = f"{dest}_i{dim}"
        lines.append(f"{indent}for (long long {i} = 0; {i} < {n}; ++{i}) {{")
        suffix += f"[{i}]"
        indent += "    "
    rhs = source + suffix if source else "0"
    lines.append(f"{indent}{dest}{suffix} = {rhs};")
    for _ in fmt.shape:
        indent = indent[:-4]
        lines.append(indent + "}")


def finish(kernel, lines, destinations, expression):
    for dest, value in zip(destinations, kernel.outputs):
        if isinstance(value.format, ArrayFormat):
            source = expression(value)
            if source != dest:
                _array_assignment(lines, value.format, dest, source)
        else:
            lines.append(f"    {dest} {expression(value)};")
    return "\n".join([*lines, "}", ""])


def _comparison(condition, names, location):
    a, b = names[condition.left], names[condition.right]
    if condition.symbol == "!=" and isinstance(condition.left.format, FloatFormat):
        # APyFloat's != is ordered: NaNs compare false, unlike C !=.
        return f"{a} < {b} || {a} > {b}"
    return f"{a} {condition.symbol} {b}"


_INDEX_SYMBOLS = {
    "iadd": "+",
    "isub": "-",
    "imul": "*",
    "iand": "&",
    "ior": "|",
    "ixor": "^",
}


def _integer(n, location):
    if not -(1 << 63) <= n < 1 << 63:
        raise CompileError("C/C++ index exceeds signed 64-bit range", location)
    if n == -(1 << 63):
        return "(-9223372036854775807LL - 1LL)"
    return f"{n}LL"


def _index_expr(op, names):
    if op.opcode == "iconst":
        return _integer(op.immediate, op.location)
    if op.opcode == "icast":
        return names[op.operands[0]]
    a, b = (names[v] for v in op.operands)
    if op.opcode in _INDEX_SYMBOLS:
        return f"{a} {_INDEX_SYMBOLS[op.opcode]} {b}"
    # C truncates division toward zero. Python floors, so a nonzero
    # remainder with the wrong sign needs one correction.
    rem = f"({a} % {b})"
    adjust = f"({rem} != 0 && (({a} < 0) != ({b} < 0)))"
    if op.opcode == "ifloordiv":
        return f"{a} / {b} - {adjust}"
    # LLONG_MIN % -1 is undefined even though the remainder is zero.
    return f"{b} == -1 ? 0 : {rem} + ({adjust} ? {b} : 0)"


def emit_block(
    kernel,
    lines,
    names,
    prefix,
    ctype,
    scalar,
    compare=_comparison,
    *,
    load_word=None,
    store_word=None,
    memory_type=None,
):
    """Share control and parallel assignments; delegate numeric code to the target."""
    # A returned local buffer can be written directly into its output port.
    # Input memories retain their identity even when also returned.
    buffers = {
        v: f"{prefix}out{i}" if isinstance(kernel.output, tuple) else f"{prefix}out"
        for i, v in enumerate(kernel.outputs)
        if isinstance(v.format, ArrayFormat) and v not in kernel.inputs
    }

    def predicate(test, location):
        if isinstance(test, Value):
            return names[test]
        if isinstance(test.left.format, (BoolFormat, IndexFormat)):
            return _comparison(test, names, location)
        return compare(test, names, location)

    def declare(v, init=""):
        names[v] = prefix + v.name
        suffix = f" = {init}" if init else ""
        if isinstance(v.format, IndexFormat):
            kind = "long long"
        else:
            kind = "bool" if isinstance(v.format, BoolFormat) else ctype(v)
        lines.append(f"    {kind} {names[v]}{suffix};")

    def boolean_expr(op):
        if op.opcode == "const":
            return "true" if op.immediate else "false"
        if op.opcode == "not":
            return f"!{names[op.operands[0]]}"
        a, b = op.operands
        return predicate(Comparison(a, op.opcode, b), op.location)

    def region(body, results, arguments=(), loop=None, counter=None):
        start = len(lines)
        if loop is not None and loop.induction is not None:
            # Use a normalized trip counter even for descending ranges.
            base = _integer(loop.start, loop.location)
            stride = _integer(loop.step, loop.location)
            _integer((loop.trip_count - 1) * loop.step, loop.location)
            _integer(loop.start + (loop.trip_count - 1) * loop.step, loop.location)
            declare(loop.induction, f"{base} + (long long){counter} * {stride}")
        # Snapshot all arguments before writing any result (e.g. swaps).
        for arg, v in zip(arguments, results):
            declare(arg, names[v])
        block(body.operations)
        for result, src in zip(results, body.outputs):
            lines.append(f"    {names[result]} = {names[src]};")
        if loop is not None and loop.stop is not None:
            lines.append(f"    if ({names[loop.stop]}) break;")
        for i in range(start, len(lines)):
            lines[i] = "    " + lines[i]

    def block(ops):
        for op in ops:
            if isinstance(op, CheckBound):
                continue  # Replay-only assertion, not a hardware operation.
            if isinstance(op, Store):
                dst = names[op.memory] + "".join(f"[{names[i]}]" for i in op.indices)
                src = names[op.value]
                if store_word:
                    src = store_word(src, op.value.format)
                lines.append(f"    {dst} = {src};")
                continue
            if isinstance(op, Operation):
                if op.opcode in ("array", "rom"):
                    v = op.result
                    name = names[v] = prefix + v.name
                    kind = (memory_type or ctype)(v)
                    const = "const " if op.opcode == "rom" else ""
                    items = [
                        store_word(names[x], v.word) if store_word else names[x]
                        for x in op.operands
                    ]
                    for n in reversed(v.format.shape):
                        items = [
                            "{" + ", ".join(items[i : i + n]) + "}"
                            for i in range(0, len(items), n)
                        ]
                    lines.append(
                        f"    {const}{kind} {name}{_dimensions(v.format)} = {items[0]};"
                    )
                    continue
                if op.opcode in ("zeros", "alloc"):
                    v = op.result
                    name = names[v] = buffers.get(v, prefix + v.name)
                    if v not in buffers:
                        kind = (memory_type or ctype)(v)
                        lines.append(f"    {kind} {name}{_dimensions(v.format)};")
                    if op.opcode == "zeros":
                        _array_assignment(lines, v.format, name, None)
                    continue
                if op.opcode == "load":
                    src, *indices = op.operands
                    expr = names[src] + "".join(f"[{names[i]}]" for i in indices)
                    declare(op.result, load_word(expr, src.word) if load_word else expr)
                    continue
                if isinstance(op.result.format, IndexFormat):
                    if op.result.format.bits > 64:
                        raise CompileError(
                            "C/C++ index exceeds signed 64-bit range", op.location
                        )
                    declare(op.result, _index_expr(op, names))
                    continue
                if isinstance(op.result.format, BoolFormat):
                    declare(op.result, boolean_expr(op))
                    continue
                name = names[op.result] = prefix + op.result.name
                scalar(op, name, [names[v] for v in op.operands])
            elif isinstance(op, If):
                for v in op.results:
                    declare(v)
                test = predicate(op.condition, op.location)
                lines.append(f"    if ({test}) {{")
                region(op.then_body, op.results)
                lines.append("    } else {")
                region(op.else_body, op.results)
                lines.append("    }")
            else:
                for i, v in enumerate(op.results):
                    declare(v, names[op.initial[i]] if i < len(op.initial) else "")
                counter = f"{prefix}i{len(lines)}"
                lines.append(
                    f"    for (unsigned long long {counter} = 0; "
                    f"{counter} < {op.trip_count}ULL; ++{counter}) {{"
                )
                region(op.body, op.results, op.arguments, op, counter)
                lines.append("    }")

    block(kernel.operations)
