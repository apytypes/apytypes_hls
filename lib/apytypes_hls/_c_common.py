"""Names and structured control flow shared by the C and C++ exporters."""

from .ir import (
    BoolFormat,
    Comparison,
    CompileError,
    FloatFormat,
    If,
    Kernel,
    Operation,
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


def _comparison(condition, names, location):
    a, b = names[condition.left], names[condition.right]
    if condition.symbol == "!=" and isinstance(condition.left.format, FloatFormat):
        # APyFloat's != is ordered: NaNs compare false, unlike C !=.
        return f"{a} < {b} || {a} > {b}"
    return f"{a} {condition.symbol} {b}"


def emit_block(kernel, lines, names, prefix, ctype, scalar, compare=_comparison):
    """Share control and parallel assignments; delegate numeric code to the target."""

    def predicate(test, location):
        if isinstance(test, Value):
            return names[test]
        if isinstance(test.left.format, BoolFormat):
            return _comparison(test, names, location)
        return compare(test, names, location)

    def declare(v, init=""):
        names[v] = prefix + v.name
        suffix = f" = {init}" if init else ""
        kind = "bool" if isinstance(v.format, BoolFormat) else ctype(v)
        lines.append(f"    {kind} {names[v]}{suffix};")

    def boolean_expr(op):
        if op.opcode == "const":
            return "true" if op.immediate else "false"
        if op.opcode == "not":
            return f"!{names[op.operands[0]]}"
        a, b = op.operands
        return predicate(Comparison(a, op.opcode, b), op.location)

    def region(body, results, arguments=()):
        start = len(lines)
        # Snapshot all arguments before writing any result (e.g. swaps).
        for arg, v in zip(arguments, results):
            declare(arg, names[v])
        block(body.operations)
        for result, src in zip(results, body.outputs):
            lines.append(f"    {names[result]} = {names[src]};")
        for i in range(start, len(lines)):
            lines[i] = "    " + lines[i]

    def block(ops):
        for op in ops:
            if isinstance(op, Operation):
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
                region(op.body, op.results, op.arguments)
                lines.append("    }")

    block(kernel.operations)
