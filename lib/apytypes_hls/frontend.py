"""Specialize Python syntax using formats, never the sample input bits."""

from __future__ import annotations

import ast
import inspect
import operator
import sys
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import apytypes
from apytypes import (
    APyFixed,
    APyFixedCastContext,
    APyFloat,
    APyFloatQuantizationContext,
    OverflowMode,
    QuantizationMode,
    get_float_quantization_mode,
)

from .directives import range as hls_range
from .ir import (
    ARITHMETIC,
    COMPARISONS,
    INDEX_ARITHMETIC,
    BoolFormat,
    Comparison,
    CompileError,
    FixedFormat,
    FloatFormat,
    For,
    Format,
    If,
    IndexFormat,
    Instruction,
    Kernel,
    Operation,
    Region,
    Scalar,
    SourceLocation,
    Value,
    float_binary,
    scalar_format,
)

_COMPARISONS = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}
_BINARY = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.LShift: "shl",
    ast.RShift: "shr",
}
_INDEX_BINARY = {
    ast.Add: "iadd",
    ast.Sub: "isub",
    ast.Mult: "imul",
    ast.FloorDiv: "ifloordiv",
    ast.Mod: "imod",
    ast.BitAnd: "iand",
    ast.BitOr: "ior",
    ast.BitXor: "ixor",
}
_STATIC = {
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}


def _index(value):
    return isinstance(value, Value) and isinstance(value.format, IndexFormat)


def _index_bounds(code, a, b):
    """Conservative interval for an operation on two bounded integers."""
    if code == "imod":
        return (
            IndexFormat(0, b.upper - 1) if b.lower > 0 else IndexFormat(b.lower + 1, 0)
        )
    if code in ("iand", "ior", "ixor"):
        if code == "iand" and max(a.lower, b.lower) >= 0:
            return IndexFormat(0, min(f.upper for f in (a, b) if f.lower >= 0))
        limit = 1 << (max(a.bits, b.bits) - 1)
        return IndexFormat(0 if min(a.lower, b.lower) >= 0 else -limit, limit - 1)
    # Products and quotients (with a divisor interval excluding zero)
    # attain their extrema at the corners, as do sums and differences.
    corners = [
        INDEX_ARITHMETIC[code](x, y)
        for x in (a.lower, a.upper)
        for y in (b.lower, b.upper)
    ]
    return IndexFormat(min(corners), max(corners))


_FLOAT_CONSTRUCTORS = {
    "from_float": APyFloat.from_float,
    "from_number": APyFloat.from_number,
    "from_bits": APyFloat.from_bits,
    "zero": APyFloat.zero,
    "inf": APyFloat.inf,
    "nan": APyFloat.nan,
}
_FLOAT_CASTS = {
    "cast_to_half": (5, 10),
    "cast_to_bfloat16": (8, 7),
    "cast_to_single": (8, 23),
    "cast_to_double": (11, 52),
}
_CONSTRUCTORS = (
    APyFixed,
    APyFixed.from_float,
    APyFloat,
    *_FLOAT_CONSTRUCTORS.values(),
)
_INDEX_CONSTRUCTORS = (
    APyFixed,
    APyFixed.from_float,
    APyFloat.from_float,
    APyFloat.from_number,
)
_SYMBOLS = (
    *_CONSTRUCTORS,
    range,
    hls_range,
    sys.modules[__package__],
    APyFixedCastContext,
    APyFloatQuantizationContext,
    QuantizationMode,
    OverflowMode,
)


@dataclass(frozen=True)
class _CastPolicy:
    quantization: QuantizationMode | None = None
    overflow: OverflowMode | None = None

    def __post_init__(self):
        if self.quantization is not None and not isinstance(
            self.quantization, QuantizationMode
        ):
            raise TypeError("expected a static QuantizationMode")
        if self.overflow is not None and not isinstance(self.overflow, OverflowMode):
            raise TypeError("expected a static OverflowMode")

    def resolve(self, outer: _CastPolicy) -> _CastPolicy:
        return _CastPolicy(
            outer.quantization if self.quantization is None else self.quantization,
            outer.overflow if self.overflow is None else self.overflow,
        )


def _float_mode(mode: QuantizationMode) -> QuantizationMode:
    if not isinstance(mode, QuantizationMode):
        raise TypeError("expected a static QuantizationMode")
    if mode.name.startswith("STOCH_"):
        raise ValueError("stochastic quantization requires random state")
    return mode


@dataclass(frozen=True)
class _FloatContext:
    quantization: QuantizationMode
    seed: int | None = None

    def __post_init__(self):
        _float_mode(self.quantization)
        # Validate constructor arguments without entering the native context.
        APyFloatQuantizationContext(self.quantization, self.seed)


def compile(
    func: Callable,
    *,
    inputs: Mapping[str, Scalar | Format | type[bool]],
    quantization: QuantizationMode = QuantizationMode.TRN,
    overflow: OverflowMode = OverflowMode.WRAP,
    float_quantization: QuantizationMode | None = None,
) -> Kernel:
    """Build a typed kernel from a Python function without calling it.

    Parameters
    ----------
    func : callable
        Scalar function with readable Python source.
    inputs : mapping
        Map every parameter name to an APyFixed, APyFloat or bool sample,
        or a FixedFormat, FloatFormat or BoolFormat. The type bool is also
        accepted for Boolean ports. Sample values are ignored.
    quantization : :class:`~apytypes.QuantizationMode`, optional
        Entry rounding mode for fixed-point casts.
        Defaults to :attr:`~apytypes.QuantizationMode.TRN`.
    overflow : :class:`~apytypes.OverflowMode`, optional
        Entry overflow mode for fixed-point casts.
        Defaults to :attr:`~apytypes.OverflowMode.WRAP`.
    float_quantization : :class:`~apytypes.QuantizationMode`, optional
        Entry floating-point rounding mode. Defaults to the active APyTypes mode.

    Returns
    -------
    :class:`~apytypes_hls.Kernel`
        Typed operations and their input and output formats.

    Raises
    ------
    :exc:`~apytypes_hls.CompileError`
        If the source is unavailable, the input names do not match, or the
        function uses an unsupported construct.

    Notes
    -----
    With APyTypes 0.5.1, supply non-default fixed-point settings explicitly.
    Inline :class:`~apytypes.APyFixedCastContext` and
    :class:`~apytypes.APyFloatQuantizationContext` blocks override entry
    settings. Explicit cast arguments take precedence over both.
    """
    if not inspect.isfunction(func):
        raise CompileError("expected a Python function")
    try:
        lines, first = inspect.getsourcelines(func)
    except (OSError, TypeError) as exc:
        raise CompileError(
            "function source is unavailable; define it in a Python file"
        ) from exc
    source = textwrap.dedent("".join(lines))
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise CompileError("expected a synchronous function definition")
    definition = tree.body[0]
    if definition.name != func.__name__:
        raise CompileError("function name does not match source")
    args = definition.args
    if args.vararg or args.kwarg:
        raise CompileError("variadic arguments are not supported")
    names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if set(inputs) != set(names):
        raise CompileError(f"expected inputs {names}, got {list(inputs)}")
    params = []
    for name in names:
        sample = inputs[name]
        if sample is bool:
            fmt = BoolFormat()
        elif isinstance(sample, (APyFixed, APyFloat, bool)):
            fmt = scalar_format(sample)
        else:
            fmt = sample
        if not isinstance(fmt, (FixedFormat, FloatFormat, BoolFormat)):
            raise CompileError(
                f"{name} must be an APyFixed, APyFloat, bool, FixedFormat, FloatFormat or BoolFormat"
            )
        params.append(Value(name, fmt))
    if quantization is None or overflow is None:
        raise CompileError("both entry cast policies must be specified")
    if float_quantization is None:
        float_quantization = get_float_quantization_mode()
    elif not isinstance(float_quantization, QuantizationMode):
        raise CompileError("float_quantization must be a QuantizationMode")
    frontend = _Frontend(
        func,
        first,
        lines,
        source,
        params,
        _CastPolicy(quantization, overflow),
        float_quantization,
    )
    flow = frontend.block(definition.body)
    result = flow.value
    if flow.returned is not True or not isinstance(result, Value) or _index(result):
        raise frontend.error(
            definition, "expected an APyFixed, APyFloat or bool return value"
        )
    return Kernel(definition.name, tuple(params), tuple(frontend.ops), result)


def _has_exit(stmt):
    """Does a path leave this block before reaching a common continuation?"""
    if isinstance(stmt, (ast.Break, ast.Continue, ast.Return)):
        return True
    if isinstance(stmt, ast.If):
        return any(_has_exit(s) for s in stmt.body + stmt.orelse)
    if isinstance(stmt, ast.With):
        return any(_has_exit(s) for s in stmt.body)
    # A nested loop handles its own exits and propagates any return flag.
    return False


@dataclass(frozen=True)
class _Flow:
    """Which continuations are disabled, either statically or by an SSA flag."""

    skip: bool | Value = False  # remainder of this block / iteration
    stop: bool | Value = False  # remaining iterations of this loop
    returned: bool | Value = False  # all enclosing loops and the function tail
    value: Value | int | float | None = None

    def next_iteration(self):
        return _Flow(self.stop, self.stop, self.returned, self.value)

    def after_loop(self):
        return _Flow(self.returned, self.returned, self.returned, self.value)


class _Frontend(ast.NodeVisitor):
    def __init__(self, func, first, lines, source, params, policy, float_mode):
        self.filename = func.__code__.co_filename
        self.first = first
        self.lines = lines
        self.source_lines = source.splitlines()
        self.policy = policy
        self.float_mode = float_mode
        closure = inspect.getclosurevars(func)
        self.constants = {**closure.builtins, **closure.globals, **closure.nonlocals}
        self.env = {v.name: v for v in params}
        self.ops: list[Instruction] = []
        self.next_id = 0

    def location(self, node):
        original = self.lines[node.lineno - 1]
        # AST columns count UTF-8 bytes in the dedented source.
        line = self.source_lines[node.lineno - 1]
        indent = len(original.rstrip("\r\n")) - len(line)
        column = indent + len(line.encode()[: node.col_offset].decode()) + 1
        return SourceLocation(self.filename, self.first + node.lineno - 1, column)

    def error(self, node, message):
        return CompileError(message, self.location(node))

    def visit(self, node):
        try:
            return super().visit(node)
        except CompileError:
            raise
        except (TypeError, ValueError, ArithmeticError, RuntimeError) as exc:
            raise self.error(node, str(exc)) from exc

    def generic_visit(self, node):
        raise self.error(node, f"unsupported syntax: {type(node).__name__}")

    def fresh(self, fmt):
        result = Value(str(self.next_id), fmt)
        self.next_id += 1
        return result

    def emit(self, node, opcode, operands, prototype, **attrs):
        result = self.fresh(scalar_format(prototype))
        self.ops.append(
            Operation(opcode, operands, result, self.location(node), **attrs)
        )
        return result

    def constant(self, node, value):
        return self.emit(node, "const", (), value, immediate=value.to_bits())

    def index_operand(self, node, value, ops):
        if _index(value):
            return value
        if type(value) is not int:
            raise self.error(node, "expected an integer index")
        result = self.fresh(IndexFormat(value, value))
        ops.append(
            Operation("iconst", (), result, self.location(node), immediate=value)
        )
        return result

    def index_binary(self, node, code, left, right):
        a = self.index_operand(node, left, self.ops)
        b = self.index_operand(node, right, self.ops)
        if code in ("ifloordiv", "imod") and b.format.lower <= 0 <= b.format.upper:
            raise self.error(node, "index divisor may be zero")
        result = self.fresh(_index_bounds(code, a.format, b.format))
        self.ops.append(Operation(code, (a, b), result, self.location(node)))
        return result

    def from_index(self, node, index, fmt, *, exact=False):
        """Arithmetic converts like a Python integer; comparisons must not wrap."""
        if isinstance(fmt, FixedFormat):
            # First represent the signed integer exactly, then use the same
            # truncation and wrap as APyFixed.from_float(int, ...).
            source = FixedFormat(index.format.bits, 0)
            value = self.emit(node, "from_index", (index,), source.from_bits(0))
            if exact or source == fmt:
                return value
            return self.cast(
                node,
                value,
                fmt.int_bits,
                fmt.frac_bits,
                QuantizationMode.TRN,
                OverflowMode.WRAP,
            )
        if exact:
            # A rounded threshold could reverse a comparison.
            magnitude = max(abs(index.format.lower), abs(index.format.upper))
            if (
                magnitude.bit_length() > fmt.man_bits + 1
                or magnitude.bit_length() - 1 > (1 << fmt.exp_bits) - 2 - fmt.bias
            ):
                # Like exact_literal, widen only the comparison operand.
                if magnitude.bit_length() > 53:
                    raise self.error(node, "inexact floating-point index threshold")
                fmt = FloatFormat(11, 52)
        return self.emit(node, "from_index", (index,), fmt.from_bits(0))

    def block(self, statements):
        for i, stmt in enumerate(statements):
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue  # Docstring.
            # Keep the continuation in the live arms of nested guards. In
            # particular, its locals need not exist on the terminating path.
            if isinstance(stmt, ast.If) and _has_exit(stmt):
                tail = statements[i + 1 :]
                branch = ast.If(stmt.test, stmt.body + tail, stmt.orelse + tail)
                return self.visit(ast.copy_location(branch, stmt))
            flow = self.visit(stmt)
            if flow is not None and flow.skip is not False:
                tail = statements[i + 1 :]
                if not tail or flow.skip is True:
                    return flow
                return self.guard(stmt, flow, lambda: self.block(tail))
        return _Flow()

    def guard(self, node, flow, run):
        """Run a continuation only on paths that have not already exited."""
        if flow.skip is False:
            return run()
        if flow.skip is True:
            return flow
        # On the skipped arm the predicate is known to be true. Propagate
        # that fact so two unconditional returns still form a total return.
        skipped = _Flow(
            True,
            True if flow.stop == flow.skip else flow.stop,
            True if flow.returned == flow.skip else flow.returned,
            flow.value,
        )
        return self.merge_paths(
            node, flow.skip, ([], self.env, skipped), self.capture(self.env, run)
        )

    def exact_literal(self, node, number, fmt):
        # Neither comparison thresholds nor branch results should round or
        # wrap just to match the other operand's format.
        value = fmt.from_float(number)
        if value != number:
            if isinstance(fmt, FixedFormat):
                numerator, denominator = number.as_integer_ratio()
                frac = denominator.bit_length() - 1
                bits = numerator.bit_length() + 1
                value = APyFixed(numerator, int_bits=bits - frac, frac_bits=frac)
            else:
                value = APyFloat.from_float(number, 11, 52)
                if value != number:
                    raise self.error(node, "numeric literal is not exact")
        return value

    @staticmethod
    def is_boolean(value):
        return isinstance(value, (bool, Comparison)) or (
            isinstance(value, Value) and isinstance(value.format, BoolFormat)
        )

    def boolean_value(self, node, value, ops):
        """Materialize a predicate when it must be stored, yielded or returned."""
        if isinstance(value, Value):
            return value
        result = self.fresh(BoolFormat())
        if isinstance(value, Comparison):
            op = Operation(
                value.symbol, (value.left, value.right), result, self.location(node)
            )
        else:
            op = Operation(
                "const", (), result, self.location(node), immediate=int(value)
            )
        ops.append(op)
        return result

    def visit_Compare(self, node):
        operands = [node.left, *node.comparators]

        def link(i, left):
            symbol = _COMPARISONS.get(type(node.ops[i]))
            if symbol is None:
                raise self.error(node, "expected a numeric or Boolean comparison")
            rhs = operands[i + 1]
            right = self.visit(rhs)
            if isinstance(right, Comparison) and i + 1 < len(node.ops):
                right = self.boolean_value(rhs, right, self.ops)
            test = self.compare(node, symbol, left, right, operands[i], rhs)
            if i + 1 == len(node.ops):
                return test
            # Reuse the middle expression, not its conversion for this pair.
            return self.short_circuit(node, test, lambda: link(i + 1, right), False)

        return link(0, self.visit(node.left))

    def compare(self, node, symbol, left, right, lhs, rhs):
        if self.is_boolean(left) or self.is_boolean(right):
            if not (self.is_boolean(left) and self.is_boolean(right)):
                raise self.error(node, "cannot compare Boolean and numeric values")
            if isinstance(left, bool) and isinstance(right, bool):
                return COMPARISONS[symbol](left, right)
            left = self.boolean_value(lhs, left, self.ops)
            right = self.boolean_value(rhs, right, self.ops)
            return Comparison(left, symbol, right)
        if type(left) in (int, float) and type(right) in (int, float):
            return COMPARISONS[symbol](left, right)
        if _index(left) or _index(right):
            if _index(left) and isinstance(right, Value) and not _index(right):
                left = self.from_index(lhs, left, right.format, exact=True)
            elif _index(right) and isinstance(left, Value) and not _index(left):
                right = self.from_index(rhs, right, left.format, exact=True)
            else:
                return Comparison(
                    self.index_operand(lhs, left, self.ops),
                    symbol,
                    self.index_operand(rhs, right, self.ops),
                )
        if isinstance(left, Value) and type(right) in (int, float):
            right = self.constant(rhs, self.exact_literal(rhs, right, left.format))
        elif isinstance(right, Value) and type(left) in (int, float):
            left = self.constant(lhs, self.exact_literal(lhs, left, right.format))
        if not isinstance(left, Value) or not isinstance(right, Value):
            raise self.error(node, "expected numeric comparison operands")
        if type(left.format) is not type(right.format):
            raise self.error(node, "mixed APyFixed and APyFloat comparison")
        return Comparison(left, symbol, right)

    def condition(self, node, *, logical=False):
        test = self.visit(node)
        if _index(test) and not logical:
            return Comparison(test, "!=", self.index_operand(node, 0, self.ops))
        if not self.is_boolean(test) and (logical or type(test) not in (int, float)):
            raise self.error(
                node, "expected a Boolean or an explicit scalar comparison"
            )
        return test

    def short_circuit(self, node, test, rest, stop):
        """Only evaluate the suffix when the first predicate is not decisive."""
        if isinstance(test, bool):
            return stop if test == stop else rest()
        ops, _, value = self.capture(self.env, rest)
        if stop:
            return self.merge(node, test, [], ops, [(True, value)])[0]
        return self.merge(node, test, ops, [], [(value, False)])[0]

    def visit_BoolOp(self, node):
        stop = isinstance(node.op, ast.Or)

        def term(i):
            test = self.condition(node.values[i], logical=True)
            if i + 1 == len(node.values):
                return test
            return self.short_circuit(node, test, lambda: term(i + 1), stop)

        return term(0)

    def capture(self, env, run):
        """Compile a region with isolated bindings but globally unique SSA names."""
        outer = self.env, self.ops, self.policy, self.float_mode
        self.env, self.ops = env.copy(), []
        try:
            result = run()
            return self.ops, self.env, result
        finally:
            self.env, self.ops, self.policy, self.float_mode = outer

    def join_format(self, node, a, b):
        if a == b:
            return a
        if isinstance(a, IndexFormat) and isinstance(b, IndexFormat):
            return IndexFormat(min(a.lower, b.lower), max(a.upper, b.upper))
        if isinstance(a, FixedFormat) and isinstance(b, FixedFormat):
            return FixedFormat(
                max(a.int_bits, b.int_bits), max(a.frac_bits, b.frac_bits)
            )
        if isinstance(a, FloatFormat) and isinstance(b, FloatFormat):
            # Normal exponents span [1-bias, 2**E-2-bias]. Cover both
            # intervals; the wider mantissa also covers both subnormal grids.
            bias = max(a.bias, b.bias)
            highest = max((1 << f.exp_bits) - 2 - f.bias for f in (a, b))
            exp_bits = (highest + bias + 1).bit_length()
            return FloatFormat(exp_bits, max(a.man_bits, b.man_bits), bias)
        raise self.error(node, "cannot merge APyFixed and APyFloat branches")

    def merge(self, node, test, yes, no, pairs):
        """Insert exact conversions at region exits, after branch arithmetic."""
        loc = self.location(node)

        def literal(ops, number, other):
            value = self.exact_literal(node, number, other.format)
            result = self.fresh(scalar_format(value))
            ops.append(Operation("const", (), result, loc, immediate=value.to_bits()))
            return result

        def numeric_index(ops, index, other):
            # Several integer exits can meet before the typed fallback.
            conversions, _, result = self.capture(
                self.env, lambda: self.from_index(node, index, other.format, exact=True)
            )
            ops.extend(conversions)
            return result

        def widen(ops, value, fmt):
            if value.format == fmt:
                return value
            result = self.fresh(fmt)
            if isinstance(fmt, IndexFormat):
                op = Operation("icast", (value,), result, loc)
            elif isinstance(fmt, FixedFormat):
                op = Operation(
                    "cast",
                    (value,),
                    result,
                    loc,
                    quantization=QuantizationMode.TRN,
                    overflow=OverflowMode.WRAP,
                )
            else:
                op = Operation(
                    "fcast",
                    (value,),
                    result,
                    loc,
                    quantization=QuantizationMode.TIES_EVEN,
                )
            ops.append(op)
            return result

        left, right, results = [], [], []
        for a, b in pairs:
            if (
                _index(a)
                and isinstance(b, Value)
                and isinstance(b.format, (FixedFormat, FloatFormat))
            ):
                a = numeric_index(yes, a, b)
            elif (
                _index(b)
                and isinstance(a, Value)
                and isinstance(a.format, (FixedFormat, FloatFormat))
            ):
                b = numeric_index(no, b, a)
            elif _index(a) or _index(b) or (type(a) is int and type(b) is int):
                a = self.index_operand(node, a, yes)
                b = self.index_operand(node, b, no)
            if self.is_boolean(a) or self.is_boolean(b):
                if not (self.is_boolean(a) and self.is_boolean(b)):
                    raise self.error(
                        node, "cannot merge Boolean and non-Boolean branches"
                    )
                a = self.boolean_value(node, a, yes)
                b = self.boolean_value(node, b, no)
            if type(a) in (int, float) and isinstance(b, Value):
                a = literal(yes, a, b)
            if type(b) in (int, float) and isinstance(a, Value):
                b = literal(no, b, a)
            if not isinstance(a, Value) or not isinstance(b, Value):
                raise self.error(node, "expected compatible values on both paths")
            fmt = self.join_format(node, a.format, b.format)
            left.append(widen(yes, a, fmt))
            right.append(widen(no, b, fmt))
            results.append(self.fresh(fmt))
        self.ops.append(
            If(
                test,
                Region(tuple(yes), tuple(left)),
                Region(tuple(no), tuple(right)),
                tuple(results),
                loc,
            )
        )
        return results

    def visit_If(self, node):
        test = self.condition(node.test)
        if not isinstance(test, (Comparison, Value)):
            return self.block(node.body if test else node.orelse)
        return self.merge_paths(
            node,
            test,
            self.capture(self.env, lambda: self.block(node.body)),
            self.capture(self.env, lambda: self.block(node.orelse)),
        )

    def merge_paths(self, node, test, then_path, else_path):
        yes, then_env, a = then_path
        no, else_env, b = else_path
        if a.returned is True and b.returned is True:
            value = self.merge(node, test, yes, no, [(a.value, b.value)])[0]
            return _Flow(True, True, True, value)

        def inactive(ops, value):
            # A result unused on this arm still needs a well-typed SSA yield.
            if not isinstance(value, Value):
                return value
            if _index(value):
                return self.index_operand(node, value.format.lower, ops)
            zero = self.fresh(value.format)
            ops.append(Operation("const", (), zero, self.location(node), immediate=0))
            return zero

        def dead_env(ops, live):
            return {
                name: v if self.env.get(name) == v else inactive(ops, v)
                for name, v in live.items()
            }

        # A returned path does not constrain the surviving locals' formats.
        if a.returned is True:
            then_env = dead_env(yes, else_env)
        if b.returned is True:
            else_env = dead_env(no, then_env)

        # Only definitely assigned locals are visible beyond the join.
        merged = {}
        locals_to_merge = []
        pairs = []
        for name, left in then_env.items():
            if name not in else_env:
                continue
            right = else_env[name]
            if type(left) is type(right) and left == right:
                merged[name] = left
            else:
                locals_to_merge.append(name)
                pairs.append((left, right))

        # A break also skips the current lane; a return does both. Share
        # identical predicates rather than yielding three copies of the flag.
        flags = [(a.skip, b.skip), (a.stop, b.stop), (a.returned, b.returned)]
        flag_slots = {}
        for pair in flags:
            if pair[0] != pair[1] and pair not in flag_slots:
                flag_slots[pair] = len(pairs)
                pairs.append(pair)
        value = a.value if a.value is not None else b.value
        merge_value = a.value != b.value and (
            isinstance(value, Value) or (a.value is not None and b.value is not None)
        )
        if merge_value:
            pairs.append(
                (
                    a.value if a.value is not None else inactive(yes, b.value),
                    b.value if b.value is not None else inactive(no, a.value),
                )
            )
        results = self.merge(node, test, yes, no, pairs)
        merged.update(zip(locals_to_merge, results))
        self.env = merged
        predicates = (
            results[flag_slots[pair]] if pair in flag_slots else pair[0]
            for pair in flags
        )
        return _Flow(*predicates, results[-1] if merge_value else value)

    def visit_IfExp(self, node):
        test = self.condition(node.test)
        if not isinstance(test, (Comparison, Value)):
            return self.visit(node.body if test else node.orelse)
        yes, _, a = self.capture(self.env, lambda: self.visit(node.body))
        no, _, b = self.capture(self.env, lambda: self.visit(node.orelse))
        return self.merge(node, test, yes, no, [(a, b)])[0]

    def visit_Pass(self, node):
        pass

    def loop_range(self, node):
        if not isinstance(node, ast.Call):
            raise self.error(node, "expected a bounded range loop")
        # Resolve by identity, not spelling: never call a shadowed range.
        callee = self.visit(node.func)
        if callee is not range and callee is not hls_range:
            raise self.error(node, "expected range or hls.range")
        args = [self.visit(arg) for arg in node.args]
        if any(type(arg) is not int for arg in args):
            raise self.error(node, "range bounds must be static integers")
        factor = 1
        for kw in node.keywords:
            if callee is not hls_range or kw.arg != "unroll":
                raise self.error(node, "unsupported range keyword")
            factor = self.visit(kw.value)
        return hls_range(*args, unroll=factor), factor

    def visit_For(self, node):
        if not isinstance(node.target, ast.Name):
            raise self.error(node, "expected a simple range loop")
        indices, factor = self.loop_range(node.iter)
        if not indices:
            return self.block(node.orelse)
        target = node.target.id
        nodes = [n for stmt in node.body for n in ast.walk(stmt)]
        names = {
            n.id
            for n in nodes
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        # A break exposes the actual exit index, even if the body never
        # otherwise reads it.
        indexed = any(
            isinstance(n, ast.Break) or (isinstance(n, ast.Name) and n.id == target)
            for n in nodes
        )
        groups, remainder = divmod(len(indices), factor)
        flow = _Flow()
        if groups > 1 and target not in names:
            checkpoint = self.next_id
            try:
                repeated = self.repeat(node, names, groups, factor, indices, indexed)
            except CompileError:
                # With a symbolic index we visit both arms, even when e.g.
                # the first iteration initializes a local used on later ones.
                # Retry concrete iterations before reporting a source error.
                if not indexed:
                    raise
                repeated = None
            if repeated is not None:
                flow = repeated
                if flow.stop == flow.returned or not indexed:
                    self.env[target] = indices[-1]
                indices = indices[len(indices) - remainder :]
            else:
                # Discard names allocated by the speculative group.
                self.next_id = checkpoint
        # Static-only uses (such as format expressions) and changing widths
        # need a distinct specialization per iteration. Also emit any tail.
        for i in indices:
            if flow.stop is True:
                break
            flow = self.guard(node, flow, lambda: self.iteration(node, i))
        if node.orelse:
            if flow.stop is False:
                return self.block(node.orelse)
            if flow.stop is not True:
                exited = flow.after_loop()
                if flow.stop == flow.returned:
                    exited = _Flow(True, True, True, flow.value)
                return self.merge_paths(
                    node,
                    flow.stop,
                    ([], self.env, exited),
                    self.capture(self.env, lambda: self.block(node.orelse)),
                )
        return flow.after_loop()

    def iteration(self, node, index):
        if index is not None:
            self.env[node.target.id] = index
        return self.block(node.body).next_iteration()

    def repeat(self, node, names, groups, factor, indices, indexed):
        env = self.env.copy()
        carried = [k for k, v in env.items() if k in names and isinstance(v, Value)]
        initial = tuple(env[k] for k in carried)
        arguments = tuple(self.fresh(v.format) for v in initial)
        env.update(zip(carried, arguments))
        start, step = indices.start, indices.step * factor
        induction = None
        if indexed:
            last = start + (groups - 1) * step
            induction = self.fresh(IndexFormat(min(start, last), max(start, last)))

        def group():
            flow = _Flow()
            for lane in range(factor):
                index = induction
                if lane and induction is not None:
                    index = self.index_binary(
                        node.target, "iadd", induction, lane * indices.step
                    )
                flow = self.guard(node, flow, lambda: self.iteration(node, index))
                if flow.stop is True:
                    break
            return flow

        ops, end, flow = self.capture(env, group)
        if flow.stop is True:
            # A guaranteed exit in the first group needs no loop.
            return None
        for name in names.intersection(env):
            before, after = env[name], end.get(name)
            if isinstance(before, Value):
                if not isinstance(after, Value) or after.format != before.format:
                    return None
            elif type(before) is not type(after) or before != after:
                return None
        outputs = carried.copy()
        constants = {}
        # A local computed only from the induction variable is still static
        # after the loop. Recover it from the final group without expanding
        # any iterations, so it can e.g. determine a later shift distance.
        final = {}
        # If only a return can stop the loop, every path reaching subsequent
        # statements ran the last iteration. A break makes this index dynamic.
        if induction is not None and flow.stop == flow.returned:
            final[induction] = last
            for op in ops:
                if (
                    isinstance(op, Operation)
                    and _index(op.result)
                    and all(v in final for v in op.operands)
                ):
                    final[op.result] = op.evaluate(*(final[v] for v in op.operands))
        for name, value in end.items():
            if name in names and name not in env:
                if _index(value) and value in final:
                    constants[name] = final[value]
                elif isinstance(value, Value):
                    outputs.append(name)
                else:
                    constants[name] = value
        if induction is not None and flow.stop != flow.returned:
            outputs.append(node.target.id)
        yields = [end[k] for k in outputs]
        for value in (flow.stop, flow.returned, flow.value):
            if isinstance(value, Value) and value not in yields:
                yields.append(value)
        body = Region(tuple(ops), tuple(yields))
        results = tuple(self.fresh(v.format) for v in body.outputs)
        self.ops.append(
            For(
                groups,
                initial,
                arguments,
                body,
                results,
                self.location(node),
                induction,
                start,
                step,
                flow.stop if isinstance(flow.stop, Value) else None,
            )
        )
        self.env.update(constants)
        self.env.update(zip(outputs, results))
        bindings = dict(zip(yields, results))
        stop = bindings.get(flow.stop, flow.stop)
        return _Flow(
            stop,
            stop,
            bindings.get(flow.returned, flow.returned),
            bindings.get(flow.value, flow.value),
        )

    def visit_Break(self, node):
        return _Flow(True, True)

    def visit_Continue(self, node):
        return _Flow(True)

    def visit_Return(self, node):
        value = self.visit(node.value) if node.value else None
        if self.is_boolean(value):
            value = self.boolean_value(node.value, value, self.ops)
        # A numeric literal can take its format from the opposite return.
        if not isinstance(value, Value) and type(value) not in (int, float):
            raise self.error(
                node, "expected an APyFixed, APyFloat or bool return value"
            )
        return _Flow(True, True, True, value)

    def visit_Assign(self, node):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise self.error(node, "expected one local assignment target")
        self.assign(node.targets[0].id, node.value)

    def visit_AnnAssign(self, node):
        if not isinstance(node.target, ast.Name) or node.value is None:
            raise self.error(node, "expected an initialized local variable")
        self.assign(node.target.id, node.value)

    def assign(self, name, expr):
        value = self.visit(expr)
        if isinstance(value, Comparison):
            value = self.boolean_value(expr, value, self.ops)
        self.env[name] = value

    def visit_AugAssign(self, node):
        if not isinstance(node.target, ast.Name) or isinstance(
            node.op, (ast.LShift, ast.RShift)
        ):
            raise self.error(node, "mutating assignments are not supported")
        self.env[node.target.id] = self.binary(
            node, self.visit(node.target), self.visit(node.value)
        )

    def visit_With(self, node):
        outer = self.policy, self.float_mode
        for item in node.items:
            if not isinstance(item.context_expr, ast.Call):
                raise self.error(
                    item.context_expr, "saved cast contexts are not supported"
                )
            context = self.visit(item.context_expr)
            if item.optional_vars:
                raise self.error(
                    item.context_expr, "context bindings are not supported"
                )
            if isinstance(context, _CastPolicy):
                self.policy = context.resolve(self.policy)
            elif isinstance(context, _FloatContext):
                self.float_mode = context.quantization
            else:
                raise self.error(
                    item.context_expr, "expected an APyTypes arithmetic context"
                )
        result = self.block(node.body)
        self.policy, self.float_mode = outer
        return result

    def visit_Name(self, node):
        if node.id in self.env:
            return self.env[node.id]
        if node.id in self.constants:
            value = self.constants[node.id]
            if isinstance(value, (APyFixed, APyFloat)):
                self.env[node.id] = self.constant(node, value)
                return self.env[node.id]
            if (
                type(value) in (bool, int, float, type(None))
                or isinstance(value, (QuantizationMode, OverflowMode))
                or value is apytypes
                or any(value is obj for obj in _SYMBOLS)
            ):
                return value
        raise self.error(node, f"unresolved or unsupported name: {node.id}")

    def visit_Constant(self, node):
        if type(node.value) not in (bool, int, float, type(None)):
            raise self.error(node, "unsupported constant")
        return node.value

    def visit_Attribute(self, node):
        base = self.visit(node.value)
        if base is sys.modules[__package__] and node.attr == "range":
            return hls_range
        if isinstance(base, Value) and not self.is_boolean(base) and not _index(base):
            fields = (
                ("exp_bits", "man_bits", "bias")
                if isinstance(base.format, FloatFormat)
                else ("int_bits", "frac_bits")
            )
            if node.attr == "bits" or node.attr in fields:
                return getattr(base.format, node.attr)
        if base is apytypes and node.attr in (
            "APyFixed",
            "APyFixedCastContext",
            "APyFloat",
            "APyFloatQuantizationContext",
            "QuantizationMode",
            "OverflowMode",
        ):
            return getattr(apytypes, node.attr)
        if base is APyFixed and node.attr == "from_float":
            return APyFixed.from_float
        if base is APyFloat and node.attr in _FLOAT_CONSTRUCTORS:
            return _FLOAT_CONSTRUCTORS[node.attr]
        if (
            base is QuantizationMode or base is OverflowMode
        ) and node.attr in base.__members__:
            return base.__members__[node.attr]
        raise self.error(node, f"unsupported attribute: {node.attr}")

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.Not):
            value = self.condition(node.operand, logical=True)
            if isinstance(value, bool):
                return not value
            operand = self.boolean_value(node.operand, value, self.ops)
            return self.emit(node, "not", (operand,), False)
        if isinstance(node.op, ast.Invert):
            value = self.visit(node.operand)
            if _index(value):
                return self.index_binary(node, "ixor", value, -1)
            if type(value) is int:
                return ~value
            raise self.error(node, "expected an integer index")
        opcode = {ast.USub: "neg", ast.UAdd: "pos"}.get(type(node.op))
        if not opcode:
            raise self.error(node, "unsupported unary operator")
        value = self.visit(node.operand)
        if _index(value):
            return (
                value if opcode == "pos" else self.index_binary(node, "isub", 0, value)
            )
        if self.is_boolean(value):
            raise self.error(node, "Boolean arithmetic is not supported")
        if isinstance(value, Value):
            proto = ARITHMETIC[opcode](value.format.from_bits(0))
            if isinstance(value.format, FloatFormat):
                opcode = "f" + opcode
            return self.emit(node, opcode, (value,), proto)
        if type(value) in (float, int):
            return ARITHMETIC[opcode](value)
        raise self.error(node, "expected a numeric operand")

    def visit_BinOp(self, node):
        return self.binary(node, self.visit(node.left), self.visit(node.right))

    def binary(self, node, left, right):
        if self.is_boolean(left) or self.is_boolean(right):
            raise self.error(node, "Boolean arithmetic is not supported")
        opcode = _BINARY.get(type(node.op))
        if _index(left) or _index(right):
            if opcode in ("shl", "shr"):
                if not _index(left) or type(right) is not int:
                    raise self.error(node, "shift distance must be static")
                return self.index_binary(
                    node, "imul" if opcode == "shl" else "ifloordiv", left, 1 << right
                )
            if _index(left) and isinstance(right, Value) and not _index(right):
                left = self.from_index(node, left, right.format)
            elif _index(right) and isinstance(left, Value) and not _index(left):
                right = self.from_index(node, right, left.format)
            else:
                code = _INDEX_BINARY.get(type(node.op))
                if not code:
                    raise self.error(node, "unsupported index arithmetic")
                return self.index_binary(node, code, left, right)
        if type(left) in (int, float) and type(right) in (int, float):
            fn = _STATIC.get(type(node.op)) or ARITHMETIC.get(opcode)
            if fn:
                return fn(left, right)
        if not opcode:
            raise self.error(node, "unsupported binary operator")
        if opcode in ("shl", "shr"):
            if not isinstance(left, Value) or type(right) is not int:
                raise self.error(node, "shift distance must be a static integer")
            if isinstance(left.format, FloatFormat):
                raise self.error(node, "shifts require a fixed-point operand")
            proto = ARITHMETIC[opcode](left.format.from_bits(0), right)
            return self.emit(node, opcode, (left,), proto, immediate=right)
        # APyTypes converts Python numbers to the other operand's format first.
        if isinstance(left, Value) and type(right) in (int, float):
            right = self.literal(
                node.value if isinstance(node, ast.AugAssign) else node.right,
                right,
                left.format,
            )
        elif isinstance(right, Value) and type(left) in (int, float):
            left = self.literal(
                node.target if isinstance(node, ast.AugAssign) else node.left,
                left,
                right.format,
            )
        if not isinstance(left, Value) or not isinstance(right, Value):
            raise self.error(node, "expected APyFixed or APyFloat operands")
        if type(left.format) is not type(right.format):
            raise self.error(
                node, "mixed APyFixed and APyFloat arithmetic is not supported"
            )
        if isinstance(left.format, FloatFormat):
            mode = _float_mode(self.float_mode)
            # Let APyTypes combine exponent, mantissa and bias independently.
            proto = float_binary(
                opcode, left.format.from_bits(0), right.format.from_bits(1), mode
            )
            return self.emit(
                node, "f" + opcode, (left, right), proto, quantization=mode
            )
        # A nonzero raw divisor works even in formats that cannot represent 1.0.
        proto = ARITHMETIC[opcode](left.format.from_bits(0), right.format.from_bits(1))
        return self.emit(node, opcode, (left, right), proto)

    def literal(self, node, number, fmt):
        return self.constant(node, fmt.from_float(number))

    def visit_Call(self, node):
        if any(kw.arg is None for kw in node.keywords):
            raise self.error(node, "keyword unpacking is not supported")
        cast = isinstance(node.func, ast.Attribute) and (
            node.func.attr == "cast" or node.func.attr in _FLOAT_CASTS
        )
        callee = self.visit(node.func.value if cast else node.func)
        args = [self.visit(a) for a in node.args]
        kwargs = {kw.arg: self.visit(kw.value) for kw in node.keywords}
        index = None
        if any(callee is fn for fn in _INDEX_CONSTRUCTORS):
            # Infer the layout with a zero prototype. Only the data argument
            # can be symbolic; all format arguments must still be static.
            key = "bit_pattern" if callee is APyFixed else "value"
            if args and _index(args[0]):
                index, args[0] = args[0], 0
            elif not args and _index(kwargs.get(key)):
                index, kwargs[key] = kwargs[key], 0
        if any(isinstance(v, (Value, Comparison)) for v in (*args, *kwargs.values())):
            raise self.error(node, "constructor and cast arguments must be static")
        if index is not None:
            fmt = scalar_format(callee(*args, **kwargs))
            if callee is APyFixed and fmt.frac_bits:
                # The constructor takes raw bits, not a numeric value.
                raw = self.from_index(node, index, FixedFormat(fmt.bits, 0))
                return self.emit(
                    node, "shr", (raw,), fmt.from_bits(0), immediate=fmt.frac_bits
                )
            return self.from_index(node, index, fmt)
        if cast:
            if (
                not isinstance(callee, Value)
                or self.is_boolean(callee)
                or _index(callee)
            ):
                raise self.error(node, "a cast requires an APyFixed or APyFloat value")
            if node.func.attr in _FLOAT_CASTS:
                if not isinstance(callee.format, FloatFormat):
                    raise self.error(node, "floating-point cast requires an APyFloat")
                return self.float_cast(
                    node, callee, *_FLOAT_CASTS[node.func.attr], None, *args, **kwargs
                )
            if isinstance(callee.format, FloatFormat):
                return self.float_cast(node, callee, *args, **kwargs)
            return self.cast(node, callee, *args, **kwargs)
        if any(callee is constructor for constructor in _CONSTRUCTORS):
            return self.constant(node, callee(*args, **kwargs))
        if callee is APyFloatQuantizationContext:
            return _FloatContext(*args, **kwargs)
        if callee is APyFixedCastContext:
            policy = _CastPolicy(*args, **kwargs)
            if policy.quantization is None and policy.overflow is None:
                raise self.error(
                    node, "a cast context requires quantization or overflow"
                )
            return policy
        raise self.error(node, "unsupported function call")

    def float_cast(
        self, node, value, /, exp_bits=None, man_bits=None, bias=None, quantization=None
    ):
        mode = _float_mode(self.float_mode if quantization is None else quantization)
        proto = value.format.from_bits(0).cast(exp_bits, man_bits, bias, mode)
        return self.emit(node, "fcast", (value,), proto, quantization=mode)

    def cast(
        self,
        node,
        value,
        /,
        int_bits=None,
        frac_bits=None,
        quantization=None,
        overflow=None,
        bits=None,
    ):
        policy = _CastPolicy(quantization, overflow).resolve(self.policy)
        if policy.quantization.name.startswith("STOCH_"):
            raise self.error(node, "stochastic quantization requires random state")
        proto = value.format.from_bits(0).cast(
            int_bits, frac_bits, policy.quantization, policy.overflow, bits
        )
        return self.emit(
            node,
            "cast",
            (value,),
            proto,
            quantization=policy.quantization,
            overflow=policy.overflow,
        )
