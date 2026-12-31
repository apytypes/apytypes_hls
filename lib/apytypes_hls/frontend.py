"""Specialize Python syntax using formats, never the sample input bits."""

from __future__ import annotations

import ast
import inspect
import operator
import sys
import textwrap
import types
from array import array
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass

import apytypes
from apytypes import (
    APyCFixed,
    APyCFixedArray,
    APyCFloat,
    APyCFloatArray,
    APyFixed,
    APyFixedAccumulatorContext,
    APyFixedArray,
    APyFixedCastContext,
    APyFloat,
    APyFloatAccumulatorContext,
    APyFloatArray,
    APyFloatQuantizationContext,
    OverflowMode,
    QuantizationMode,
    get_float_quantization_mode,
)

from ._arrays import (
    ARRAY_CONSTRUCTORS,
    ARRAY_TYPES,
    FROM_ARRAY_CONSTRUCTORS,
    Accumulator,
    ArrayLowering,
    check_directives,
    is_array,
)
from .directives import _IterationLimit, max_iterations
from .directives import range as hls_range
from .ir import (
    ARITHMETIC,
    COMPARISONS,
    COMPLEX_OPS,
    INDEX_ARITHMETIC,
    ArrayFormat,
    BoolFormat,
    CheckBound,
    Comparison,
    CompileError,
    ComplexFixedFormat,
    ComplexFloatFormat,
    ComplexFormat,
    FixedFormat,
    FloatFormat,
    FloatingFormat,
    For,
    Format,
    If,
    IndexFormat,
    Instruction,
    Kernel,
    Operation,
    Region,
    SourceLocation,
    Store,
    Value,
    _leaves,
    _map_tuple,
    _walk,
    float_binary,
    raw_bits,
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


def _interval(value):
    if _index(value):
        return value.format
    if type(value) is int:
        return IndexFormat(value, value)
    return None


def _trip_count(start, stop, step, inclusive=False):
    """Largest distance between any two endpoints, rounded up to a stride."""
    distance = stop.upper - start.lower if step > 0 else start.upper - stop.lower
    return max(0, (distance + inclusive + abs(step) - 1) // abs(step))


def _stores(nodes):
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            yield node.name


def _update(stmt):
    """Recognize a single additive assignment, without assuming it must run."""
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id, stmt.op, stmt.value
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.BinOp)
    ):
        name = stmt.targets[0].id
        expr = stmt.value
        if isinstance(expr.left, ast.Name) and expr.left.id == name:
            return name, expr.op, expr.right
        if (
            isinstance(expr.op, ast.Add)
            and isinstance(expr.right, ast.Name)
            and expr.right.id == name
        ):
            return name, expr.op, expr.left
    return None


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
    APyCFloat,
    APyCFloat.from_float,
    APyCFloat.from_number,
    APyCFloat.from_complex,
    APyCFloat.from_bits,
    APyCFixed,
    APyCFixed.from_float,
    APyCFixed.from_number,
    APyCFixed.from_complex,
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
    *ARRAY_CONSTRUCTORS,
    apytypes.convolve,
    apytypes.ConvolutionMode,
    APyFixedAccumulatorContext,
    APyFloatAccumulatorContext,
    abs,
    len,
    slice,
    range,
    hls_range,
    enumerate,
    zip,
    reversed,
    max_iterations,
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


def _function_source(func):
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
    if definition.args.vararg or definition.args.kwarg:
        raise CompileError("variadic arguments are not supported")
    return definition, first, lines, source


def compile(
    func: Callable,
    *,
    inputs: Mapping[
        str,
        APyCFixed
        | APyCFixedArray
        | APyCFloat
        | APyCFloatArray
        | APyFixed
        | APyFloat
        | APyFixedArray
        | APyFloatArray
        | bool
        | Format
        | type[int],
    ],
    static: Mapping[str, int] | None = None,
    quantization: QuantizationMode = QuantizationMode.TRN,
    overflow: OverflowMode = OverflowMode.WRAP,
    float_quantization: QuantizationMode | None = None,
) -> Kernel:
    """Build a typed kernel from a Python function without calling it.

    Parameters
    ----------
    func : callable
        Function with readable Python source.
    inputs : mapping
        Map parameters to :class:`~apytypes.APyFixed`, :class:`~apytypes.APyCFixed`,
        :class:`~apytypes.APyFloat`, :class:`~apytypes.APyCFloat`,
        :class:`~apytypes.APyFixedArray`, :class:`~apytypes.APyCFloatArray`,
        :class:`~apytypes.APyCFixedArray`, :class:`~apytypes.APyFloatArray` or
        Boolean samples, or to formats such as :class:`~apytypes_hls.ArrayFormat`.
        Only formats and shapes are read. Use :class:`~apytypes_hls.IndexFormat`
        for bounded integer indices, ``int`` for a signed 32-bit port or
        ``bool`` for a Boolean port.
    static : mapping, optional
        Integer parameters bound at compile time, e.g. cast widths.
        These parameters are not ports and must not also appear in inputs.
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
    definition, first, lines, source = _function_source(func)
    args = definition.args
    names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    static = {} if static is None else dict(static)
    if set(static).intersection(inputs):
        raise CompileError("a parameter cannot be both static and a runtime input")
    if any(type(value) is not int for value in static.values()):
        raise CompileError("static parameters must be integers")
    if set(inputs).union(static) != set(names):
        raise CompileError(
            f"expected inputs {names}, got {list(inputs)} and static {list(static)}"
        )
    params = []
    for name in names:
        if name in static:
            continue
        sample = inputs[name]
        if sample is bool:
            fmt = BoolFormat()
        elif sample is int:
            fmt = IndexFormat(-(1 << 31), (1 << 31) - 1)
        elif isinstance(sample, ARRAY_TYPES):
            fmt = ArrayFormat.of(sample)
        elif isinstance(sample, (APyFixed, APyCFixed, APyFloat, APyCFloat, bool)):
            fmt = scalar_format(sample)
        else:
            fmt = sample
        if not isinstance(
            fmt,
            (
                FixedFormat,
                ComplexFixedFormat,
                ComplexFloatFormat,
                FloatFormat,
                BoolFormat,
                IndexFormat,
                ArrayFormat,
            ),
        ):
            raise CompileError(
                f"{name} must be an APyFixed, APyFloat, APyCFixed, APyCFloat, APyTypes array, bool, int type, FixedFormat, ComplexFixedFormat, FloatFormat, ComplexFloatFormat, ArrayFormat, BoolFormat or IndexFormat"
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
    frontend.env.update(static)
    frontend.implicit_ints = {v for v in params if inputs[v.name] is int}
    flow = frontend.block(definition.body)

    def output(value):
        if type(value) is bool:
            return frontend.boolean_value(definition, value, frontend.ops)
        if type(value) is int:
            return frontend.index_operand(definition, value, frontend.ops)
        if not isinstance(value, Value):
            raise frontend.error(definition, "expected a scalar or array return value")
        return value

    directives = getattr(func, "__hls_memory__", ())
    if flow.value is None and any(
        isinstance(op, Store) and op.memory in params for op in _walk(frontend.ops)
    ):
        result = ()
    elif flow.returned is not True or flow.value is None:
        raise frontend.error(definition, "expected a scalar or array return value")
    else:
        result = _map_tuple(flow.value, output)
        if not list(_leaves(result)):
            raise frontend.error(definition, "empty tuple return value")
    kernel = Kernel(
        definition.name, tuple(params), tuple(frontend.ops), result, directives
    )
    check_directives(kernel)
    return kernel


def _target_names(target):
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}


def _unpack(items, values):
    """Align a fixed sequence with assignment targets or sequence patterns."""
    for i, item in enumerate(items):
        if isinstance(item, (ast.Starred, ast.MatchStar)):
            stop = len(values) - len(items) + i + 1
            if stop < i:
                return None
            return (*values[:i], tuple(values[i:stop]), *values[stop:])
    return values if len(items) == len(values) else None


def _same_binding(left, right):
    """Python equality alone conflates Boolean and integer tuple members."""
    if type(left) is not type(right):
        return False
    if isinstance(left, tuple):
        return len(left) == len(right) and all(
            _same_binding(a, b) for a, b in zip(left, right)
        )
    return left == right


def _has_exit(stmt):
    """Does a path leave this block before reaching a common continuation?"""
    if isinstance(stmt, (ast.Break, ast.Continue, ast.Return)):
        return True
    if isinstance(stmt, ast.If):
        return any(_has_exit(s) for s in stmt.body + stmt.orelse)
    if isinstance(stmt, ast.With):
        return any(_has_exit(s) for s in stmt.body)
    if isinstance(stmt, ast.Match):
        return any(_has_exit(s) for case in stmt.cases for s in case.body)
    # A nested loop handles its own exits and propagates any return flag.
    return False


class _ChangingFeedback(Exception):
    """A speculative group needs a different input format on the next pass."""


@dataclass(eq=False)
class _LocalHelper:
    definition: ast.FunctionDef
    signature: inspect.Signature
    owner: _Frontend
    code: types.CodeType

    @property
    def __name__(self):
        return self.definition.name


@dataclass(frozen=True)
class _Series:
    """A bounded iterable, addressed by logical position rather than Python iteration."""

    length: int | Value
    limit: int
    factor: int
    item: Callable
    specialize: bool = False


@dataclass(frozen=True)
class _DynamicRange:
    """Bounds evaluated once on entry; the loop induction supplies the offset."""

    start: int | Value
    stop: int | Value
    step: int


@dataclass(frozen=True)
class _Flow:
    """Which continuations are disabled, either statically or by an SSA flag."""

    skip: bool | Value = False  # remainder of this block / iteration
    stop: bool | Value = False  # remaining iterations of this loop
    returned: bool | Value = False  # all enclosing loops and the function tail
    value: Value | int | float | tuple | None = None

    def next_iteration(self):
        return _Flow(self.stop, self.stop, self.returned, self.value)

    def after_loop(self):
        return _Flow(self.returned, self.returned, self.returned, self.value)


class _Frontend(ArrayLowering, ast.NodeVisitor):
    def __init__(self, func, first, lines, source, params, policy, float_mode):
        self.filename = func.__code__.co_filename
        self.first = first
        self.lines = lines
        self.source_lines = source.splitlines()
        self.policy = policy
        self.float_mode = float_mode
        self.accumulators = {}
        closure = inspect.getclosurevars(func)
        self.constants = {**closure.builtins, **closure.globals, **closure.nonlocals}
        self.env = {v.name: v for v in params}
        self.ops: list[Instruction] = []
        self.next_id = 0
        self.call_stack = (func,)
        self.code = func.__code__
        self.module_globals = func.__globals__
        self.builtins = func.__builtins__
        self.sources = {}
        self.implicit_ints = set()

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
        return self.emit(node, "const", (), value, immediate=raw_bits(value))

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
        if isinstance(fmt, ComplexFormat):
            return self.promote_complex(
                node, self.from_index(node, index, fmt.component, exact=exact)
            )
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
            if isinstance(stmt, ast.Match) and _has_exit(stmt):
                return self.match_cases(stmt, statements[i + 1 :])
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
        if isinstance(fmt, ComplexFormat):
            re, im = (
                self.exact_literal(node, part, fmt.component)
                for part in (number.real, number.imag)
            )
            common = self.join_format(node, scalar_format(re), scalar_format(im))
            if isinstance(fmt, ComplexFloatFormat):
                return APyCFloat.from_complex(
                    number, common.exp_bits, common.man_bits, common.bias
                )
            return APyCFixed.from_float(number, common.int_bits, common.frac_bits)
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
        if is_array(left) or is_array(right):
            raise self.error(node, "compare individual array elements")
        if self.is_boolean(left) or self.is_boolean(right):
            if not (self.is_boolean(left) and self.is_boolean(right)):
                raise self.error(node, "cannot compare Boolean and numeric values")
            if isinstance(left, bool) and isinstance(right, bool):
                return COMPARISONS[symbol](left, right)
            left = self.boolean_value(lhs, left, self.ops)
            right = self.boolean_value(rhs, right, self.ops)
            return Comparison(left, symbol, right)
        if any(
            isinstance(v, Value) and isinstance(v.format, ComplexFormat)
            for v in (left, right)
        ):
            if symbol not in ("==", "!="):
                raise self.error(node, "complex values are not ordered")
            if symbol == "!=" and any(
                isinstance(v, Value) and isinstance(v.format, ComplexFloatFormat)
                for v in (left, right)
            ):
                # APyCFloat negates equality even for NaNs, whereas APyFloat
                # uses ordered !=, so testing either component with != loses.
                equal = self.compare(node, "==", left, right, lhs, rhs)
                return self.emit(
                    node, "not", (self.boolean_value(node, equal, self.ops),), False
                )

            def compare_part(part):
                def project(v):
                    if isinstance(v, Value):
                        if isinstance(v.format, ComplexFormat):
                            return self.complex_part(node, v, part)
                        return v if part == "real" else 0
                    if type(v) not in (int, float, complex):
                        raise self.error(node, "expected numeric comparison operands")
                    return getattr(v, part)

                return self.compare(
                    node, symbol, project(left), project(right), lhs, rhs
                )

            return self.short_circuit(
                node, compare_part("real"), lambda: compare_part("imag"), symbol == "!="
            )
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
        outer = self.env, self.ops, self.policy, self.float_mode, self.accumulators
        self.env, self.ops = env.copy(), []
        try:
            result = run()
            return self.ops, self.env, result
        finally:
            self.env, self.ops, self.policy, self.float_mode, self.accumulators = outer

    def join_format(self, node, a, b):
        if a == b:
            return a
        if isinstance(a, IndexFormat) and isinstance(b, IndexFormat):
            return IndexFormat(min(a.lower, b.lower), max(a.upper, b.upper))
        if isinstance(a, (FixedFormat, ComplexFixedFormat)) and type(a) is type(b):
            return type(a)(max(a.int_bits, b.int_bits), max(a.frac_bits, b.frac_bits))
        if isinstance(a, FloatingFormat) and type(a) is type(b):
            # Normal exponents span [1-bias, 2**E-2-bias]. Cover both
            # intervals; the wider mantissa also covers both subnormal grids.
            bias = max(a.bias, b.bias)
            highest = max((1 << f.exp_bits) - 2 - f.bias for f in (a, b))
            exp_bits = (highest + bias + 1).bit_length()
            return type(a)(exp_bits, max(a.man_bits, b.man_bits), bias)
        raise self.error(node, "cannot merge APyFixed and APyFloat branches")

    def feedback_cast(self, node, ops, value, fmt):
        result = self.fresh(fmt)
        ops.append(
            Operation(
                "cast",
                (value,),
                result,
                self.location(node),
                quantization=QuantizationMode.TRN,
                overflow=OverflowMode.WRAP,
            )
        )
        return result

    def merge(self, node, test, yes, no, pairs):
        """Insert exact conversions at region exits, after branch arithmetic."""
        loc = self.location(node)

        def scalars(a, b):
            if isinstance(a, tuple) or isinstance(b, tuple):
                if not (
                    isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b)
                ):
                    raise self.error(node, "tuple shapes differ between branches")
                for x, y in zip(a, b):
                    yield from scalars(x, y)
            else:
                yield a, b

        def literal(ops, number, other):
            value = self.exact_literal(node, number, other.format)
            result = self.fresh(scalar_format(value))
            ops.append(Operation("const", (), result, loc, immediate=raw_bits(value)))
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
            if isinstance(fmt, (FixedFormat, ComplexFixedFormat)):
                return self.feedback_cast(node, ops, value, fmt)
            result = self.fresh(fmt)
            if isinstance(fmt, IndexFormat):
                op = Operation("icast", (value,), result, loc)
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
        bindings = []
        shapes = []
        flat = []
        for a, b in pairs:
            shapes.append(a)
            flat.extend(scalars(a, b))
        for a, b in flat:
            if is_array(a) or is_array(b):
                if a == b:
                    # The branches changed the contents, not the memory identity.
                    bindings.append(a)
                    continue
                raise self.error(
                    node, "runtime selection of array references is not supported"
                )
            if (
                _index(a)
                and isinstance(b, Value)
                and isinstance(
                    b.format, (FixedFormat, ComplexFixedFormat, FloatingFormat)
                )
            ):
                a = numeric_index(yes, a, b)
            elif (
                _index(b)
                and isinstance(a, Value)
                and isinstance(
                    a.format, (FixedFormat, ComplexFixedFormat, FloatingFormat)
                )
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
            if type(a) in (int, float, complex) and isinstance(b, Value):
                a = literal(yes, a, b)
            if type(b) in (int, float, complex) and isinstance(a, Value):
                b = literal(no, b, a)
            if not isinstance(a, Value) or not isinstance(b, Value):
                raise self.error(node, "expected compatible values on both paths")
            fmt = self.join_format(node, a.format, b.format)
            left.append(widen(yes, a, fmt))
            right.append(widen(no, b, fmt))
            results.append(self.fresh(fmt))
            bindings.append(results[-1])
        self.ops.append(
            If(
                test,
                Region(tuple(yes), tuple(left)),
                Region(tuple(no), tuple(right)),
                tuple(results),
                loc,
            )
        )
        leaves = iter(bindings)
        return [_map_tuple(shape, lambda _: next(leaves)) for shape in shapes]

    def visit_If(self, node):
        return self.branch(
            node,
            self.condition(node.test),
            lambda: self.block(node.body),
            lambda: self.block(node.orelse),
        )

    def branch(self, node, test, yes, no):
        if not isinstance(test, (Comparison, Value)):
            return yes() if test else no()
        return self.merge_paths(
            node,
            test,
            self.capture(self.env, yes),
            self.capture(self.env, no),
        )

    def visit_Match(self, node):
        return self.match_cases(node, [])

    def match_cases(self, node, tail):
        subject = self.stored(node.subject)

        def attempt(i, subject):
            if i == len(node.cases):
                return self.block(tail)
            case = node.cases[i]
            test, bindings = self.pattern(case.pattern, subject)
            if case.guard is not None and not bindings:
                # Compile the suffix only once, without evaluating a guard on a miss.
                def guard():
                    value = self.condition(case.guard)
                    return bool(value) if type(value) in (int, float) else value

                test = self.short_circuit(case.guard, test, guard, False)

            def matched():
                self.env.update(bindings)
                if case.guard is None or not bindings:
                    return self.block(case.body + tail)
                return self.branch(
                    case.guard,
                    self.condition(case.guard),
                    lambda: self.block(case.body + tail),
                    lambda: attempt(i + 1, subject),
                )

            missed = subject
            if (
                case.guard is None
                and isinstance(case.pattern, ast.MatchSingleton)
                and type(case.pattern.value) is bool
                and self.is_boolean(subject)
            ):
                # True and False together exhaust a Boolean port.
                missed = not case.pattern.value
            return self.branch(
                case.pattern, test, matched, lambda: attempt(i + 1, missed)
            )

        return attempt(0, subject)

    def pattern(self, pattern, subject):
        """Return the scalar predicate and bindings of a data-only pattern."""
        if isinstance(pattern, ast.MatchAs):
            test, captures = (
                self.pattern(pattern.pattern, subject)
                if pattern.pattern
                else (True, {})
            )
            if pattern.name is not None:
                captures[pattern.name] = subject
            return test, captures
        if isinstance(pattern, ast.MatchSingleton):
            if pattern.value is None or not self.is_boolean(subject):
                return subject is pattern.value, {}
            return self.compare(
                pattern, "==", subject, pattern.value, pattern, pattern
            ), {}
        if isinstance(pattern, ast.MatchValue):
            if isinstance(subject, (tuple, range)) or subject is None:
                return False, {}
            value = self.visit(pattern.value)
            if _index(subject) and type(value) is float:
                if not value.is_integer():
                    return False, {}
                value = int(value)
            if self.is_boolean(subject) and type(value) in (int, float):
                if value not in (0, 1):
                    return False, {}
                value = bool(value)
            return self.compare(
                pattern, "==", subject, value, pattern, pattern.value
            ), {}
        if isinstance(pattern, ast.MatchOr):
            alternatives = []
            for part in pattern.patterns:
                test, bindings = self.pattern(part, subject)
                if test is not False:
                    alternatives.append((test, bindings))
                if test is True:
                    break
            if not alternatives:
                return False, {}
            test, bindings = alternatives.pop()
            for first, captures in reversed(alternatives):
                if bindings.keys() != captures.keys():
                    raise self.error(pattern, "OR patterns must bind the same names")
                # The first matching alternative supplies the captures.
                pairs = [(True, test), *((captures[k], v) for k, v in bindings.items())]
                test, *values = self.merge(pattern, first, [], [], pairs)
                bindings = dict(zip(bindings, values))
            return test, bindings
        if isinstance(pattern, ast.MatchSequence):
            if not isinstance(subject, (tuple, range)):
                return False, {}
            parts = pattern.patterns
            subject = _unpack(parts, subject)
            if subject is None:
                return False, {}
            test, bindings = True, {}
            for part, value in zip(parts, subject):
                if isinstance(part, ast.MatchStar):
                    if part.name:
                        bindings[part.name] = value
                    continue
                check, captures = self.pattern(part, value)
                if check is False:
                    return False, {}
                if check is not True:
                    test = self.short_circuit(part, test, lambda: check, False)
                bindings.update(captures)
            return test, bindings
        raise self.error(
            pattern, f"unsupported match pattern: {type(pattern).__name__}"
        )

    def merge_paths(self, node, test, then_path, else_path):
        yes, then_env, a = then_path
        no, else_env, b = else_path
        if (
            a.returned is not False
            and b.returned is not False
            and (a.value is None) != (b.value is None)
        ):
            raise self.error(node, "cannot mix empty and nonempty return values")
        if a.returned is True and b.returned is True:
            if a.value is None:
                self.merge(node, test, yes, no, [])
                return _Flow(True, True, True)
            value = self.merge(node, test, yes, no, [(a.value, b.value)])[0]
            return _Flow(True, True, True, value)

        def inactive(ops, value):
            # A result unused on this arm still needs a well-typed SSA yield.
            if isinstance(value, tuple):
                return _map_tuple(value, lambda v: inactive(ops, v))
            if not isinstance(value, Value):
                return value
            if is_array(value):
                raise self.error(
                    node, "array references cannot escape a conditional region"
                )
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
            if _same_binding(left, right):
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
        merge_value = not _same_binding(a.value, b.value) and (
            isinstance(value, (Value, tuple))
            or (a.value is not None and b.value is not None)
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

    def visit_Expr(self, node):
        if (
            isinstance(node.value, ast.Call)
            and self.helper(node.value.func) is not None
        ):
            self.visit(node.value)
            return
        self.generic_visit(node)

    def loop_range(self, node):
        if not isinstance(node, ast.Call):
            raise self.error(node, "expected a bounded range loop")
        # Resolve by identity, not spelling: never call a shadowed range.
        callee = self.visit(node.func)
        if callee is not range and callee is not hls_range:
            raise self.error(node, "expected range or hls.range")
        args = [self.visit(arg) for arg in node.args]
        factor, maximum = 1, None
        for kw in node.keywords:
            if callee is not hls_range or kw.arg not in ("unroll", "max_tripcount"):
                raise self.error(node, "unsupported range keyword")
            if kw.arg == "unroll":
                factor = self.visit(kw.value)
            else:
                maximum = self.visit(kw.value)
        if all(type(arg) is int for arg in args):
            return hls_range(*args, unroll=factor, max_tripcount=maximum), factor, None
        if not 1 <= len(args) <= 3 or any(
            type(arg) is not int and not _index(arg) for arg in args
        ):
            raise self.error(
                node, "range bounds must be static integers or bounded integer operands"
            )
        start, stop = (0, args[0]) if len(args) == 1 else args[:2]
        step = args[2] if len(args) == 3 else 1
        if type(step) is not int or not step:
            raise self.error(node, "range step must be a nonzero static integer")
        if maximum is None:
            if start == stop:
                maximum = 0
            elif start in self.implicit_ints or stop in self.implicit_ints:
                raise self.error(
                    node,
                    "specify IndexFormat bounds or hls.range(..., max_tripcount=...)",
                )
            else:
                maximum = _trip_count(_interval(start), _interval(stop), step)
        # Use the same directive validation as reference execution.
        hls_range(0, unroll=factor, max_tripcount=maximum)
        return range(0, maximum * step, step), factor, _DynamicRange(start, stop, step)

    def visit_For(self, node):
        if isinstance(node.iter, ast.Call) and self.visit(node.iter.func) in (
            range,
            hls_range,
        ):
            if not isinstance(node.target, ast.Name):
                raise self.error(node.target, "cannot unpack a scalar range element")
            return self.bounded_loop(node, *self.loop_range(node.iter))
        series = self.series(node.iter)
        return self.bounded_loop(node, range(series.limit), series.factor, series)

    def series(self, node):
        """Compile bounded iterables to length and item-at-position expressions."""

        def arithmetic(code, a, b):
            if type(a) is int and type(b) is int:
                return INDEX_ARITHMETIC[code](a, b)
            return self.index_binary(node, code, a, b)

        def minimum(a, b):
            if type(a) is int and type(b) is int:
                return min(a, b)
            test = self.compare(node, "<", a, b, node, node)
            return self.merge(node, test, [], [], [(a, b)])[0]

        def affine(start, step, position):
            offset = position if step == 1 else arithmetic("imul", position, step)
            return offset if start == 0 else arithmetic("iadd", start, offset)

        def fixed_range(values, factor=1):
            return _Series(
                len(values),
                len(values),
                factor,
                lambda pos: affine(values.start, values.step, pos),
            )

        def sequence(values):
            if type(values) is range:
                return fixed_range(values)
            if is_array(values):
                n = values.format.shape[0]
                return _Series(
                    n, n, 1, lambda pos: self.array_read(node, values, (pos,))
                )
            if not isinstance(values, tuple):
                raise self.error(node, "expected a bounded range or tuple")
            # Heterogeneous elements cannot share a dynamic hardware type.
            return _Series(len(values), len(values), 1, lambda pos: values[pos], True)

        if not isinstance(node, ast.Call):
            return sequence(self.visit(node))

        callee = self.visit(node.func)
        if callee is range or callee is hls_range:
            indices, factor, bound = self.loop_range(node)
            if bound is None:
                return fixed_range(indices, factor)
            # len(range(...)) = max(0, ceil(distance / abs(step))).
            a, b = bound.start, bound.stop
            distance = (
                arithmetic("isub", b, a) if bound.step > 0 else arithmetic("isub", a, b)
            )
            stride = abs(bound.step)
            if stride != 1:
                distance = arithmetic(
                    "ifloordiv", arithmetic("iadd", distance, stride - 1), stride
                )
            positive = self.compare(node, ">", distance, 0, node, node)
            length = self.merge(node, positive, [], [], [(distance, 0)])[0]
            # A join takes the union of both operand intervals. Record the
            # tighter bound guaranteed by clamping before reversing a range.
            capped = minimum(length, len(indices))
            length = self.fresh(IndexFormat(0, len(indices)))
            self.ops.append(Operation("icast", (capped,), length, self.location(node)))
            return _Series(
                length,
                len(indices),
                factor,
                lambda pos: affine(a, bound.step, pos),
            )
        if callee is enumerate:
            if (
                not 1 <= len(node.args) <= 2
                or len(node.args) + len(node.keywords) > 2
                or any(kw.arg != "start" for kw in node.keywords)
            ):
                raise self.error(node, "expected enumerate(iterable, start=0)")
            source = self.series(node.args[0])
            start = (
                self.visit(node.args[1])
                if len(node.args) == 2
                else (self.visit(node.keywords[0].value) if node.keywords else 0)
            )
            if type(start) is not int and not _index(start):
                raise self.error(node, "enumerate start must be an integer")
            return _Series(
                source.length,
                source.limit,
                source.factor,
                lambda pos: (affine(start, 1, pos), source.item(pos)),
                source.specialize,
            )
        if callee is reversed:
            if len(node.args) != 1 or node.keywords:
                raise self.error(node, "expected reversed(sequence)")
            arg = node.args[0]
            if isinstance(arg, ast.Call) and self.visit(arg.func) not in (
                range,
                hls_range,
            ):
                raise self.error(
                    arg, "reversed requires a range or tuple, not an iterator"
                )
            source = self.series(arg)
            last = arithmetic("isub", source.length, 1)
            return _Series(
                source.length,
                source.limit,
                source.factor,
                lambda pos: source.item(arithmetic("isub", last, pos)),
                source.specialize,
            )
        if callee is zip:
            if len(node.keywords) > 1 or any(k.arg != "strict" for k in node.keywords):
                raise self.error(node, "expected zip(*iterables, strict=False)")
            sources = []
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    rows = self.visit(arg.value)
                    if not isinstance(rows, tuple):
                        raise self.error(arg, "expected a fixed tuple of sequences")
                    sources.extend(sequence(row) for row in rows)
                else:
                    sources.append(self.series(arg))
            strict = self.visit(node.keywords[0].value) if node.keywords else False
            if type(strict) is not bool:
                raise self.error(node, "zip strict must be a static Boolean")
            factors = {s.factor for s in sources if s.factor != 1}
            if len(factors) > 1:
                raise self.error(node, "conflicting unroll factors in zip")
            length = sources[0].length if sources else 0
            for other in sources[1:]:
                if strict and length != other.length:
                    raise self.error(node, "strict zip requires provably equal lengths")
                length = minimum(length, other.length)
            return _Series(
                length,
                min((s.limit for s in sources), default=0),
                next(iter(factors), 1),
                lambda pos: tuple(s.item(pos) for s in sources),
                any(s.specialize for s in sources),
            )
        raise self.error(node, "expected a bounded range, enumerate, zip or reversed")

    def bounded_loop(self, node, indices, factor, bounds, *, promised=False):
        limit = len(indices)
        series = isinstance(bounds, _Series)
        target = node.target.id if isinstance(node, ast.For) and not series else None
        dynamic = bounds is not None or target is None
        nodes = [n for stmt in node.body for n in ast.walk(stmt)]
        names = set(_stores(nodes))
        # A break exposes the actual exit index, even if the body never
        # otherwise reads it.
        if series:
            names.update(_target_names(node.target))
        indexed = (
            series
            or target is not None
            and (
                dynamic
                or any(
                    isinstance(n, ast.Break)
                    or (isinstance(n, ast.Name) and n.id == target)
                    or (
                        isinstance(n, ast.Call)
                        and isinstance(self.helper(n.func), _LocalHelper)
                    )
                    for n in nodes
                )
            )
        )
        groups, remainder = divmod(len(indices), factor)
        flow = _Flow()

        def repeat_remaining():
            result = self.repeat(node, names, groups, factor, indices, indexed, bounds)
            if not dynamic and (result.stop == result.returned or not indexed):
                self.env[target] = indices[-1]
            return result

        # A cast, assignment or branch can stabilize the feedback only after
        # its first use. Peel real groups rather than widening operands before
        # that first operation (which could change rounding). A chain of
        # carried locals can take one group per local to settle.
        attempts = len(names.intersection(self.env)) + 1
        while groups > 1 and target not in names and not (series and bounds.specialize):
            checkpoint = self.next_id
            try:
                flow = self.guard(node, flow, repeat_remaining)
            except _ChangingFeedback:
                self.next_id = checkpoint
                attempts -= 1
                if not attempts or groups == 2:
                    break
                for i in indices[:factor]:
                    flow = self.guard(
                        node, flow, lambda: self.iteration(node, i, bounds)
                    )
                indices = indices[factor:]
                groups -= 1
                if flow.skip is True:
                    break
                continue
            except CompileError:
                # With a symbolic index we visit both arms, even when e.g.
                # the first iteration initializes a local used on later ones.
                # Retry concrete iterations before reporting a source error.
                if not indexed and not dynamic:
                    raise
                self.next_id = checkpoint
                break
            indices = indices[len(indices) - remainder :]
            break
        # Static-only uses (such as format expressions) and changing widths
        # need a distinct specialization per iteration. Also emit any tail.
        for i in indices:
            if flow.skip is True:
                break
            flow = self.guard(node, flow, lambda: self.iteration(node, i, bounds))
        if promised and flow.skip is not True:
            # Python tests once more after the last permitted iteration.
            # Replay checks the promise without synthesizing another body.
            def final_test():
                return self.boolean_value(
                    node.test, self.condition(node.test), self.ops
                )

            ops, _, test = self.capture(self.env, final_test)
            self.ops.append(
                CheckBound(
                    flow.skip if isinstance(flow.skip, Value) else None,
                    Region(tuple(ops), (test,)),
                    limit,
                    self.location(node),
                )
            )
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

    def iteration(self, node, index, bounds):
        test = True
        if isinstance(node, ast.While):
            test = self.condition(node.test)
        elif isinstance(bounds, _Series):
            if _index(bounds.length):
                test = self.compare(
                    node, "<", index, bounds.length, node.target, node.iter
                )
        elif bounds is not None:
            if _index(bounds.start) or bounds.start != 0:
                if _index(bounds.start) or _index(index):
                    index = self.index_binary(node.target, "iadd", bounds.start, index)
                else:
                    index += bounds.start
            test = self.compare(
                node,
                "<" if bounds.step > 0 else ">",
                index,
                bounds.stop,
                node.target,
                node.iter,
            )

        def run():
            if isinstance(bounds, _Series):
                self.bind(node.target, bounds.item(index))
            elif isinstance(node, ast.For) and index is not None:
                self.env[node.target.id] = index
            return self.block(node.body).next_iteration()

        # At a lane boundary, skip means no more iterations. Only a source
        # break/return also sets stop and therefore suppresses the loop else.
        exhausted = _Flow(skip=True)
        if not isinstance(test, (Comparison, Value)):
            return run() if test else exhausted
        return self.merge_paths(
            node, test, self.capture(self.env, run), ([], self.env, exhausted)
        )

    def feedback_formats(self, node, names, bounds, indices):
        """Bound additive feedback without assuming wrapping arithmetic.

        For one additive update per iteration, the initial interval plus
        at most N increments covers every value, including skipped updates.
        Other recurrences keep the ordinary specialization path.
        """
        nodes = [n for stmt in node.body for n in ast.walk(stmt)]
        # A local closure can observe accumulator widths without an explicit
        # read in the loop. Never move a fixed-point cast across such a call.
        local_calls = {
            n
            for n in nodes
            if isinstance(n, ast.Call) and isinstance(self.helper(n.func), _LocalHelper)
        }
        stores = list(_stores(nodes))
        nested = {
            n
            for loop in nodes
            if isinstance(loop, (ast.For, ast.While))
            for n in ast.walk(loop)
        }
        env = self.env.copy()
        formats = {}
        if bounds is None and isinstance(node, ast.For):
            low, high = sorted((indices[0], indices[-1]))
            env[node.target.id] = Value(node.target.id, IndexFormat(low, high))
        if isinstance(bounds, _Series):
            # Infer increments from the whole position interval, not just
            # the first element. The speculative values never enter the IR.
            position = Value("position", IndexFormat(indices[0], indices[-1]))
            checkpoint = self.next_id
            try:
                _, env, _ = self.capture(
                    env, lambda: self.bind(node.target, bounds.item(position))
                )
            finally:
                self.next_id = checkpoint
            targets = _target_names(node.target)
            names = names - (targets - set(stores))
            stores.extend(targets)
        if isinstance(bounds, _DynamicRange):
            base = bounds.start
            start = base.format if _index(base) else IndexFormat(base, base)
            delta = indices[-1]
            index = IndexFormat(
                start.lower + min(0, delta), start.upper + max(0, delta)
            )
            target = node.target.id
            env[target] = Value(target, index)
            if target in self.env:
                init = self.env[target]
                if _index(init) or type(init) is int:
                    old = init.format if _index(init) else IndexFormat(init, init)
                    formats[target] = self.join_format(node, old, index)
        for stmt in nodes:
            if stmt in nested:
                continue
            update = _update(stmt)
            if update is None:
                continue
            name, op, rhs = update
            init = self.env.get(name)
            fixed = isinstance(init, Value) and isinstance(
                init.format, (FixedFormat, ComplexFixedFormat)
            )
            if (not fixed and _interval(init) is None) or stores.count(name) != 1:
                continue
            if not isinstance(op, (ast.Add, ast.Sub)):
                continue
            self_add = fixed and isinstance(rhs, ast.Name) and rhs.id == name
            if not self_add and any(
                (isinstance(n, ast.Name) and n.id in names) or n in local_calls
                for n in ast.walk(rhs)
            ):
                continue
            if fixed:
                # Only widen a pure accumulator. Other reads could observe
                # a changed binary point, cast width or conversion of a literal.
                if (
                    local_calls
                    or stmt not in node.body
                    or any(_has_exit(s) for s in node.body[: node.body.index(stmt)])
                ):
                    continue
                uses = [n for n in nodes if isinstance(n, ast.Name) and n.id == name]
                if (
                    len(uses)
                    != (1 if isinstance(stmt, ast.AugAssign) else 2) + self_add
                ):
                    continue
                if isinstance(node, ast.While) and any(
                    (isinstance(n, ast.Name) and n.id == name)
                    or (
                        isinstance(n, ast.Call)
                        and isinstance(self.helper(n.func), _LocalHelper)
                    )
                    for n in ast.walk(node.test)
                ):
                    continue
            checkpoint = self.next_id
            try:
                _, _, change = self.capture(env, lambda: self.visit(rhs))
            except CompileError:
                continue
            finally:
                self.next_id = checkpoint
            if fixed:
                old = init.format
                if isinstance(change, Value) and type(change.format) is type(old):
                    operand = change.format
                elif type(change) in (int, float) and old.from_float(change) == change:
                    operand = old
                elif (
                    _index(change)
                    and old.frac_bits >= 0
                    and change.format.bits <= old.int_bits
                ):
                    operand = old
                else:
                    continue
                # APyFixed add/sub aligns the binary points, then grows by
                # one integer bit. After the first update the right operand
                # can no longer increase the fractional width.
                first = scalar_format(old.from_bits(0) + operand.from_bits(0))
                formats[name] = type(first)(
                    first.int_bits + len(indices) - 1, first.frac_bits
                )
                continue
            if _interval(change) is None:
                continue
            if (
                bounds is None
                and isinstance(node, ast.For)
                and type(init) is type(change) is int
            ):
                continue  # Keep a compile-time counter usable in later cast widths.
            old, step = _interval(init), _interval(change)
            full = _index_bounds("imul", step, IndexFormat(0, len(indices)))
            formats[name] = _index_bounds(
                "iadd" if isinstance(op, ast.Add) else "isub", old, full
            )
        return formats

    def repeat(self, node, names, groups, factor, indices, indexed, bounds):
        env = self.env.copy()
        prefix = []
        # Remainder lanes specialize separately; including them here would
        # count their format growth twice.
        counters = self.feedback_formats(
            node, names, bounds, indices[: groups * factor]
        )
        for name, fmt in counters.items():
            if isinstance(fmt, (FixedFormat, ComplexFixedFormat)):
                env[name] = self.feedback_cast(node, prefix, env[name], fmt)
            else:
                initial = self.index_operand(node, env[name], prefix)
                env[name] = self.fresh(fmt)
                prefix.append(
                    Operation("icast", (initial,), env[name], self.location(node))
                )
        if isinstance(bounds, _DynamicRange) and node.target.id in env:
            # A zero-trip range retains the pre-existing binding.
            names = names | {node.target.id}
        carried = [
            k
            for k, v in env.items()
            if k in names and any(isinstance(item, Value) for item in _leaves(v))
        ]
        initial = tuple(
            item for k in carried for item in _leaves(env[k]) if isinstance(item, Value)
        )
        if any(is_array(v) for v in initial):
            # Rebinding a memory reference is not scalar SSA feedback.
            raise _ChangingFeedback
        arguments = tuple(self.fresh(v.format) for v in initial)
        args = iter(arguments)
        for key in carried:
            env[key] = _map_tuple(
                env[key], lambda v: next(args) if isinstance(v, Value) else v
            )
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
                flow = self.guard(
                    node, flow, lambda: self.iteration(node, index, bounds)
                )
                if flow.skip is True:
                    break
            return flow

        ops, end, flow = self.capture(env, group)
        if flow.skip is True:
            # A guaranteed exit in the first group needs no loop.
            raise _ChangingFeedback

        def signature(item):
            return item.format if isinstance(item, Value) else (type(item), item)

        for name in names.intersection(env):
            before, after = env[name], end.get(name)
            if name in counters and isinstance(
                before.format, (FixedFormat, ComplexFixedFormat)
            ):
                # The adder has one extra carry bit, unreachable within the
                # proven trip count. This conversion discards no precision.
                if (
                    not isinstance(after, Value)
                    or type(after.format) is not type(before.format)
                    or after.format.frac_bits != before.format.frac_bits
                ):
                    raise _ChangingFeedback
                end[name] = self.feedback_cast(node, ops, after, before.format)
                continue
            if name in counters and _index(after) and after.format != before.format:
                # The per-operation interval ignores the iteration number;
                # the trip-count proof above gives the tighter feedback type.
                end[name] = self.fresh(before.format)
                ops.append(Operation("icast", (after,), end[name], self.location(node)))
                continue
            if _map_tuple(before, signature) != _map_tuple(after, signature):
                raise _ChangingFeedback
        outputs = carried.copy()
        constants = {}
        # A local computed only from the induction variable is still static
        # after the loop. Recover it from the final group without expanding
        # any iterations, so it can e.g. determine a later shift distance.
        final = {}
        # If only a return can stop the loop, every path reaching subsequent
        # statements ran the last iteration. A break makes this index dynamic.
        if (
            induction is not None
            and (
                bounds is None
                or (isinstance(bounds, _Series) and type(bounds.length) is int)
            )
            and flow.stop == flow.returned
        ):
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
                value = _map_tuple(value, lambda v: final.get(v, v) if _index(v) else v)
                if any(isinstance(v, Value) for v in _leaves(value)):
                    end[name] = value
                    outputs.append(name)
                else:
                    constants[name] = value
        if induction is not None and bounds is None and flow.stop != flow.returned:
            outputs.append(node.target.id)
        yields = [v for k in outputs for v in _leaves(end[k]) if isinstance(v, Value)]
        for value in _leaves((flow.skip, flow.stop, flow.returned, flow.value)):
            if isinstance(value, Value) and value not in yields:
                yields.append(value)
        if any(is_array(v) for v in yields):
            raise _ChangingFeedback
        body = Region(tuple(ops), tuple(yields))
        results = tuple(self.fresh(v.format) for v in body.outputs)
        self.ops.extend(prefix)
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
                flow.skip if isinstance(flow.skip, Value) else None,
            )
        )
        self.env.update(constants)
        bindings = dict(zip(yields, results))

        def rebind(v):
            return bindings.get(v, v) if isinstance(v, Value) else v

        for key in outputs:
            self.env[key] = _map_tuple(end[key], rebind)
        return _Flow(
            bindings.get(flow.skip, flow.skip),
            bindings.get(flow.stop, flow.stop),
            bindings.get(flow.returned, flow.returned),
            _map_tuple(flow.value, rebind),
        )

    def visit_Break(self, node):
        return _Flow(True, True)

    def visit_Continue(self, node):
        return _Flow(True)

    def visit_Return(self, node):
        value = self.visit(node.value) if node.value else None
        if value is None:
            return _Flow(True, True, True)
        if self.is_boolean(value):
            value = self.boolean_value(node.value, value, self.ops)
        # A numeric literal can take its format from the opposite return.
        if not isinstance(value, (Value, tuple)) and type(value) not in (
            int,
            float,
            complex,
        ):
            raise self.error(node, "expected a scalar or array return value")
        return _Flow(True, True, True, value)

    def visit_Assign(self, node):
        # Evaluate the complete RHS once, before rebinding any target.
        if (
            isinstance(node.value, ast.Call)
            and len(node.targets) == 1
            and isinstance(node.targets[0], (ast.Tuple, ast.List))
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id not in self.env
            and any(
                self.constants.get(node.value.func.id) is fn
                for fn in (enumerate, zip, reversed)
            )
        ):
            source = self.series(node.value)
            if type(source.length) is not int:
                raise self.error(node.value, "unpacking requires a static length")
            targets = node.targets[0].elts
            if (
                not any(isinstance(t, ast.Starred) for t in targets)
                and len(targets) != source.length
            ):
                raise self.error(node.value, "wrong number of values to unpack")
            value = tuple(source.item(i) for i in range(source.length))
        else:
            value = self.stored(node.value)
        for target in node.targets:
            self.bind(target, value)

    def visit_AnnAssign(self, node):
        if not isinstance(node.target, ast.Name) or node.value is None:
            raise self.error(node, "expected an initialized local variable")
        self.bind(node.target, self.stored(node.value))

    def stored(self, expr):
        value = self.visit(expr)
        if isinstance(value, Comparison):
            value = self.boolean_value(expr, value, self.ops)
        return value

    def bind(self, target, value):
        if isinstance(target, ast.Subscript):
            memory, pos = self.subscript(target)
            self.array_write(target, memory, pos, value)
            return
        if isinstance(target, ast.Name):
            self.env[target.id] = value
            return
        if not isinstance(target, (ast.Tuple, ast.List)):
            raise self.error(target, "expected a local name or unpacking target")
        if is_array(value):
            value = tuple(
                self.array_read(target, value, (i,))
                for i in range(value.format.shape[0])
            )
        if not isinstance(value, (tuple, range)):
            raise self.error(target, "cannot unpack a scalar")
        items = target.elts
        value = _unpack(items, value)
        if value is None:
            raise self.error(target, "wrong number of values to unpack")
        for t, v in zip(items, value):
            self.bind(t.value if isinstance(t, ast.Starred) else t, v)

    def visit_Tuple(self, node):
        values = []
        for expr in node.elts:
            if isinstance(expr, ast.Starred):
                expanded = self.visit(expr.value)
                if not isinstance(expanded, (tuple, range)):
                    raise self.error(expr, "expected a static sequence to unpack")
                values.extend(expanded)
            else:
                values.append(self.stored(expr))
        return tuple(values)

    visit_List = visit_Tuple

    def visit_Slice(self, node):
        return slice(
            *(
                self.visit(v) if v is not None else None
                for v in (node.lower, node.upper, node.step)
            )
        )

    def subscript(self, node):
        value = self.visit(node.value)
        index = self.visit(node.slice)
        return value, index if isinstance(index, tuple) else (index,)

    def visit_Subscript(self, node):
        value, pos = self.subscript(node)
        if is_array(value):
            return self.array_read(node, value, pos)
        index = pos[0] if len(pos) == 1 else pos
        if isinstance(value, (tuple, range)) and isinstance(index, slice):
            return value[index]
        if not isinstance(value, (tuple, range)) or type(index) is not int:
            raise self.error(node, "expected a tuple and a static integer index")
        if not -len(value) <= index < len(value):
            raise self.error(node, "tuple index out of range")
        return value[index]

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Subscript):
            memory, pos = self.subscript(node.target)
            if not is_array(memory):
                raise self.error(node, "expected an array assignment target")
            old = self.array_read(node.target, memory, pos)
            self.array_write(
                node, memory, pos, self.binary(node, old, self.visit(node.value))
            )
            return
        if not isinstance(node.target, ast.Name) or isinstance(
            node.op, (ast.LShift, ast.RShift)
        ):
            raise self.error(node, "mutating assignments are not supported")
        current = self.visit(node.target)
        if is_array(current):
            raise self.error(node, "use explicit element stores for array updates")
        self.env[node.target.id] = self.binary(node, current, self.visit(node.value))

    def while_bound(self, node):
        """Prove progress from a mandatory integer update and a necessary guard."""
        stores = list(_stores(n for s in node.body for n in ast.walk(s)))

        def invariant(expr):
            if any(isinstance(n, ast.Name) and n.id in stores for n in ast.walk(expr)):
                return None
            if any(
                isinstance(n, ast.Call)
                and isinstance(self.helper(n.func), _LocalHelper)
                for n in ast.walk(expr)
            ):
                return None
            checkpoint = self.next_id
            try:
                _, _, value = self.capture(self.env, lambda: self.visit(expr))
                fmt = _interval(value)
                return fmt if fmt and value not in self.implicit_ints else None
            except CompileError:
                return None
            finally:
                self.next_id = checkpoint

        def guards(expr, name):
            if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
                for part in expr.values:
                    yield from guards(part, name)
            elif isinstance(expr, ast.Compare):
                left = expr.left
                for op, right in zip(expr.ops, expr.comparators):
                    symbol = _COMPARISONS.get(type(op))
                    if symbol and isinstance(left, ast.Name) and left.id == name:
                        yield symbol, invariant(right)
                    if symbol and isinstance(right, ast.Name) and right.id == name:
                        reverse = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
                        yield reverse.get(symbol, symbol), invariant(left)
                    left = right
            elif isinstance(expr, ast.Name) and expr.id == name:
                yield "!=", IndexFormat(0, 0)

        limits = []
        for stmt in node.body:
            # A continue before the update could bypass progress. Break and
            # return paths need no progress because they leave the loop.
            if any(isinstance(n, ast.Continue) for n in ast.walk(stmt)):
                break
            update = _update(stmt)
            if update is None:
                continue
            name, op, rhs = update
            initial = self.env.get(name)
            start = _interval(initial)
            if not start or initial in self.implicit_ints or stores.count(name) != 1:
                continue
            change = invariant(rhs)
            if change is None or not isinstance(op, (ast.Add, ast.Sub)):
                continue
            if isinstance(op, ast.Sub):
                change = IndexFormat(-change.upper, -change.lower)
            for symbol, stop in guards(node.test, name):
                if stop is None:
                    continue
                if symbol == "!=":
                    # A non-unit stride could jump over the sentinel.
                    if change == IndexFormat(1, 1) and start.upper <= stop.lower:
                        symbol = "<"
                    elif change == IndexFormat(-1, -1) and start.lower >= stop.upper:
                        symbol = ">"
                if symbol in ("<", "<=") and change.lower > 0:
                    limits.append(
                        _trip_count(start, stop, change.lower, symbol == "<=")
                    )
                if symbol in (">", ">=") and change.upper < 0:
                    limits.append(
                        _trip_count(start, stop, change.upper, symbol == ">=")
                    )
        return min(limits, default=None)

    def visit_While(self, node):
        if isinstance(node.test, ast.Constant) and node.test.value is False:
            return self.block(node.orelse)
        limit = self.while_bound(node)
        if limit is None:
            raise self.error(
                node, "While bound not proven; use with hls.max_iterations(count)"
            )
        return self.bounded_loop(node, range(limit), 1, None)

    def visit_With(self, node):
        outer = self.policy, self.float_mode, self.accumulators
        for item in node.items:
            if not isinstance(item.context_expr, ast.Call):
                raise self.error(
                    item.context_expr, "saved cast contexts are not supported"
                )
            context = self.visit(item.context_expr)
            if isinstance(context, _IterationLimit):
                if (
                    len(node.items) != 1
                    or item.optional_vars
                    or len(node.body) != 1
                    or not isinstance(node.body[0], ast.While)
                ):
                    raise self.error(
                        node, "max_iterations must enclose exactly one while loop"
                    )
                return self.bounded_loop(
                    node.body[0], range(context.count), 1, None, promised=True
                )
            if item.optional_vars:
                raise self.error(
                    item.context_expr, "context bindings are not supported"
                )
            if isinstance(context, _CastPolicy):
                self.policy = context.resolve(self.policy)
            elif isinstance(context, _FloatContext):
                self.float_mode = context.quantization
            elif isinstance(context, Accumulator):
                _float_mode(context.quantization)
                self.accumulators = {**self.accumulators, type(context.format): context}
            else:
                raise self.error(
                    item.context_expr, "expected an APyTypes arithmetic context"
                )
        result = self.block(node.body)
        self.policy, self.float_mode, self.accumulators = outer
        return result

    def visit_Name(self, node):
        if node.id in self.env:
            return self.env[node.id]
        if node.id in self.constants:
            value = self.constants[node.id]
            if type(value) in (range, slice) or value is Ellipsis:
                return value
            if isinstance(value, ARRAY_TYPES):
                self.env[node.id] = self.array_literal(node, value, readonly=True)
                return self.env[node.id]
            if type(value) is tuple:

                def element(v):
                    if type(v) in (int, float, complex, bool):
                        return v
                    if isinstance(v, (APyFixed, APyCFixed, APyFloat, APyCFloat)):
                        return self.constant(node, v)
                    raise self.error(node, "unsupported constant tuple element")

                self.env[node.id] = _map_tuple(value, element)
                return self.env[node.id]
            if isinstance(value, (APyFixed, APyCFixed, APyFloat, APyCFloat)):
                self.env[node.id] = self.constant(node, value)
                return self.env[node.id]
            if (
                type(value) in (bool, int, float, complex, type(None))
                or isinstance(
                    value, (QuantizationMode, OverflowMode, apytypes.ConvolutionMode)
                )
                or value is apytypes
                or any(value is obj for obj in _SYMBOLS)
            ):
                return value
        raise self.error(node, f"unresolved or unsupported name: {node.id}")

    def visit_Constant(self, node):
        if type(node.value) not in (
            bool,
            int,
            float,
            complex,
            type(None),
            type(Ellipsis),
        ):
            raise self.error(node, "unsupported constant")
        return node.value

    def promote_complex(self, node, value):
        fmt = value.format
        proto = fmt.from_bits(0)
        zero = self.constant(node, proto)
        return self.emit(
            node, "complex", (value, zero), COMPLEX_OPS["complex"](proto, proto)
        )

    def complex_part(self, node, value, code):
        if is_array(value):
            return self.array_map(
                node,
                value.format.shape,
                lambda pos: self.complex_part(node, self.load(node, value, pos), code),
            )
        proto = value.format.from_bits(0)
        return self.emit(node, code, (value,), COMPLEX_OPS[code](proto))

    def visit_Attribute(self, node):
        base = self.visit(node.value)
        if base is sys.modules[__package__] and node.attr == "range":
            return hls_range
        if base is sys.modules[__package__] and node.attr == "max_iterations":
            return max_iterations
        if isinstance(base, Value) and not self.is_boolean(base) and not _index(base):
            if is_array(base):
                if node.attr == "shape":
                    return base.format.shape
                if node.attr == "ndim":
                    return len(base.format.shape)
            elif node.attr == "is_zero":
                return self.compare(node, "==", base, 0, node.value, node)
            if isinstance(base.word, ComplexFormat):
                if is_array(base) and node.attr in ("H", "T"):
                    return self.complex_transpose(node, base, node.attr == "H")
                if node.attr in ("real", "imag"):
                    return self.complex_part(node, base, node.attr)
                if node.attr == "bits":
                    return base.word.component.bits
            fields = (
                ("exp_bits", "man_bits", "bias")
                if isinstance(base.word, FloatingFormat)
                else ("int_bits", "frac_bits")
            )
            if node.attr == "bits" or node.attr in fields:
                return getattr(base.word, node.attr)
        if base is apytypes and node.attr in (
            "zeros",
            "ones",
            "zeros_like",
            "ones_like",
            "convolve",
            "ConvolutionMode",
            "APyCFixed",
            "APyCFixedArray",
            "APyCFloat",
            "APyCFloatArray",
            "APyFixedArray",
            "APyFloatArray",
            "APyFixedAccumulatorContext",
            "APyFloatAccumulatorContext",
            "APyFixed",
            "APyFixedCastContext",
            "APyFloat",
            "APyFloatQuantizationContext",
            "QuantizationMode",
            "OverflowMode",
        ):
            return getattr(apytypes, node.attr)
        if base in ARRAY_TYPES and node.attr in (
            "zeros",
            "ones",
            "from_array",
            "from_float",
            "from_complex",
            "from_bits",
        ):
            method = getattr(base, node.attr, None)
            if method is not None:
                return method
        if base is APyCFloat and node.attr == "from_bits":
            return APyCFloat.from_bits
        if base in (APyCFixed, APyCFloat) and node.attr in (
            "from_float",
            "from_number",
            "from_complex",
        ):
            return getattr(base, node.attr)
        if base is APyFixed and node.attr == "from_float":
            return APyFixed.from_float
        if base is APyFloat and node.attr in _FLOAT_CONSTRUCTORS:
            return _FLOAT_CONSTRUCTORS[node.attr]
        if (
            base is QuantizationMode
            or base is OverflowMode
            or base is apytypes.ConvolutionMode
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
        return self.unary(node, opcode, self.visit(node.operand))

    def unary(self, node, opcode, value):
        if is_array(value):

            def unary(pos):
                item = self.load(node, value, pos)
                if opcode == "neg" and isinstance(item.format, ComplexFixedFormat):
                    # Unlike scalar negation, array negation grows a sign bit.
                    zero = item.format.from_bits(0)
                    return self.emit(
                        node, "sub", (self.constant(node, zero), item), zero - zero
                    )
                return self.unary(node, opcode, item)

            return self.array_map(node, value.format.shape, unary)
        if _index(value):
            return (
                value if opcode == "pos" else self.index_binary(node, "isub", 0, value)
            )
        if self.is_boolean(value):
            raise self.error(node, "Boolean arithmetic is not supported")
        if isinstance(value, Value):
            proto = ARITHMETIC[opcode](value.format.from_bits(0))
            if isinstance(value.format, FloatingFormat):
                opcode = "f" + opcode
            return self.emit(node, opcode, (value,), proto)
        if type(value) in (float, int, complex):
            return ARITHMETIC[opcode](value)
        raise self.error(node, "expected a numeric operand")

    def visit_BinOp(self, node):
        return self.binary(node, self.visit(node.left), self.visit(node.right))

    def binary(self, node, left, right):
        if is_array(left) or is_array(right):
            return self.array_binary(node, left, right)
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
        if type(left) in (int, float, complex) and type(right) in (int, float, complex):
            fn = _STATIC.get(type(node.op)) or ARITHMETIC.get(opcode)
            if fn:
                return fn(left, right)
        if not opcode:
            raise self.error(node, "unsupported binary operator")
        if opcode in ("shl", "shr"):
            if not isinstance(left, Value) or type(right) is not int:
                raise self.error(node, "shift distance must be a static integer")
            if isinstance(left.format, FloatingFormat):
                raise self.error(node, "shifts require a fixed-point operand")
            proto = ARITHMETIC[opcode](left.format.from_bits(0), right)
            return self.emit(node, opcode, (left,), proto, immediate=right)
        # APyTypes converts Python numbers to the other operand's format first.
        if isinstance(left, Value) and type(right) in (int, float, complex):
            right = self.literal(
                node.value if isinstance(node, ast.AugAssign) else node.right,
                right,
                left.format,
            )
        elif isinstance(right, Value) and type(left) in (int, float, complex):
            left = self.literal(
                node.target if isinstance(node, ast.AugAssign) else node.left,
                left,
                right.format,
            )
        if not isinstance(left, Value) or not isinstance(right, Value):
            raise self.error(node, "expected APyFixed or APyFloat operands")
        if isinstance(left.format, ComplexFormat) and type(right.format) is type(
            left.format.component
        ):
            right = self.promote_complex(node, right)
        elif isinstance(right.format, ComplexFormat) and type(left.format) is type(
            right.format.component
        ):
            left = self.promote_complex(node, left)
        if type(left.format) is not type(right.format):
            raise self.error(
                node, "mixed APyFixed and APyFloat arithmetic is not supported"
            )
        if isinstance(left.format, FloatingFormat):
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
        if type(number) is complex and not isinstance(fmt, ComplexFormat):
            raise self.error(node, "a complex literal requires a complex operand")
        return self.constant(node, fmt.from_float(number))

    def visit_FunctionDef(self, node):
        """Bind a nested helper without running its definition or decorators."""
        args = node.args
        if node.decorator_list or args.vararg or args.kwarg:
            raise self.error(
                node, "decorated or variadic local functions are not supported"
            )
        code = next(
            (
                c
                for c in self.code.co_consts
                if isinstance(c, types.CodeType)
                and c.co_name == node.name
                and c.co_firstlineno == self.first + node.lineno - 1
            ),
            None,
        )
        if code is None:
            raise self.error(node, "local function source does not match code")
        # Python evaluates defaults at definition time, captures at call time.
        param = inspect.Parameter
        positional = [*args.posonlyargs, *args.args]
        defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
        params = []
        for arg, default in zip(
            positional + args.kwonlyargs, defaults + args.kw_defaults
        ):
            kind = (
                param.POSITIONAL_ONLY
                if arg in args.posonlyargs
                else param.KEYWORD_ONLY
                if arg in args.kwonlyargs
                else param.POSITIONAL_OR_KEYWORD
            )
            params.append(
                param(
                    arg.arg,
                    kind,
                    default=self.stored(default)
                    if default is not None
                    else param.empty,
                )
            )
        self.env[node.name] = _LocalHelper(node, inspect.Signature(params), self, code)

    def helper(self, expr):
        # Look only in actual lexical bindings, never invoke a descriptor or
        # a module's __getattr__ to discover a callable.
        if isinstance(expr, ast.Name) and expr.id in self.env:
            value = self.env[expr.id]
            return value if isinstance(value, _LocalHelper) else None
        if isinstance(expr, ast.Name):
            func = self.constants.get(expr.id)
        elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            name = expr.value.id
            module = self.constants.get(name)
            if name in self.env or type(module) is not types.ModuleType:
                return None
            func = vars(module).get(expr.attr)
        else:
            return None
        if inspect.isfunction(func) and not any(func is f for f in _SYMBOLS):
            return func
        return None

    def inline(self, node, func):
        """Compile a helper's body with fresh locals and the caller's cast policy."""
        if getattr(func, "__hls_memory__", ()):
            raise self.error(node, "memory directives apply only to top-level ports")
        if func in self.call_stack:
            chain = " -> ".join(f.__name__ for f in (*self.call_stack, func))
            raise self.error(node, f"recursive call: {chain}")
        args = [self.stored(arg) for arg in node.args]
        kwargs = {kw.arg: self.stored(kw.value) for kw in node.keywords}
        try:
            if isinstance(func, _LocalHelper):
                definition = func.definition
                bound = func.signature.bind(*args, **kwargs)
                bound.apply_defaults()
                child = copy(func.owner)
                child.code = func.code
                child.ops = []
                child.policy, child.float_mode = self.policy, self.float_mode
                child.env = {
                    k: v
                    for k, v in func.owner.env.items()
                    if k in func.code.co_freevars
                }
                child.constants = {
                    k: v
                    for k, v in func.owner.constants.items()
                    if k in func.code.co_freevars
                }
                for name in func.code.co_names:
                    if name in child.module_globals:
                        child.constants[name] = child.module_globals[name]
                    elif name in child.builtins:
                        child.constants[name] = child.builtins[name]
            else:
                if func not in self.sources:
                    self.sources[func] = _function_source(func)
                definition, first, lines, source = self.sources[func]
                bound = inspect.signature(func, follow_wrapped=False).bind(
                    *args, **kwargs
                )
                child = _Frontend(
                    func, first, lines, source, (), self.policy, self.float_mode
                )
            child.call_stack = (*self.call_stack, func)
            child.accumulators = self.accumulators
            child.sources = self.sources
            child.implicit_ints = self.implicit_ints
            child.next_id = self.next_id
            # Validate defaults like captured constants, but bind them as
            # locals so a conditional reassignment sees the incoming value.
            child.env.update(bound.arguments)
            bound.apply_defaults()
            for name, value in bound.arguments.items():
                if name not in child.env:
                    child.constants[name] = value
                    ref = ast.copy_location(
                        ast.Name(id=name, ctx=ast.Load()), definition
                    )
                    child.env[name] = child.visit(ref)
                    del child.constants[name]
            flow = child.block(definition.body)
            if flow.returned is not True and not (
                flow.returned is False
                and any(isinstance(op, Store) for op in _walk(child.ops))
            ):
                raise child.error(
                    definition, "helper must return a value on every path"
                )
        except (TypeError, ValueError) as exc:
            location = getattr(exc, "location", None) or self.location(node)
            raise CompileError(
                f"while inlining {func.__name__}: {exc}", location
            ) from exc
        self.ops.extend(child.ops)
        self.next_id = child.next_id
        return flow.value

    def visit_Call(self, node):
        if any(kw.arg is None for kw in node.keywords):
            raise self.error(node, "keyword unpacking is not supported")
        helper = self.helper(node.func)
        if helper is not None:
            return self.inline(node, helper)
        cast = isinstance(node.func, ast.Attribute) and (
            node.func.attr == "cast" or node.func.attr in _FLOAT_CASTS
        )
        method = isinstance(node.func, ast.Attribute) and node.func.attr in (
            "sum",
            "conj",
            "hermitian_transpose",
            "transpose",
            "copy",
            "convolve",
            "broadcast_to",
            "reshape",
        )
        callee = self.visit(node.func.value if cast or method else node.func)
        if method and callee is apytypes and node.func.attr == "convolve":
            callee = apytypes.convolve
        if callee is range or callee is hls_range:
            indices, _, bounds = self.loop_range(node)
            if bounds is not None:
                raise self.error(
                    node, "a dynamic range must be used directly in a loop"
                )
            return indices

        def argument(arg, key):
            # Only expose captured buffers to from_array, never as kernel values.
            if (
                key in (0, "ndarray")
                and any(callee is fn for fn in FROM_ARRAY_CONSTRUCTORS)
                and isinstance(arg, ast.Name)
                and arg.id not in self.env
            ):
                data = self.constants.get(arg.id)
                ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
                if type(data) in (array, memoryview, ndarray):
                    return data
            if (
                (
                    callee is apytypes.convolve
                    or (method and node.func.attr == "convolve")
                )
                and isinstance(arg, ast.Constant)
                and type(arg.value) is str
            ):
                return arg.value
            return self.visit(arg)

        args = [argument(a, i) for i, a in enumerate(node.args)]
        kwargs = {kw.arg: argument(kw.value, kw.arg) for kw in node.keywords}
        if callee is slice:
            return slice(*args, **kwargs)
        if callee is abs:
            if len(args) != 1 or kwargs:
                raise self.error(node, "expected abs(x)")
            value = args[0]
            if type(value) not in (int, float) and not (
                isinstance(value, Value)
                and isinstance(value.word, (FixedFormat, FloatFormat))
            ):
                raise self.error(node, "abs() requires a real value")
            return self.unary(node, "abs", value)
        if callee is len:
            if len(args) != 1 or kwargs:
                raise self.error(node, "expected len(array)")
            if is_array(args[0]):
                return args[0].format.shape[0]
            if isinstance(args[0], (tuple, range)):
                return len(args[0])
            raise self.error(node, "expected an array, tuple or range")
        if any(callee is fn for fn in ARRAY_CONSTRUCTORS):
            return self.array_constructor(node, callee, args, kwargs)
        if callee is apytypes.convolve:
            return self.convolve(node, *args, **kwargs)
        if method:
            if node.func.attr == "conj":
                if (
                    args
                    or kwargs
                    or not isinstance(callee, Value)
                    or not isinstance(callee.word, ComplexFormat)
                ):
                    raise self.error(node, "conj() requires a complex value")
                return self.complex_part(node, callee, "conj")
            if not is_array(callee):
                raise self.error(node, "expected an APyTypes array")
            if node.func.attr in ("hermitian_transpose", "transpose"):
                if args or kwargs or not isinstance(callee.word, ComplexFormat):
                    raise self.error(
                        node, "expected a complex array transpose without arguments"
                    )
                return self.complex_transpose(
                    node, callee, node.func.attr == "hermitian_transpose"
                )
            if node.func.attr == "sum":
                return self.array_sum(node, callee, *args, **kwargs)
            if node.func.attr == "broadcast_to":
                return self.broadcast_to(node, callee, *args, **kwargs)
            if node.func.attr == "reshape":
                return self.reshape(node, callee, *args, **kwargs)
            if node.func.attr == "convolve":
                return self.convolve(node, callee, *args, **kwargs)
            if args or kwargs:
                raise self.error(node, "copy takes no arguments")
            return self.array_map(
                node, callee.format.shape, lambda pos: self.load(node, callee, pos)
            )
        if callee is max_iterations:
            return max_iterations(*args, **kwargs)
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
            if cast and any(_index(v) for v in (*args, *kwargs.values())):
                raise self.error(
                    node,
                    "cast widths must be static; bind integer parameters with compile(..., static={...})",
                )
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

            def convert(value):
                if node.func.attr in _FLOAT_CASTS:
                    if not isinstance(value.format, FloatFormat):
                        raise self.error(
                            node, "floating-point cast requires an APyFloat"
                        )
                    return self.float_cast(
                        node,
                        value,
                        *_FLOAT_CASTS[node.func.attr],
                        None,
                        *args,
                        **kwargs,
                    )
                fn = (
                    self.float_cast
                    if isinstance(value.format, FloatingFormat)
                    else self.cast
                )
                return fn(node, value, *args, **kwargs)

            if is_array(callee):
                return self.array_map(
                    node,
                    callee.format.shape,
                    lambda pos: convert(self.load(node, callee, pos)),
                )
            return convert(callee)
        if any(callee is constructor for constructor in _CONSTRUCTORS):
            return self.constant(node, callee(*args, **kwargs))
        if callee is APyFloatQuantizationContext:
            return _FloatContext(*args, **kwargs)
        if callee is APyFixedAccumulatorContext:
            return Accumulator.fixed(*args, **kwargs)
        if callee is APyFloatAccumulatorContext:
            return Accumulator.floating(self.float_mode, *args, **kwargs)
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
