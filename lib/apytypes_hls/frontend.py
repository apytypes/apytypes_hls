"""Specialize Python syntax using formats, never the sample input bits."""

from __future__ import annotations

import ast
import inspect
import operator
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

from .ir import (
    ARITHMETIC,
    CompileError,
    FixedFormat,
    FloatFormat,
    Format,
    Kernel,
    Operation,
    Scalar,
    SourceLocation,
    Value,
    float_binary,
    scalar_format,
)

_BINARY = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.LShift: "shl",
    ast.RShift: "shr",
}
_STATIC = {
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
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
_SYMBOLS = (
    *_CONSTRUCTORS,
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
    inputs: Mapping[str, Scalar | Format],
    quantization: QuantizationMode = QuantizationMode.TRN,
    overflow: OverflowMode = OverflowMode.WRAP,
    float_quantization: QuantizationMode | None = None,
) -> Kernel:
    """Build a typed kernel from a Python function without calling it.

    Parameters
    ----------
    func : callable
        Straight-line function with readable Python source.
    inputs : mapping
        Map every parameter name to an :class:`~apytypes.APyFixed` or
        :class:`~apytypes.APyFloat` sample, or a :class:`~apytypes_hls.FixedFormat`
        or :class:`~apytypes_hls.FloatFormat`. Sample values are ignored.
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
        fmt = (
            scalar_format(sample)
            if isinstance(sample, (APyFixed, APyFloat))
            else sample
        )
        if not isinstance(fmt, (FixedFormat, FloatFormat)):
            raise CompileError(
                f"{name} must be an APyFixed, APyFloat, FixedFormat or FloatFormat"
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
    result = frontend.block(definition.body)
    if result is None:
        raise frontend.error(
            definition, "expected an APyFixed or APyFloat return value"
        )
    return Kernel(definition.name, tuple(params), tuple(frontend.ops), result)


class _Frontend(ast.NodeVisitor):
    def __init__(self, func, first, lines, source, params, policy, float_mode):
        self.filename = func.__code__.co_filename
        self.first = first
        self.lines = lines
        self.source_lines = source.splitlines()
        self.policy = policy
        self.float_mode = float_mode
        closure = inspect.getclosurevars(func)
        self.constants = {**closure.globals, **closure.nonlocals}
        self.env = {v.name: v for v in params}
        self.ops: list[Operation] = []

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

    def emit(self, node, opcode, operands, prototype, **attrs):
        result = Value(str(len(self.ops)), scalar_format(prototype))
        self.ops.append(
            Operation(opcode, operands, result, self.location(node), **attrs)
        )
        return result

    def constant(self, node, value):
        return self.emit(node, "const", (), value, immediate=value.to_bits())

    def block(self, statements):
        for stmt in statements:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue  # Docstring.
            result = self.visit(stmt)
            if result is not None:
                return result
        return None

    def visit_Return(self, node):
        value = self.visit(node.value) if node.value else None
        if not isinstance(value, Value):
            raise self.error(node, "expected an APyFixed or APyFloat return value")
        return value

    def visit_Assign(self, node):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise self.error(node, "expected one local assignment target")
        self.env[node.targets[0].id] = self.visit(node.value)

    def visit_AnnAssign(self, node):
        if not isinstance(node.target, ast.Name) or node.value is None:
            raise self.error(node, "expected an initialized local variable")
        self.env[node.target.id] = self.visit(node.value)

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
        if isinstance(base, Value):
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
        opcode = {ast.USub: "neg", ast.UAdd: "pos"}.get(type(node.op))
        if not opcode:
            raise self.error(node, "unsupported unary operator")
        value = self.visit(node.operand)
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
        opcode = _BINARY.get(type(node.op))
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
        if any(isinstance(v, Value) for v in (*args, *kwargs.values())):
            raise self.error(node, "constructor and cast arguments must be static")
        if cast:
            if not isinstance(callee, Value):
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
