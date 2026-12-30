"""Specialize Python syntax using formats, never the sample input bits."""

from __future__ import annotations

import ast
import inspect
import operator
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import apytypes
from apytypes import APyFixed, APyFixedCastContext, OverflowMode, QuantizationMode

from .ir import (
    ARITHMETIC,
    CompileError,
    FixedFormat,
    Kernel,
    Operation,
    SourceLocation,
    Value,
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
_SYMBOLS = (
    APyFixed,
    APyFixed.from_float,
    APyFixedCastContext,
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


def compile(
    func: Callable,
    *,
    inputs: Mapping[str, APyFixed | FixedFormat],
    quantization: QuantizationMode = QuantizationMode.TRN,
    overflow: OverflowMode = OverflowMode.WRAP,
) -> Kernel:
    """Compile a source-backed function. Entry cast policies are explicit.

    APyTypes does not expose getters for the ambient fixed-point cast context.
    Supply non-default entry settings here; contexts inside func are parsed.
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
        fmt = FixedFormat.of(sample) if isinstance(sample, APyFixed) else sample
        if not isinstance(fmt, FixedFormat):
            raise CompileError(f"{name} must be an APyFixed or FixedFormat")
        params.append(Value(name, fmt))
    if quantization is None or overflow is None:
        raise CompileError("both entry cast policies must be specified")
    frontend = _Frontend(
        func, first, lines, source, params, _CastPolicy(quantization, overflow)
    )
    result = frontend.block(definition.body)
    if result is None:
        raise frontend.error(definition, "expected a fixed-point return value")
    return Kernel(definition.name, tuple(params), tuple(frontend.ops), result)


class _Frontend(ast.NodeVisitor):
    def __init__(self, func, first, lines, source, params, policy):
        self.filename = func.__code__.co_filename
        self.first = first
        self.lines = lines
        self.source_lines = source.splitlines()
        self.policy = policy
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
        result = Value(str(len(self.ops)), FixedFormat.of(prototype))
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
            raise self.error(node, "expected a fixed-point return value")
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
        outer = self.policy
        for item in node.items:
            if not isinstance(item.context_expr, ast.Call):
                raise self.error(
                    item.context_expr, "saved cast contexts are not supported"
                )
            context = self.visit(item.context_expr)
            if not isinstance(context, _CastPolicy) or item.optional_vars:
                raise self.error(
                    item.context_expr, "expected APyFixedCastContext without 'as'"
                )
            self.policy = context.resolve(self.policy)
        result = self.block(node.body)
        self.policy = outer
        return result

    def visit_Name(self, node):
        if node.id in self.env:
            return self.env[node.id]
        if node.id in self.constants:
            value = self.constants[node.id]
            if isinstance(value, APyFixed):
                self.env[node.id] = self.constant(node, value)
                return self.env[node.id]
            if (
                type(value) in (int, float, type(None))
                or isinstance(value, (QuantizationMode, OverflowMode))
                or value is apytypes
                or any(value is obj for obj in _SYMBOLS)
            ):
                return value
        raise self.error(node, f"unresolved or unsupported name: {node.id}")

    def visit_Constant(self, node):
        if type(node.value) not in (int, float, type(None)):
            raise self.error(node, "unsupported constant")
        return node.value

    def visit_Attribute(self, node):
        base = self.visit(node.value)
        if isinstance(base, Value) and node.attr in ("bits", "int_bits", "frac_bits"):
            return getattr(base.format, node.attr)
        if base is apytypes and node.attr in (
            "APyFixed",
            "APyFixedCastContext",
            "QuantizationMode",
            "OverflowMode",
        ):
            return getattr(apytypes, node.attr)
        if base is APyFixed and node.attr == "from_float":
            return APyFixed.from_float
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
            return self.emit(
                node, opcode, (value,), ARITHMETIC[opcode](value.format.from_bits(0))
            )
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
            raise self.error(node, "expected fixed-point operands")
        # A nonzero raw divisor works even in formats that cannot represent 1.0.
        proto = ARITHMETIC[opcode](left.format.from_bits(0), right.format.from_bits(1))
        return self.emit(node, opcode, (left, right), proto)

    def literal(self, node, number, fmt):
        return self.constant(
            node, APyFixed.from_float(number, fmt.int_bits, fmt.frac_bits)
        )

    def visit_Call(self, node):
        if any(kw.arg is None for kw in node.keywords):
            raise self.error(node, "keyword unpacking is not supported")
        cast = isinstance(node.func, ast.Attribute) and node.func.attr == "cast"
        callee = self.visit(node.func.value if cast else node.func)
        args = [self.visit(a) for a in node.args]
        kwargs = {kw.arg: self.visit(kw.value) for kw in node.keywords}
        if any(isinstance(v, Value) for v in (*args, *kwargs.values())):
            raise self.error(node, "constructor and cast arguments must be static")
        if cast and isinstance(callee, Value):
            return self.cast(node, callee, *args, **kwargs)
        if callee is APyFixed or callee is APyFixed.from_float:
            return self.constant(node, callee(*args, **kwargs))
        if callee is APyFixedCastContext:
            policy = _CastPolicy(*args, **kwargs)
            if policy.quantization is None and policy.overflow is None:
                raise self.error(
                    node, "a cast context requires quantization or overflow"
                )
            return policy
        raise self.error(node, "unsupported function call")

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
