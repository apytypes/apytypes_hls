"""Typed, straight-line static single assignment IR."""

from __future__ import annotations

import operator
from collections import Counter
from dataclasses import dataclass
from typing import TextIO

from apytypes import (
    APyFixed,
    APyFloat,
    APyFloatQuantizationContext,
    OverflowMode,
    QuantizationMode,
)


@dataclass(frozen=True)
class SourceLocation:
    filename: str
    line: int
    column: int

    def __str__(self) -> str:
        return f"{self.filename}:{self.line}:{self.column}"


class CompileError(ValueError):
    """The program cannot be represented without changing its semantics."""

    def __init__(self, message: str, location: SourceLocation | None = None):
        self.location = location
        super().__init__(f"{location}: {message}" if location else message)


@dataclass(frozen=True)
class FixedFormat:
    """Signed Q(I,F); the integer width includes the sign bit."""

    int_bits: int
    frac_bits: int

    def __post_init__(self):
        if type(self.int_bits) is not int or type(self.frac_bits) is not int:
            raise TypeError("fixed-point widths must be integers")
        if self.bits < 1:
            raise ValueError("fixed-point total width must be positive")

    @classmethod
    def of(cls, value: APyFixed) -> FixedFormat:
        return cls(value.int_bits, value.frac_bits)

    @property
    def bits(self) -> int:
        return self.int_bits + self.frac_bits

    def from_bits(self, raw: int) -> APyFixed:
        return APyFixed(raw, int_bits=self.int_bits, frac_bits=self.frac_bits)

    def from_float(self, number: int | float) -> APyFixed:
        return APyFixed.from_float(number, self.int_bits, self.frac_bits)

    def __str__(self) -> str:
        return f"fixed<{self.int_bits},{self.frac_bits}>"


@dataclass(frozen=True)
class FloatFormat:
    """Floating point with a sign bit, stored exponent and stored mantissa."""

    exp_bits: int
    man_bits: int
    bias: int | None = None

    def __post_init__(self):
        if type(self.exp_bits) is not int or type(self.man_bits) is not int:
            raise TypeError("floating-point widths must be integers")
        if self.exp_bits < 1 or self.man_bits < 0:
            raise ValueError(
                "expected a positive exponent width and nonnegative mantissa width"
            )
        if self.bias is not None and (type(self.bias) is not int or self.bias < 0):
            raise ValueError("bias must be a nonnegative integer")
        # Use the library's width limits and resolve the default bias once.
        zero = APyFloat.zero(self.exp_bits, self.man_bits, self.bias)
        object.__setattr__(self, "bias", zero.bias)

    @classmethod
    def of(cls, value: APyFloat) -> FloatFormat:
        return cls(value.exp_bits, value.man_bits, value.bias)

    @property
    def bits(self) -> int:
        return 1 + self.exp_bits + self.man_bits

    def from_bits(self, raw: int) -> APyFloat:
        return APyFloat.from_bits(raw, self.exp_bits, self.man_bits, self.bias)

    def from_float(self, number: int | float) -> APyFloat:
        return APyFloat.from_float(number, self.exp_bits, self.man_bits, self.bias)

    def __str__(self) -> str:
        return f"float<{self.exp_bits},{self.man_bits},{self.bias}>"


Scalar = APyFixed | APyFloat
Format = FixedFormat | FloatFormat


def scalar_format(value: Scalar) -> Format:
    if isinstance(value, APyFloat):
        return FloatFormat.of(value)
    return FixedFormat.of(value)


@dataclass(frozen=True)
class Value:
    name: str
    format: Format

    def __str__(self) -> str:
        return f"%{self.name}"


ARITHMETIC = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
    "neg": operator.neg,
    "pos": operator.pos,
    "shl": operator.lshift,
    "shr": operator.rshift,
}


def float_binary(
    opcode: str, left: APyFloat, right: APyFloat, mode: QuantizationMode
) -> APyFloat:
    """Perform exactly one rounded operation, restoring the caller's context."""
    with APyFloatQuantizationContext(mode):
        return ARITHMETIC[opcode](left, right)


@dataclass(frozen=True)
class Operation:
    opcode: str
    operands: tuple[Value, ...]
    result: Value
    location: SourceLocation
    # Raw bit pattern for const, signed distance for shl/shr.
    immediate: int | None = None
    quantization: QuantizationMode | None = None
    overflow: OverflowMode | None = None

    def label(self) -> str:
        if self.opcode == "cast":
            return f"cast {{quant={self.quantization.name}, overflow={self.overflow.name}}}"
        if self.quantization is not None:
            return f"{self.opcode} {{round={self.quantization.name}}}"
        if self.immediate is not None:
            return f"{self.opcode} {self.immediate}"
        return self.opcode

    def evaluate(self, *args: Scalar) -> Scalar:
        fmt = self.result.format
        if self.opcode == "const":
            return fmt.from_bits(self.immediate)
        if isinstance(fmt, FloatFormat):
            if self.opcode == "fcast":
                return args[0].cast(
                    fmt.exp_bits, fmt.man_bits, fmt.bias, self.quantization
                )
            # Unary signs are exact; only binary arithmetic rounds.
            opcode = self.opcode.removeprefix("f")
            if opcode in ("neg", "pos"):
                return ARITHMETIC[opcode](args[0])
            return float_binary(opcode, args[0], args[1], self.quantization)
        if self.opcode == "cast":
            return args[0].cast(
                fmt.int_bits, fmt.frac_bits, self.quantization, self.overflow
            )
        if self.immediate is not None:
            return ARITHMETIC[self.opcode](*args, self.immediate)
        return ARITHMETIC[self.opcode](*args)


@dataclass(frozen=True)
class Kernel:
    name: str
    inputs: tuple[Value, ...]
    operations: tuple[Operation, ...]
    output: Value

    def __str__(self) -> str:
        params = ", ".join(f"{v}: {v.format}" for v in self.inputs)
        lines = [f"func @{self.name}({params}) {{"]
        for op in self.operations:
            args = ", ".join(map(str, op.operands))
            expr = f"{op.label()} {args}".rstrip()
            lines.append(f"  {op.result} = {expr} : {op.result.format}")
        return "\n".join([*lines, f"  return {self.output}", "}"])

    def print_ir(self, *, file: TextIO | None = None) -> None:
        print(self, file=file)

    def operation_counts(self) -> dict[str, int]:
        """Count IR operations, not hardware resources."""
        return dict(Counter(op.opcode for op in self.operations))

    def draw_graph(self) -> str:
        """Return Graphviz DOT, preserving even repeated operand edges."""
        lines = [f'digraph "{self.name}" {{']
        for v in self.inputs:
            lines.append(f'  "{v}" [shape=box, label="{v} : {v.format}"];')
        for op in self.operations:
            v = op.result
            lines.append(f'  "{v}" [label="{op.label()} : {v.format}"];')
            for index, src in enumerate(op.operands):
                lines.append(f'  "{src}" -> "{v}" [label="{index}"];')
        return "\n".join([*lines, f'  "{self.output}" -> "return";', "}"])

    def evaluate(self, **inputs: Scalar) -> Scalar:
        """Replay the IR on new data without calling the original function."""
        if inputs.keys() != {v.name for v in self.inputs}:
            raise ValueError("input names do not match the compiled kernel")
        for v in self.inputs:
            x = inputs[v.name]
            if not isinstance(x, (APyFixed, APyFloat)) or scalar_format(x) != v.format:
                raise ValueError(f"{v.name} must have format {v.format}")
        for op in self.operations:
            inputs[op.result.name] = op.evaluate(*(inputs[v.name] for v in op.operands))
        return inputs[self.output.name]

    def export_cpp(self, target: str = "vitis") -> str:
        """Return C++ source for the requested HLS backend."""
        from .vitis import emit_cpp

        if target != "vitis":
            raise ValueError(f"unsupported C++ target: {target}")
        return emit_cpp(self)
