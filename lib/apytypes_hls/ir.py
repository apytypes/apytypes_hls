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
    """Identify an expression in the original Python source.

    Parameters
    ----------
    filename : str
        Source file path.
    line, column : int
        One-based position of the expression.
    """

    filename: str
    line: int
    column: int

    def __str__(self) -> str:
        return f"{self.filename}:{self.line}:{self.column}"


class CompileError(ValueError):
    """Report a compilation or export failure.

    Parameters
    ----------
    message : str
        Explanation of the failure.
    location : :class:`~apytypes_hls.SourceLocation`, optional
        Offending expression, or None when no source location is known.
    """

    def __init__(self, message: str, location: SourceLocation | None = None):
        self.location = location
        super().__init__(f"{location}: {message}" if location else message)


@dataclass(frozen=True)
class FixedFormat:
    """Describe the signed fixed-point format of an :class:`~apytypes.APyFixed`.

    Parameters
    ----------
    int_bits : int
        Integer width including the sign bit.
    frac_bits : int
        Fractional width. The sum of both widths must be positive.
    """

    int_bits: int
    frac_bits: int

    def __post_init__(self):
        if type(self.int_bits) is not int or type(self.frac_bits) is not int:
            raise TypeError("fixed-point widths must be integers")
        if self.bits < 1:
            raise ValueError("fixed-point total width must be positive")

    @classmethod
    def of(cls, value: APyFixed) -> FixedFormat:
        """Read the format of a scalar.

        Parameters
        ----------
        value : :class:`~apytypes.APyFixed`
            Scalar to inspect.

        Returns
        -------
        :class:`~apytypes_hls.FixedFormat`
            Format independent of the stored value.
        """
        return cls(value.int_bits, value.frac_bits)

    @property
    def bits(self) -> int:
        """Total width, equal to ``int_bits + frac_bits``."""
        return self.int_bits + self.frac_bits

    def from_bits(self, raw: int) -> APyFixed:
        """Interpret a raw bit pattern in this format.

        Parameters
        ----------
        raw : int
            Packed bits of the scalar.

        Returns
        -------
        :class:`~apytypes.APyFixed`
            Value with the supplied encoding.
        """
        return APyFixed(raw, int_bits=self.int_bits, frac_bits=self.frac_bits)

    def from_float(self, number: int | float) -> APyFixed:
        """Convert a number to this format.

        Parameters
        ----------
        number : int or float
            Numeric value rather than a raw bit pattern.

        Returns
        -------
        :class:`~apytypes.APyFixed`
            Value converted by
            :meth:`APyFixed.from_float <apytypes.APyFixed.from_float>`.
        """
        return APyFixed.from_float(number, self.int_bits, self.frac_bits)

    def __str__(self) -> str:
        return f"fixed<{self.int_bits},{self.frac_bits}>"


@dataclass(frozen=True)
class FloatFormat:
    """Describe the format of an :class:`~apytypes.APyFloat` with one sign bit.

    Parameters
    ----------
    exp_bits : int
        Number of stored exponent bits.
    man_bits : int
        Number of stored mantissa bits, excluding the implicit leading bit.
    bias : int, optional
        Exponent bias. Defaults to ``2**(exp_bits - 1) - 1``.
    """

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
        """Read the format of a scalar.

        Parameters
        ----------
        value : :class:`~apytypes.APyFloat`
            Scalar to inspect.

        Returns
        -------
        :class:`~apytypes_hls.FloatFormat`
            Format independent of the stored value.
        """
        return cls(value.exp_bits, value.man_bits, value.bias)

    @property
    def bits(self) -> int:
        """Total width, equal to ``1 + exp_bits + man_bits``."""
        return 1 + self.exp_bits + self.man_bits

    def from_bits(self, raw: int) -> APyFloat:
        """Interpret a raw bit pattern in this format.

        Parameters
        ----------
        raw : int
            Packed bits of the scalar.

        Returns
        -------
        :class:`~apytypes.APyFloat`
            Value with the supplied encoding.
        """
        return APyFloat.from_bits(raw, self.exp_bits, self.man_bits, self.bias)

    def from_float(self, number: int | float) -> APyFloat:
        """Convert a number to this format.

        Parameters
        ----------
        number : int or float
            Numeric value rather than a raw bit pattern.

        Returns
        -------
        :class:`~apytypes.APyFloat`
            Value rounded to nearest with ties to even.
        """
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
    """Name an input to a :class:`~apytypes_hls.Kernel` or the result of an
    :class:`~apytypes_hls.Operation`.

    Parameters
    ----------
    name : str
        Unique identifier within the kernel.
    format : :class:`~apytypes_hls.FixedFormat` or :class:`~apytypes_hls.FloatFormat`
        Numerical representation of the value.
    """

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
    """Describe one typed instruction.

    Parameters
    ----------
    opcode : str
        Operation name, such as ``mul`` or ``fcast``.
    operands : tuple of :class:`~apytypes_hls.Value`
        Inputs in evaluation order.
    result : :class:`~apytypes_hls.Value`
        Named result with its inferred format.
    location : :class:`~apytypes_hls.SourceLocation`
        Expression that produced this instruction.
    immediate : int, optional
        Raw constant bits or a signed shift distance.
    quantization : :class:`~apytypes.QuantizationMode`, optional
        Effective rounding mode for arithmetic or conversion.
    overflow : :class:`~apytypes.OverflowMode`, optional
        Effective overflow policy for a fixed-point cast.
    """

    opcode: str
    operands: tuple[Value, ...]
    result: Value
    location: SourceLocation
    immediate: int | None = None
    quantization: QuantizationMode | None = None
    overflow: OverflowMode | None = None

    def label(self) -> str:
        """Format the opcode, modes and immediate for display.

        Returns
        -------
        str
            Instruction label used in the IR and graph.
        """
        if self.opcode == "cast":
            return f"cast {{quant={self.quantization.name}, overflow={self.overflow.name}}}"
        if self.quantization is not None:
            return f"{self.opcode} {{round={self.quantization.name}}}"
        if self.immediate is not None:
            return f"{self.opcode} {self.immediate}"
        return self.opcode

    def evaluate(self, *args: Scalar) -> Scalar:
        """Apply this instruction in operand order.

        Parameters
        ----------
        *args : :class:`~apytypes.APyFixed` or :class:`~apytypes.APyFloat`
            One scalar per operand.

        Returns
        -------
        :class:`~apytypes.APyFixed` or :class:`~apytypes.APyFloat`
            Result in the inferred format.
        """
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
    """Represent a compiled straight-line function.

    Parameters
    ----------
    name : str
        Name of the source function.
    inputs : tuple of :class:`~apytypes_hls.Value`
        Parameters in signature order.
    operations : tuple of :class:`~apytypes_hls.Operation`
        Instructions in evaluation order, each using inputs or earlier results.
    output : :class:`~apytypes_hls.Value`
        Returned value. Inspect ``output.format`` without running the function.
    """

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
        """Print the typed intermediate representation.

        Parameters
        ----------
        file : writable text stream, optional
            Destination. Defaults to standard output.
        """
        print(self, file=file)

    def operation_counts(self) -> dict[str, int]:
        """Count IR operations, not hardware resources.

        Returns
        -------
        collections.Counter
            Number of instructions for each opcode.
        """
        return dict(Counter(op.opcode for op in self.operations))

    def draw_graph(self) -> str:
        """Describe the kernel as a dataflow graph.

        Returns
        -------
        str
            Graphviz DOT source with one edge for each operand occurrence.
        """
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
        """Replay the IR using the recorded arithmetic modes.

        Parameters
        ----------
        **inputs : :class:`~apytypes.APyFixed` or :class:`~apytypes.APyFloat`
            Scalar values keyed by parameter name.

        Returns
        -------
        :class:`~apytypes.APyFixed` or :class:`~apytypes.APyFloat`
            Result computed by APyTypes.

        Raises
        ------
        ValueError
            If input names or formats differ from the compiled kernel.
        """
        if inputs.keys() != {v.name for v in self.inputs}:
            raise ValueError("input names do not match the compiled kernel")
        for v in self.inputs:
            x = inputs[v.name]
            if not isinstance(x, (APyFixed, APyFloat)) or scalar_format(x) != v.format:
                raise ValueError(f"{v.name} must have format {v.format}")
        for op in self.operations:
            inputs[op.result.name] = op.evaluate(*(inputs[v.name] for v in op.operands))
        return inputs[self.output.name]

    def export_cpp(
        self, target: str | None = None, *, allow_flush_to_zero: bool = False
    ) -> str:
        """Generate C++ source without invoking a synthesis tool.

        Parameters
        ----------
        target : str, optional
            Defaults to ``"ac_fixed"`` for fixed point and ``"vitis"`` for
            floating point. Use ``"ac_float"`` for Algorithmic C floating
            point, ``"catapult"`` to select the corresponding AC type and
            mark the top function, or ``"bambu"`` or ``"dynamatic"`` for
            project source.
        allow_flush_to_zero : bool, optional
            Allow Vitis ap_float to flush subnormals. Does not change replay
            or relax rounding checks.

        Returns
        -------
        str
            Typed C++ or the selected tool's C++-compatible C source.
            TrueFloat also requires the flags from :meth:`export_project`.

        Raises
        ------
        :exc:`~apytypes_hls.CompileError`
            If the target cannot represent the kernel.
        ValueError
            If the target is unknown.

        Notes
        -----
        Algorithmic C floating-point ports carry numeric values, not packed
        :class:`~apytypes.APyFloat` encodings. Use finite normal arithmetic
        or zero. Overflow, underflow and signed zero differ from APyTypes.
        """
        from ._export import emit_cpp

        return emit_cpp(self, target, allow_flush_to_zero)

    def export_c(self, target: str, *, force_c99: bool = False) -> str:
        """Generate C source for Bambu or Dynamatic.

        Parameters
        ----------
        target : {"bambu", "dynamatic"}
            Synthesis tool.
        force_c99 : bool, optional
            Use portable integer carriers even when Dynamatic can use
            exact-width ``_BitInt`` ports and arithmetic.

        Returns
        -------
        str
            C with raw integer ports for fixed point, or C
            with floating-point ports. For TrueFloat, use the accompanying
            options from :meth:`export_project` to synthesize the custom format.

        Raises
        ------
        :exc:`~apytypes_hls.CompileError`
            If a format, operation or policy is unsupported.
        ValueError
            If the target is unknown.
        """
        from ._export import emit_c

        return emit_c(self, target, force_c99)

    def export_project(self, target: str, *, force_c99: bool = False) -> dict[str, str]:
        """Generate source and a matching synthesis launcher.

        Parameters
        ----------
        target : {"bambu", "dynamatic"}
            Bambu uses ac_fixed for fixed point and TrueFloat for floating
            point. Dynamatic uses C with integer or floating-point ports.
        force_c99 : bool, optional
            Force portable fixed-point C99 instead of Bambu ac_fixed or
            Dynamatic ``_BitInt``. Does not affect floating-point projects.

        Returns
        -------
        dict of str to str
            Filenames mapped to text. Write with LF newlines in a dedicated
            directory and run ``sh run.sh`` there to generate RTL.

        Raises
        ------
        :exc:`~apytypes_hls.CompileError`
            If the selected backend cannot represent the kernel.
        ValueError
            If the target is unknown.
        """
        from ._export import emit_project

        return emit_project(self, target, force_c99)
