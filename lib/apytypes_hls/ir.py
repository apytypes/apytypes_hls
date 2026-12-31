"""Typed static single assignment IR with structured control flow."""

from __future__ import annotations

import operator
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import TextIO

from apytypes import (
    APyCFixed,
    APyCFixedArray,
    APyCFloat,
    APyCFloatArray,
    APyFixed,
    APyFixedArray,
    APyFloat,
    APyFloatArray,
    APyFloatQuantizationContext,
    OverflowMode,
    QuantizationMode,
)
from xdsl.dialects.builtin import ModuleOp

from .directives import _MemoryDirective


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
class ComplexFixedFormat:
    """Signed complex fixed point with identical real and imaginary formats.

    Integer and fractional widths describe one component. The storage
    width counts both components, with real in the low bits of a packed word.
    """

    int_bits: int
    frac_bits: int

    def __post_init__(self):
        FixedFormat(self.int_bits, self.frac_bits)

    @classmethod
    def of(cls, value: APyCFixed) -> ComplexFixedFormat:
        """Read the component widths without inspecting sample bits."""
        return cls(value.int_bits, value.frac_bits)

    @property
    def component(self) -> FixedFormat:
        """Format of either real-valued component."""
        return FixedFormat(self.int_bits, self.frac_bits)

    @property
    def bits(self) -> int:
        """Total storage width of a complex word."""
        return 2 * self.component.bits

    def from_bits(self, raw: int | tuple[int, int]) -> APyCFixed:
        """Decode a packed word or a (real, imaginary) bit-pattern pair."""
        if isinstance(raw, int):
            width = self.component.bits
            raw = (raw & ((1 << width) - 1), raw >> width)
        return APyCFixed(raw, self.int_bits, self.frac_bits)

    def from_float(self, number: int | float | complex) -> APyCFixed:
        """Convert a numeric value using APyTypes component rounding."""
        return APyCFixed.from_float(number, self.int_bits, self.frac_bits)

    def __str__(self):
        return f"cfixed<{self.int_bits},{self.frac_bits}>"


def raw_bits(value):
    """IR constants use a single unsigned integer even for complex words."""
    raw = value.to_bits()
    if isinstance(value, (APyCFixed, APyCFloat)):
        return raw[0] | (raw[1] << value.bits)
    return raw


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


@dataclass(frozen=True)
class ComplexFloatFormat:
    """Complex floating point with one shared exponent layout and bias.

    Each component has its own sign, exponent and mantissa. Packed words
    store the real component in the low bits and the imaginary in the high.
    """

    exp_bits: int
    man_bits: int
    bias: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "bias", self.component.bias)

    @classmethod
    def of(cls, value: APyCFloat) -> ComplexFloatFormat:
        """Read the layout without inspecting sample bits."""
        return cls(value.exp_bits, value.man_bits, value.bias)

    @property
    def component(self) -> FloatFormat:
        """Format of either real-valued component."""
        return FloatFormat(self.exp_bits, self.man_bits, self.bias)

    @property
    def bits(self) -> int:
        """Total storage width including both components."""
        return 2 * self.component.bits

    def from_bits(self, raw: int | tuple[int, int]) -> APyCFloat:
        """Decode a packed word or a (real, imaginary) bit-pattern pair."""
        if isinstance(raw, int):
            width = self.component.bits
            raw = (raw & ((1 << width) - 1), raw >> width)
        return APyCFloat.from_bits(raw, self.exp_bits, self.man_bits, self.bias)

    def from_float(self, number: int | float | complex) -> APyCFloat:
        """Round a real or complex number to this layout."""
        return APyCFloat.from_complex(number, self.exp_bits, self.man_bits, self.bias)

    def __str__(self) -> str:
        return f"cfloat<{self.exp_bits},{self.man_bits},{self.bias}>"


ComplexFormat = ComplexFixedFormat | ComplexFloatFormat
FloatingFormat = FloatFormat | ComplexFloatFormat


@dataclass(frozen=True)
class BoolFormat:
    """A one-bit logical value, distinct from signed one-bit fixed point."""

    bits = 1

    def __str__(self) -> str:
        return "bool"


@dataclass(frozen=True)
class IndexFormat:
    """Signed integer with inclusive bounds declared on ports or inferred in IR.

    Unlike a fixed-point value, an index uses Python integer arithmetic.
    Its width describes sufficient storage, not a wrapping policy.
    """

    lower: int
    upper: int

    def __post_init__(self):
        if type(self.lower) is not int or type(self.upper) is not int:
            raise TypeError("index bounds must be integers")
        if self.lower > self.upper:
            raise ValueError("empty index interval")

    @property
    def bits(self) -> int:
        """Minimum signed two's-complement width covering the interval."""
        return 1 + max(0, ~self.lower, self.upper).bit_length()

    def __str__(self):
        return f"index<{self.lower},{self.upper}>"


Array = APyFixedArray | APyCFixedArray | APyFloatArray | APyCFloatArray


@dataclass(frozen=True)
class ArrayFormat:
    """Describe a statically shaped memory, independent of its contents.

    Parameters
    ----------
    element : FixedFormat, ComplexFixedFormat, FloatFormat or ComplexFloatFormat
        Format of one word.
    shape : int or tuple of int
        Positive extents in Python indexing order. An integer denotes a vector.
    """

    element: FixedFormat | ComplexFixedFormat | FloatingFormat
    shape: tuple[int, ...] | int

    def __post_init__(self):
        if not isinstance(
            self.element, (FixedFormat, ComplexFixedFormat, FloatingFormat)
        ):
            raise TypeError("expected a fixed or floating-point element format")
        if type(self.shape) is int:
            object.__setattr__(self, "shape", (self.shape,))
        if (
            not isinstance(self.shape, tuple)
            or not self.shape
            or any(type(n) is not int or n <= 0 for n in self.shape)
        ):
            raise ValueError("array shape must have positive static integer dimensions")

    @classmethod
    def of(cls, value: Array) -> ArrayFormat:
        """Read the shape and element format without inspecting sample data."""
        if isinstance(value, APyFixedArray):
            element = FixedFormat(value.int_bits, value.frac_bits)
        elif isinstance(value, APyCFixedArray):
            element = ComplexFixedFormat(value.int_bits, value.frac_bits)
        elif isinstance(value, APyFloatArray):
            element = FloatFormat(value.exp_bits, value.man_bits, value.bias)
        elif isinstance(value, APyCFloatArray):
            element = ComplexFloatFormat(value.exp_bits, value.man_bits, value.bias)
        else:
            raise TypeError("expected an APyTypes array")
        return cls(element, value.shape)

    @property
    def bits(self) -> int:
        """Total bit count across all words."""
        return prod(self.shape) * self.element.bits

    def zeros(self) -> Array:
        """Create a fresh zero-filled APyTypes array with this layout."""
        f = self.element
        if isinstance(f, FixedFormat):
            return APyFixedArray.zeros(self.shape, f.int_bits, f.frac_bits)
        if isinstance(f, ComplexFixedFormat):
            return APyCFixedArray.zeros(self.shape, f.int_bits, f.frac_bits)
        cls = APyCFloatArray if isinstance(f, ComplexFloatFormat) else APyFloatArray
        return cls.zeros(self.shape, f.exp_bits, f.man_bits, f.bias)

    def __str__(self):
        return str(self.element) + "".join(f"[{n}]" for n in self.shape)


Scalar = APyFixed | APyCFixed | APyFloat | APyCFloat | bool | int
Format = (
    FixedFormat
    | ComplexFixedFormat
    | ComplexFloatFormat
    | FloatFormat
    | BoolFormat
    | IndexFormat
    | ArrayFormat
)


def scalar_format(value: Scalar) -> Format:
    if isinstance(value, bool):
        return BoolFormat()
    if type(value) is int:
        return IndexFormat(value, value)
    if isinstance(value, APyFloat):
        return FloatFormat.of(value)
    if isinstance(value, APyCFloat):
        return ComplexFloatFormat.of(value)
    if isinstance(value, APyCFixed):
        return ComplexFixedFormat.of(value)
    return FixedFormat.of(value)


@dataclass(frozen=True)
class Value:
    """Name an input to a :class:`~apytypes_hls.Kernel` or the result of an
    :class:`~apytypes_hls.Operation`.

    Parameters
    ----------
    name : str
        Unique identifier within the kernel.
    format : scalar or array format
        A :class:`~apytypes_hls.FixedFormat`, :class:`~apytypes_hls.ComplexFixedFormat`,
        :class:`~apytypes_hls.FloatFormat`, :class:`~apytypes_hls.ComplexFloatFormat`,
        :class:`~apytypes_hls.BoolFormat`, :class:`~apytypes_hls.IndexFormat`
        or :class:`~apytypes_hls.ArrayFormat`.
    """

    name: str
    format: Format

    @property
    def word(self):
        """Scalar format of one port word or memory element."""
        return (
            self.format.element if isinstance(self.format, ArrayFormat) else self.format
        )

    def __str__(self) -> str:
        return f"%{self.name}"


def _complex_word(re, im):
    raw = re.to_bits(), im.to_bits()
    if isinstance(re, APyFloat):
        return APyCFloat.from_bits(raw, re.exp_bits, re.man_bits, re.bias)
    return APyCFixed(raw, re.int_bits, re.frac_bits)


COMPLEX_OPS = {
    "real": operator.attrgetter("real"),
    "imag": operator.attrgetter("imag"),
    "conj": operator.methodcaller("conj"),
    "complex": _complex_word,
}


def _divide(x, y, shift=None):
    """Optionally generate fewer quotient bits for a lowered real division."""
    quotient = x / y
    if shift is None:
        return quotient
    # Truncation toward zero is composable. Dropping these bits in replay
    # matches shifting the dividend less before the hardware divide.
    return quotient.cast(
        quotient.int_bits,
        quotient.frac_bits - (y.bits - shift),
        QuantizationMode.TRN_ZERO,
        OverflowMode.WRAP,
    )


ARITHMETIC = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": _divide,
    "neg": operator.neg,
    "pos": operator.pos,
    "abs": operator.abs,
    "shl": operator.lshift,
    "shr": operator.rshift,
}

INDEX_ARITHMETIC = {
    "iadd": operator.add,
    "isub": operator.sub,
    "imul": operator.mul,
    "ifloordiv": operator.floordiv,
    "imod": operator.mod,
    "iand": operator.and_,
    "ior": operator.or_,
    "ixor": operator.xor,
}


def float_binary(
    opcode: str,
    left: APyFloat | APyCFloat,
    right: APyFloat | APyCFloat,
    mode: QuantizationMode,
) -> APyFloat | APyCFloat:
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
        Raw constant bits, a signed integer literal or a shift distance.
        For lowered real division, the raw numerator shift (by default
        the divisor width).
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

    def evaluate(self, *args: Scalar | Array) -> Scalar | Array:
        """Apply this instruction in operand order.

        Parameters
        ----------
        *args : scalar or array
            One value per operand, in program order.

        Returns
        -------
        scalar or array
            Result in the inferred format.
        """
        fmt = self.result.format
        if self.opcode in COMPLEX_OPS:
            return COMPLEX_OPS[self.opcode](*args)
        if self.opcode == "load":
            return args[0][args[1:]]
        if self.opcode in ("zeros", "alloc"):
            return fmt.zeros()
        if self.opcode in ("array", "rom"):
            memory = fmt.zeros()
            for pos, value in zip(product(*(range(n) for n in fmt.shape)), args):
                memory[pos] = value
            return memory
        if isinstance(fmt, IndexFormat):
            if self.opcode == "iconst":
                return self.immediate
            if self.opcode == "icast":
                return args[0]
            return INDEX_ARITHMETIC[self.opcode](*args)
        if self.opcode == "from_index":
            return fmt.from_float(args[0])
        if isinstance(fmt, BoolFormat):
            if self.opcode == "const":
                return bool(self.immediate)
            if self.opcode == "not":
                return not args[0]
            return COMPARISONS[self.opcode](*args)
        if self.opcode == "const":
            return fmt.from_bits(self.immediate)
        if isinstance(fmt, FloatingFormat):
            if self.opcode == "fcast":
                return args[0].cast(
                    fmt.exp_bits, fmt.man_bits, fmt.bias, self.quantization
                )
            # Unary signs are exact; only binary arithmetic rounds.
            opcode = self.opcode.removeprefix("f")
            if opcode in ("neg", "pos", "abs"):
                return ARITHMETIC[opcode](args[0])
            return float_binary(opcode, args[0], args[1], self.quantization)
        if self.opcode == "cast":
            return args[0].cast(
                fmt.int_bits, fmt.frac_bits, self.quantization, self.overflow
            )
        if self.immediate is not None:
            return ARITHMETIC[self.opcode](*args, self.immediate)
        return ARITHMETIC[self.opcode](*args)


COMPARISONS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


@dataclass(frozen=True)
class Comparison:
    """A scalar predicate, evaluated only on entry to its branch."""

    left: Value
    symbol: str
    right: Value

    def __str__(self):
        return f"{self.left} {self.symbol} {self.right}"


@dataclass(frozen=True)
class Region:
    """A nested block and the SSA values it yields to its parent."""

    operations: tuple[Instruction, ...]
    outputs: tuple[Value, ...]


@dataclass(frozen=True)
class If:
    """Execute one region and bind its outputs to the branch results."""

    condition: Comparison | Value
    then_body: Region
    else_body: Region
    results: tuple[Value, ...]
    location: SourceLocation
    opcode = "if"


@dataclass(frozen=True)
class For:
    """Repeat a region up to a positive, static trip count.

    Arguments start at the initial values. Each iteration rebinds them in
    parallel from the leading outputs. Any additional outputs are locals
    defined in the loop, available after the final iteration.
    If present, the induction value is start + iteration * step. For grouped
    iterations this is the first index in the group and step is the group stride.
    If stop is present, exit after committing the first group that yields true.
    """

    trip_count: int
    initial: tuple[Value, ...]
    arguments: tuple[Value, ...]
    body: Region
    results: tuple[Value, ...]
    location: SourceLocation
    induction: Value | None = None
    start: int = 0
    step: int = 1
    stop: Value | None = None
    opcode = "for"


@dataclass(frozen=True)
class CheckBound:
    """Replay-only final while test, skipped on exhaustion, break or return.

    The test region is not hardware and is not included in operation counts.
    """

    stopped: Value | None
    test: Region
    limit: int
    location: SourceLocation
    opcode = "check_bound"


@dataclass(frozen=True)
class Store:
    """Write one word to a memory in program order, visible through all aliases."""

    memory: Value
    indices: tuple[Value, ...]
    value: Value
    location: SourceLocation
    opcode = "store"


Instruction = Operation | Store | If | For | CheckBound


def _walk(ops: tuple[Instruction, ...]) -> Iterator[Instruction]:
    for op in ops:
        yield op
        if isinstance(op, If):
            yield from _walk(op.then_body.operations)
            yield from _walk(op.else_body.operations)
        elif isinstance(op, For):
            yield from _walk(op.body.operations)


def _values(values):
    return ", ".join(map(str, values))


def _map_tuple(value, fn):
    if isinstance(value, tuple):
        return tuple(_map_tuple(v, fn) for v in value)
    return fn(value)


def _leaves(value):
    if isinstance(value, tuple):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _print_block(ops, indent):
    for op in ops:
        if isinstance(op, Store):
            yield f"{indent}store {op.value}, {op.memory}[{_values(op.indices)}]"
            continue
        if isinstance(op, Operation):
            expr = f"{op.label()} {_values(op.operands)}".rstrip()
            yield f"{indent}{op.result} = {expr} : {op.result.format}"
            continue
        if isinstance(op, CheckBound):
            guard = f" unless {op.stopped}" if op.stopped is not None else ""
            yield f"{indent}check_bound {op.limit}{guard} {{"
            yield from _print_block(op.test.operations, indent + "  ")
            yield f"{indent}  assert not {op.test.outputs[0]}"
            yield f"{indent}}}"
            continue
        lhs = f"{_values(op.results)} = " if op.results else ""
        if isinstance(op, If):
            yield f"{indent}{lhs}if {op.condition} {{"
            regions = (op.then_body, op.else_body)
        else:
            args = ", ".join(f"{a} = {v}" for a, v in zip(op.arguments, op.initial))
            index = ""
            if op.induction is not None:
                index = f" {op.induction}: {op.induction.format} = {op.start} step {op.step}"
            yield f"{indent}{lhs}for {op.trip_count}{index} iter_args({args}) {{"
            regions = (op.body,)
        for i, region in enumerate(regions):
            if i:
                yield f"{indent}}} else {{"
            yield from _print_block(region.operations, indent + "  ")
            yield f"{indent}  yield {_values(region.outputs)}".rstrip()
            if isinstance(op, For) and op.stop is not None:
                yield f"{indent}  break if {op.stop}"
        types = ", ".join(str(v.format) for v in op.results)
        suffix = f" : {types}" if types else ""
        yield f"{indent}}}{suffix}"


def _execute(ops, values):
    for op in ops:
        if isinstance(op, Store):
            values[op.memory][tuple(values[i] for i in op.indices)] = values[op.value]
            continue
        if isinstance(op, Operation):
            values[op.result] = op.evaluate(*(values[v] for v in op.operands))
            continue
        if isinstance(op, CheckBound):
            if op.stopped is None or not values[op.stopped]:
                _execute(op.test.operations, values)
                if values[op.test.outputs[0]]:
                    raise ValueError(
                        f"{op.location}: while loop exceeded max_iterations({op.limit})"
                    )
            continue
        if isinstance(op, If):
            c = op.condition
            test = (
                values[c]
                if isinstance(c, Value)
                else COMPARISONS[c.symbol](values[c.left], values[c.right])
            )
            region = op.then_body if test else op.else_body
            _execute(region.operations, values)
            outputs = [values[v] for v in region.outputs]
        else:
            outputs = [values[v] for v in op.initial]
            for iteration in range(op.trip_count):
                if op.induction is not None:
                    values[op.induction] = op.start + iteration * op.step
                values.update(zip(op.arguments, outputs))
                _execute(op.body.operations, values)
                outputs = [values[v] for v in op.body.outputs]
                if op.stop is not None and values[op.stop]:
                    break
        values.update(zip(op.results, outputs))


@dataclass(frozen=True)
class Kernel:
    """Represent a compiled function with scalar and memory ports.

    Parameters
    ----------
    name : str
        Name of the source function.
    inputs : tuple of :class:`~apytypes_hls.Value`
        Parameters in signature order.
    operations : tuple
        Top-level operations, memory accesses, branches and loops in evaluation order.
    output : :class:`~apytypes_hls.Value` or tuple
        Returned value or nested tuple of values. Empty for a buffer-only kernel.
    memory_directives : tuple, optional
        Interface and partition requests for array ports.
    """

    name: str
    inputs: tuple[Value, ...]
    operations: tuple[Instruction, ...]
    output: Value | tuple
    memory_directives: tuple[_MemoryDirective, ...] = ()

    @property
    def written_memories(self) -> frozenset[Value]:
        """Memories that may be written on any path."""
        return frozenset(op.memory for op in self.walk() if isinstance(op, Store))

    @property
    def outputs(self) -> tuple[Value, ...]:
        """Output ports in left-to-right order, including nested tuples."""
        return tuple(_leaves(self.output))

    def __str__(self) -> str:
        params = ", ".join(f"{v}: {v.format}" for v in self.inputs)
        lines = [f"func @{self.name}({params}) {{"]
        lines.extend(_print_block(self.operations, "  "))
        return "\n".join([*lines, f"  return {_values(self.outputs)}", "}"])

    def walk(self) -> Iterator[Instruction]:
        """Visit each instruction once, descending into both arms and loop bodies."""
        return _walk(self.operations)

    def scalar_operations(self) -> Iterator[Operation]:
        """Visit scalar operations in all regions, including untaken branches."""
        return (op for op in self.walk() if isinstance(op, Operation))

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
        dict
            Number of instructions for each opcode, counting both arms and
            one copy of each loop body, not the dynamic execution count.
        """
        return dict(Counter(op.opcode for op in self.walk()))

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
        for index, op in enumerate(self.walk()):
            if isinstance(op, Store):
                lines.append(f'  "store{index}" [shape=box, label="store"];')
                for src in (op.value, *op.indices):
                    lines.append(f'  "{src}" -> "store{index}";')
                lines.append(f'  "store{index}" -> "{op.memory}" [label="write"];')
                continue
            if isinstance(op, Operation):
                v = op.result
                lines.append(f'  "{v}" [label="{op.label()} : {v.format}"];')
                for i, src in enumerate(op.operands):
                    lines.append(f'  "{src}" -> "{v}" [label="{i}"];')
                continue
            control = f"control{index}"
            if isinstance(op, CheckBound):
                lines.append(
                    f'  "{control}" [shape=box, label="check_bound {op.limit}"];'
                )
                if op.stopped is not None:
                    lines.append(f'  "{op.stopped}" -> "{control}" [label="skip"];')
                continue
            if isinstance(op, If):
                lines.append(
                    f'  "{control}" [shape=diamond, label="if {op.condition}"];'
                )
                c = op.condition
                for src in (c,) if isinstance(c, Value) else (c.left, c.right):
                    lines.append(f'  "{src}" -> "{control}";')
                regions = [("then", op.then_body), ("else", op.else_body)]
            else:
                lines.append(f'  "{control}" [shape=box, label="for {op.trip_count}"];')
                if op.stop is not None:
                    lines.append(f'  "{op.stop}" -> "{control}" [label="break"];')
                if op.induction is not None:
                    v = op.induction
                    lines.append(f'  "{v}" [label="{v} : {v.format}"];')
                    lines.append(
                        f'  "{control}" -> "{v}" [label="start {op.start}, step {op.step}"];'
                    )
                for arg, init, src in zip(op.arguments, op.initial, op.body.outputs):
                    lines.append(f'  "{init}" -> "{arg}" [label="init"];')
                    lines.append(f'  "{src}" -> "{arg}" [label="next"];')
                regions = [("yield", op.body)]
            for v in op.results:
                lines.append(f'  "{v}" [label="{v} : {v.format}"];')
                lines.append(f'  "{control}" -> "{v}" [style=dashed];')
            for label, region in regions:
                for src, v in zip(region.outputs, op.results):
                    lines.append(f'  "{src}" -> "{v}" [label="{label}"];')
        for index, value in enumerate(self.outputs):
            label = f' [label="{index}"]' if isinstance(self.output, tuple) else ""
            lines.append(f'  "{value}" -> "return"{label};')
        return "\n".join([*lines, "}"])

    def evaluate(self, **inputs: Scalar | Array) -> Scalar | Array | tuple | None:
        """Replay the IR using the recorded arithmetic modes.

        Parameters
        ----------
        **inputs : scalar or array
            Runtime values keyed by port name. Stores update the supplied
            :class:`~apytypes.APyFixedArray`, :class:`~apytypes.APyCFixedArray`,
            :class:`~apytypes.APyFloatArray` or :class:`~apytypes.APyCFloatArray`
            in place. Writable ports must not alias other ports.

        Returns
        -------
        scalar, array, tuple or None
            Result computed by the kernel, preserving tuple structure.

        Raises
        ------
        ValueError
            If input names or formats differ from the compiled kernel, or a
            while loop exceeds its declared iteration bound.
        """
        if inputs.keys() != {v.name for v in self.inputs}:
            raise ValueError("input names do not match the compiled kernel")
        written = self.written_memories
        for v in self.inputs:
            x = inputs[v.name]
            if isinstance(v.format, ArrayFormat):
                if not isinstance(x, Array) or ArrayFormat.of(x) != v.format:
                    raise ValueError(f"{v.name} must have format {v.format}")
                if v in written and any(
                    other != v.name and y is x for other, y in inputs.items()
                ):
                    raise ValueError(
                        f"writable memory {v.name} cannot alias another port"
                    )
            elif isinstance(v.format, IndexFormat):
                if type(x) is not int or not v.format.lower <= x <= v.format.upper:
                    raise ValueError(f"{v.name} must be an integer in {v.format}")
            elif (
                not isinstance(x, (APyFixed, APyCFixed, APyFloat, APyCFloat, bool))
                or scalar_format(x) != v.format
            ):
                raise ValueError(f"{v.name} must have format {v.format}")
        values = {v: inputs[v.name] for v in self.inputs}
        _execute(self.operations, values)
        if not self.outputs:
            return None
        return _map_tuple(self.output, values.__getitem__)

    def lower_complex(self, *, multiplication: str = "4m") -> Kernel:
        """Expand complex words into real/imaginary ports and real arithmetic.

        Parameters
        ----------
        multiplication : {"4m", "3m"}
            Use four real products or trade one product for wider inputs
            and three pre-additions. Also applies to division numerators.
            Both retain full fixed-point precision. Complex floating point
            requires ``"4m"`` to preserve intermediate rounding.

        Returns
        -------
        Kernel
            Independent IR with paired inputs and tuple results in real,
            imaginary order. Each complex array becomes two real arrays.
        """
        from ._complex import lower_complex

        if multiplication not in ("3m", "4m"):
            raise ValueError("multiplication must be 3m or 4m")
        return lower_complex(self, split=True, multiplication=multiplication)

    def export_cpp(
        self,
        target: str | None = None,
        *,
        allow_flush_to_zero: bool = False,
        complex_layout: str = "auto",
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
        complex_layout : {"auto", "native", "split"}
            Use native complex words for Algorithmic C, Catapult and Vitis
            or split each complex port into real and imaginary components.
            Bambu and Dynamatic use split ports in auto mode.

        Returns
        -------
        str
            Typed C++ or the selected tool's C++-compatible C source.
            Tuple returns use one output reference per leaf in C++ or
            one pointer per leaf in C, in :attr:`outputs` order.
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

        return emit_cpp(self, target, allow_flush_to_zero, complex_layout)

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
            with floating-point ports. Tuple results use one pointer per
            leaf in :attr:`outputs` order. For TrueFloat, use the accompanying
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

    def to_mlir(self) -> ModuleOp:
        """Build and verify an xDSL module using the registered APy dialect.

        Returns
        -------
        xdsl.dialects.builtin.ModuleOp
            A new module suitable for inspection and transformation. For
            serialized assembly, use :meth:`export_mlir`.
        """
        from ._mlir import build_module

        return build_module(self)

    def export_mlir(self, *, debug: bool = False) -> str:
        """Export a high-level MLIR module without invoking an MLIR toolchain.

        Parameters
        ----------
        debug : bool, optional
            Include Python source locations in the emitted operations.

        Returns
        -------
        str
            One function using the APy dialect and structured control flow.
            Array ports are mutable references; tuple results are flattened
            in :attr:`outputs` order. This is not a hardware lowering.
        """
        from ._mlir import emit_mlir

        return emit_mlir(self, debug=debug)

    def export_xls(self) -> str:
        """Generate Google XLS IR without invoking the XLS toolchain.

        Returns
        -------
        str
            A package with one top function. Fixed-point and integer ports carry
            two's-complement bits; Boolean ports carry one bit. Branches
            become selects and bounded loops are fully expanded.
            Tuple results concatenate :attr:`outputs` most significant first.
            Complex words have the real component in the low bits and imaginary
            component in the high bits. Array word zero occupies the low bits.
            Written inputs not already
            returned are appended to the result in parameter order.
            Reserved names (including the output port ``out``) receive
            trailing underscores to keep the generated names distinct.

        Raises
        ------
        :exc:`~apytypes_hls.CompileError`
            If the kernel uses floating point or an unsupported cast.
        """
        from .xls import emit_ir

        return emit_ir(self)

    def export_project(self, target: str, *, force_c99: bool = False) -> dict[str, str]:
        """Generate source and a matching synthesis launcher.

        Parameters
        ----------
        target : {"bambu", "dynamatic", "xls"}
            Bambu uses ac_fixed for fixed point and TrueFloat for floating
            point. Dynamatic uses C with integer or floating-point ports.
            Google XLS uses :meth:`export_xls` and emits combinational Verilog.
        force_c99 : bool, optional
            Force portable fixed-point C99 instead of Bambu ac_fixed or
            Dynamatic ``_BitInt``. Does not apply to XLS or floating point.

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
