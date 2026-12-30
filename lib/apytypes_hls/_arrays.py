"""Lower statically shaped APyTypes arrays to ordered memory operations and loops."""

import ast
from dataclasses import dataclass
from itertools import product
from math import prod

import apytypes
from apytypes import (
    APyFixed,
    APyFixedAccumulatorContext,
    APyFixedArray,
    APyFloatAccumulatorContext,
    APyFloatArray,
    OverflowMode,
    QuantizationMode,
)

from .ir import (
    ArrayFormat,
    CompileError,
    FixedFormat,
    FloatFormat,
    For,
    IndexFormat,
    Operation,
    Region,
    Store,
    Value,
    _leaves,
    float_binary,
)

ARRAY_TYPES = (APyFixedArray, APyFloatArray)
ARRAY_CONSTRUCTORS = (
    apytypes.zeros,
    apytypes.ones,
    apytypes.zeros_like,
    apytypes.ones_like,
    *ARRAY_TYPES,
    APyFixedArray.from_float,
    APyFloatArray.from_float,
    APyFloatArray.from_bits,
    APyFixedArray.zeros,
    APyFloatArray.zeros,
    APyFixedArray.ones,
    APyFloatArray.ones,
)


def is_array(value):
    return isinstance(value, Value) and isinstance(value.format, ArrayFormat)


def check_directives(kernel):
    roms = {op.result for op in kernel.scalar_operations() if op.opcode == "rom"}
    for op in kernel.walk():
        if isinstance(op, Store) and op.memory in roms:
            raise CompileError(
                "captured arrays are read-only; use copy() or a memory port",
                op.location,
            )
    ports = {v.name: v for v in kernel.inputs if is_array(v)}
    seen = set()
    for d in kernel.memory_directives:
        if d.port not in ports:
            raise CompileError(f"expected an array port: {d.port}")
        memory = ports[d.port]
        if (d.port, d.dim) in seen:
            raise CompileError(f"duplicate memory directive for {d.port}")
        seen.add((d.port, d.dim))
        if d.dim is not None:
            shape = memory.format.shape
            if d.dim > len(shape) or (d.factor or 1) > shape[d.dim - 1]:
                raise CompileError(f"partition exceeds shape of {d.port}")
            if any(
                other.port == d.port and other.kind == "m_axi"
                for other in kernel.memory_directives
            ):
                raise CompileError("m_axi ports cannot be partitioned")
        if (d.storage_type or "").startswith(
            "rom"
        ) and memory in kernel.written_memories:
            raise CompileError(f"cannot write to ROM port {d.port}")


@dataclass(frozen=True)
class Accumulator:
    format: FixedFormat | FloatFormat
    quantization: QuantizationMode
    overflow: OverflowMode | None = None

    @classmethod
    def fixed(
        cls, int_bits=None, frac_bits=None, quantization=None, overflow=None, bits=None
    ):
        APyFixedAccumulatorContext(int_bits, frac_bits, quantization, overflow, bits)
        fmt = FixedFormat.of(APyFixed(0, int_bits, frac_bits, bits))
        return cls(
            fmt, quantization or QuantizationMode.TRN, overflow or OverflowMode.WRAP
        )

    @classmethod
    def floating(
        cls, current, exp_bits=None, man_bits=None, bias=None, quantization=None
    ):
        APyFloatAccumulatorContext(exp_bits, man_bits, bias, quantization)
        return cls(FloatFormat(exp_bits, man_bits, bias), quantization or current)


class ArrayLowering:
    """Memory lowering shared by subscripts, iterators and bulk operations."""

    def allocate(self, node, fmt):
        memory = self.fresh(fmt)
        self.ops.append(Operation("zeros", (), memory, self.location(node)))
        return memory

    def array_constructor(self, node, callee, args, kwargs):
        if callee in (apytypes.zeros_like, apytypes.ones_like):
            if (
                len(args) != 1
                or not is_array(args[0])
                or any(isinstance(v, Value) for v in kwargs.values())
            ):
                raise self.error(node, "expected an array and static bit specifiers")
            source = args[0].format
            prototype = callee(ArrayFormat(source.element, 1).zeros(), **kwargs)
            return self.filled(node, source.shape, prototype)
        if any(isinstance(v, Value) for v in _leaves((*args, *kwargs.values()))):
            raise self.error(node, "array constructors require static arguments")
        if callee in (
            APyFixedArray.zeros,
            APyFloatArray.zeros,
            apytypes.zeros,
            APyFixedArray.ones,
            APyFloatArray.ones,
            apytypes.ones,
        ):
            # Validate the layout on a single word, not a potentially huge buffer.
            if args:
                shape, *args = args
            elif "shape" in kwargs:
                shape = kwargs.pop("shape")
            else:
                raise self.error(node, "expected a static array shape")
            return self.filled(node, shape, callee((1,), *args, **kwargs))
        return self.array_literal(node, callee(*args, **kwargs))

    def filled(self, node, shape, prototype):
        fmt = ArrayFormat(ArrayFormat.of(prototype).element, shape)
        if prototype[0].to_bits() == 0:
            return self.allocate(node, fmt)
        word = self.constant(node, prototype[0])
        return self.array_map(node, fmt.shape, lambda pos: word)

    def array_literal(self, node, data, *, readonly=False):
        memory = self.fresh(ArrayFormat.of(data))
        elements = tuple(
            self.constant(node, data[pos])
            for pos in product(*(range(n) for n in data.shape))
        )
        self.ops.append(
            Operation(
                "rom" if readonly else "array", elements, memory, self.location(node)
            )
        )
        return memory

    def indices(self, node, memory, pos):
        shape = memory.format.shape
        if len(pos) != len(shape):
            raise self.error(
                node, f"expected {len(shape)} array indices, got {len(pos)}"
            )
        result = []
        for index, n in zip(pos, shape):
            if type(index) is int:
                if not -n <= index < n:
                    raise self.error(
                        node, f"array index {index} out of bounds for dimension {n}"
                    )
                index = index % n
            index = self.index_operand(node, index, self.ops)
            if index.format.lower < -n or index.format.upper >= n:
                raise self.error(
                    node,
                    f"array index {index.format} may be out of bounds for dimension {n}",
                )
            if index.format.lower < 0:
                index = self.index_binary(node, "imod", index, n)
            result.append(index)
        return tuple(result)

    def load(self, node, memory, pos):
        indices = self.indices(node, memory, pos)
        return self.emit(node, "load", (memory, *indices), memory.word.from_bits(0))

    def store(self, node, memory, pos, value):
        if not is_array(memory):
            raise self.error(node, "expected an APyTypes array assignment target")
        if not isinstance(value, Value) or value.format != memory.word:
            raise self.error(
                node, f"array store requires {memory.word}; cast the value explicitly"
            )
        self.ops.append(
            Store(memory, self.indices(node, memory, pos), value, self.location(node))
        )

    def array_loop(self, node, shape, body, initial=None):
        """Nest counted loops, optionally threading one ordered accumulator."""

        def nest(pos, acc):
            if len(pos) == len(shape):
                return body(pos, acc)
            count = shape[len(pos)]
            index = self.fresh(IndexFormat(0, count - 1))
            arg = self.fresh(acc.format) if acc is not None else None
            ops, _, value = self.capture(self.env, lambda: nest((*pos, index), arg))
            init, args, yields, results = (), (), (), ()
            if acc is not None:
                init, args, yields, results = (
                    (acc,),
                    (arg,),
                    (value,),
                    (self.fresh(acc.format),),
                )
            self.ops.append(
                For(
                    count,
                    init,
                    args,
                    Region(tuple(ops), yields),
                    results,
                    self.location(node),
                    index,
                )
            )
            return results[0] if results else None

        return nest((), initial)

    def array_map(self, node, shape, item):
        if not shape:
            return item(())
        # Infer the element format from the actual body, then place allocation
        # outside every loop. No sample data or speculative arithmetic is needed.
        output = None

        def body(pos, _):
            nonlocal output
            value = item(pos)
            output = self.fresh(ArrayFormat(value.format, shape))
            self.store(node, output, pos, value)

        ops, _, _ = self.capture(self.env, lambda: self.array_loop(node, shape, body))
        self.ops.append(Operation("alloc", (), output, self.location(node)))
        self.ops.extend(ops)
        return output

    def array_binary(self, node, left, right):
        if isinstance(node.op, ast.MatMult):
            return self.matmul(node, left, right)
        if not isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.LShift, ast.RShift)
        ):
            raise self.error(node, "unsupported array operator")
        arrays = [v for v in (left, right) if is_array(v)]
        shape = arrays[0].format.shape
        if any(v.format.shape != shape for v in arrays):
            raise self.error(node, "elementwise array shapes must match")

        def item(pos):
            a, b = (
                self.load(node, v, pos) if is_array(v) else v for v in (left, right)
            )
            return self.binary(node, a, b)

        return self.array_map(node, shape, item)

    def array_sum(self, node, memory, axis=None):
        shape = memory.format.shape
        axes = (
            tuple(range(len(shape)))
            if axis is None
            else (axis if isinstance(axis, tuple) else (axis,))
        )
        if any(type(i) is not int or not 0 <= i < len(shape) for i in axes):
            raise self.error(node, "invalid static sum axis")
        reduced = set(axes)
        if len(reduced) != len(axes) or not axes:
            raise self.error(node, "expected distinct sum axes")
        inner = tuple(n for i, n in enumerate(shape) if i in reduced)
        outer = tuple(n for i, n in enumerate(shape) if i not in reduced)
        fmt = memory.word
        if isinstance(fmt, FloatFormat) and self.float_mode.name.startswith("STOCH_"):
            raise self.error(node, "stochastic quantization requires random state")
        if isinstance(fmt, FixedFormat):
            fmt = FixedFormat(
                fmt.int_bits + (prod(inner) - 1).bit_length(), fmt.frac_bits
            )

        def item(pos):
            def add(index, acc):
                a, b = iter(pos), iter(index)
                coords = tuple(
                    next(b) if i in reduced else next(a) for i in range(len(shape))
                )
                return self.accumulate(
                    node, acc, self.load(node, memory, coords), self.float_mode
                )

            return self.array_loop(
                node, inner, add, self.constant(node, fmt.from_bits(0))
            )

        return self.array_map(node, outer, item)

    def accumulate(self, node, acc, term, mode):
        fmt = acc.format
        if isinstance(fmt, FloatFormat):
            return self.emit(
                node, "fadd", (acc, term), fmt.from_bits(0), quantization=mode
            )
        proto = fmt.from_bits(0) + term.format.from_bits(0)
        total = self.emit(node, "add", (acc, term), proto)
        return self.feedback_cast(node, self.ops, total, fmt)

    def reduction(self, node, left, right, length):
        """Resolve product and sum precision separately from ordinary scalar casts."""
        if (
            not is_array(left)
            or not is_array(right)
            or type(left.word) is not type(right.word)
        ):
            raise self.error(node, "expected two arrays of the same numeric family")
        floating = isinstance(left.word, FloatFormat)
        a, b = left.word.from_bits(0), right.word.from_bits(0)
        product_fmt = (
            FloatFormat.of(float_binary("mul", a, b, QuantizationMode.TIES_EVEN))
            if floating
            else FixedFormat.of(a * b)
        )
        context = self.accumulators.get(type(product_fmt))
        if context:
            fmt = context.format
            mode = context.quantization
        elif floating:
            fmt, mode = product_fmt, self.float_mode
        else:
            fmt = FixedFormat(
                product_fmt.int_bits + (length - 1).bit_length(), product_fmt.frac_bits
            )
            mode = QuantizationMode.TRN
        if mode.name.startswith("STOCH_"):
            raise self.error(node, "stochastic quantization requires random state")

        def operand(value):
            if not floating or product_fmt == fmt or value.format == fmt:
                return value
            if self.join_format(node, value.format, fmt) != fmt:
                raise self.error(
                    node,
                    "floating accumulator must exactly represent both input formats",
                )
            return self.float_cast(
                node, value, fmt.exp_bits, fmt.man_bits, fmt.bias, mode
            )

        def multiply_add(acc, x, y):
            a, b = operand(x), operand(y)
            if floating:
                term = self.emit(
                    node, "fmul", (a, b), fmt.from_bits(0), quantization=mode
                )
            else:
                term = self.emit(node, "mul", (a, b), product_fmt.from_bits(0))
                if context:
                    term = self.cast(
                        node, term, fmt.int_bits, fmt.frac_bits, mode, context.overflow
                    )
            return self.accumulate(node, acc, term, mode)

        return self.constant(node, fmt.from_bits(0)), multiply_add

    def matmul(self, node, left, right):
        if not is_array(left) or not is_array(right):
            raise self.error(node, "matrix multiplication requires two arrays")
        a, b = left.format.shape, right.format.shape
        if max(len(a), len(b)) > 2 or a[-1] != b[0]:
            raise self.error(node, "incompatible vector or matrix shapes for @")
        zero, multiply_add = self.reduction(node, left, right, a[-1])

        def item(pos):
            def pair(index, acc):
                i = index[0]
                return multiply_add(
                    acc,
                    self.load(node, left, (*pos[: len(a) - 1], i)),
                    self.load(node, right, (i, *pos[len(a) - 1 :])),
                )

            return self.array_loop(node, (a[-1],), pair, zero)

        return self.array_map(node, a[:-1] + b[1:], item)

    def convolve(self, node, left, other, mode="full"):
        if (
            not is_array(left)
            or not is_array(other)
            or len(left.format.shape) != 1
            or len(other.format.shape) != 1
        ):
            raise self.error(node, "convolution requires two vectors")
        if isinstance(mode, apytypes.ConvolutionMode):
            mode = mode.name.lower()
        if mode not in ("full", "same", "valid"):
            raise self.error(node, "expected full, same or valid convolution")
        n, m = left.format.shape[0], other.format.shape[0]
        if n < m:
            left, other, n, m = other, left, m, n
        start, size = {
            "full": (0, n + m - 1),
            "same": ((m - 1) // 2, n),
            "valid": (m - 1, n - m + 1),
        }[mode]
        zero, multiply_add = self.reduction(node, left, other, m)

        def item(pos):
            k = self.index_binary(node, "iadd", pos[0], start)

            def pair(index, acc):
                y = self.index_binary(node, "isub", m - 1, index[0])
                x = self.index_binary(node, "isub", k, y)

                def step():
                    # The guards below prove this tighter address interval.
                    bounded = self.fresh(IndexFormat(0, n - 1))
                    self.ops.append(
                        Operation("icast", (x,), bounded, self.location(node))
                    )
                    return multiply_add(
                        acc,
                        self.load(node, left, (bounded,)),
                        self.load(node, other, (y,)),
                    )

                # At the edges, skip nonoverlapping terms rather than
                # multiplying padded zeros by (possibly infinite) values.
                def guarded(symbol, limit, run):
                    test = self.compare(node, symbol, x, limit, node, node)
                    ops, _, value = self.capture(self.env, run)
                    return self.merge(node, test, ops, [], [(value, acc)])[0]

                if mode == "valid":
                    return step()
                return guarded(">=", 0, lambda: guarded("<", n, step))

            return self.array_loop(node, (m,), pair, zero)

        return self.array_map(node, (size,), item)
