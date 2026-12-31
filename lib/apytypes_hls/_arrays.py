"""Lower statically shaped APyTypes arrays to ordered memory operations and loops."""

import ast
from dataclasses import dataclass
from itertools import product, zip_longest
from math import prod

import apytypes
from apytypes import (
    APyCFixedArray,
    APyCFloatArray,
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
    ComplexFixedFormat,
    ComplexFloatFormat,
    FixedFormat,
    FloatFormat,
    FloatingFormat,
    For,
    IndexFormat,
    Operation,
    Region,
    Store,
    Value,
    _leaves,
    float_binary,
    raw_bits,
    scalar_format,
)

ARRAY_TYPES = (APyFixedArray, APyCFixedArray, APyFloatArray, APyCFloatArray)
FROM_ARRAY_CONSTRUCTORS = tuple(cls.from_array for cls in ARRAY_TYPES)
ARRAY_CONSTRUCTORS = (
    apytypes.zeros,
    apytypes.ones,
    apytypes.zeros_like,
    apytypes.ones_like,
    *ARRAY_TYPES,
    *FROM_ARRAY_CONSTRUCTORS,
    APyCFloatArray.from_float,
    APyCFloatArray.from_complex,
    APyCFloatArray.zeros,
    APyCFloatArray.ones,
    APyCFixedArray.from_float,
    APyCFixedArray.from_complex,
    APyCFixedArray.zeros,
    APyCFixedArray.ones,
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


def _broadcast_shape(a, b):
    """Align trailing axes, treating absent dimensions as singleton axes."""
    shape = []
    for x, y in zip_longest(reversed(a), reversed(b), fillvalue=1):
        if x != y and x != 1 and y != 1:
            raise ValueError(f"cannot broadcast shapes {a} and {b}")
        shape.append(max(x, y))
    return tuple(reversed(shape))


@dataclass(frozen=True)
class _Span:
    start: int | Value
    step: int
    count: int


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
            APyCFloatArray.zeros,
            APyCFloatArray.ones,
            APyCFixedArray.zeros,
            APyCFixedArray.ones,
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
        if raw_bits(prototype[0]) == 0:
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

    def slice_span(self, node, key, size):
        """Normalize a static slice or prove a bounded window has fixed length."""
        start, stop, step = key.start, key.stop, key.step
        if step is None:
            step = 1
        if type(step) is not int or step == 0:
            raise self.error(node, "slice step must be a nonzero static integer")
        if all(v is None or type(v) is int for v in (start, stop)):
            indices = range(size)[key]
            return _Span(indices.start, indices.step, len(indices))

        # For i+a:i+b the endpoints must move together and never be clipped.
        # Compare actual SSA operands, not source text or coincident bounds.
        def offset(value):
            shift = 0
            for op in reversed(self.ops):
                if isinstance(op, Operation) and op.result == value:
                    if op.opcode in ("iadd", "isub"):
                        base, delta = op.operands
                        if delta.format.lower == delta.format.upper:
                            shift += (
                                delta.format.lower
                                if op.opcode == "iadd"
                                else -delta.format.lower
                            )
                            value = base
                            continue
                    break
            return value, shift

        limit = size if step > 0 else size - 1
        if all(
            isinstance(v, Value)
            and isinstance(v.format, IndexFormat)
            and 0 <= v.format.lower <= v.format.upper <= limit
            for v in (start, stop)
        ):
            base, a = offset(start)
            other, b = offset(stop)
            if base == other:
                return _Span(start, step, len(range(a, b, step)))
        raise self.error(node, "slice must have a provably static length")

    def selection(self, node, memory, key):
        """Return the selected shape and a map from result to memory indices."""
        shape = memory.format.shape
        if len(key) > len(shape):
            raise self.error(node, f"too many array indices for shape {shape}")
        missing = (slice(None),) * (len(shape) - len(key))
        if Ellipsis in key:
            if key.count(Ellipsis) != 1:
                raise self.error(node, "only one ellipsis is allowed")
            i = key.index(Ellipsis)
            key = key[:i] + missing + (slice(None),) + key[i + 1 :]
        else:
            key += missing
        axes = tuple(
            self.slice_span(node, k, n) if isinstance(k, slice) else k
            for k, n in zip(key, shape)
        )
        extents = tuple(k.count for k in axes if isinstance(k, _Span))
        if 0 in extents:
            raise self.error(node, "empty slices cannot be represented as HLS memories")

        def address(pos):
            indices = iter(pos)
            result = []
            for axis in axes:
                if not isinstance(axis, _Span):
                    result.append(axis)
                    continue
                index = next(indices)
                if axis.count == 1:
                    index = axis.start
                else:
                    if axis.step != 1:
                        index = self.index_binary(node, "imul", index, axis.step)
                    if axis.start != 0:
                        index = self.index_binary(node, "iadd", axis.start, index)
                result.append(index)
            return tuple(result)

        return extents, address

    def array_read(self, node, memory, key):
        # Partial indexing and slices are copies, not views.
        shape, address = self.selection(node, memory, key)
        return self.array_map(
            node, shape, lambda p: self.load(node, memory, address(p))
        )

    def broadcast_item(self, node, value, pos):
        if not is_array(value):
            return value
        shape = value.format.shape
        coords = tuple(0 if n == 1 else i for n, i in zip(shape, pos[-len(shape) :]))
        return self.load(node, value, coords)

    def check_broadcast(self, node, value, shape):
        source = value.format.shape
        if _broadcast_shape(source, shape) != shape:
            raise self.error(node, f"cannot broadcast shape {source} to {shape}")

    def broadcast_to(self, node, memory, shape):
        shape = ArrayFormat(memory.word, shape).shape
        self.check_broadcast(node, memory, shape)
        return self.array_map(
            node, shape, lambda p: self.broadcast_item(node, memory, p)
        )

    def complex_transpose(self, node, memory, conjugate):
        def item(pos):
            value = self.load(node, memory, pos[::-1])
            return self.complex_part(node, value, "conj") if conjugate else value

        return self.array_map(node, memory.format.shape[::-1], item)

    def reshape(self, node, memory, new_shape):
        source = memory.format.shape
        if type(new_shape) is int:
            new_shape = (new_shape,)
        if not isinstance(new_shape, tuple) or any(
            type(n) is not int for n in new_shape
        ):
            raise self.error(node, "reshape requires static dimensions")
        if new_shape.count(-1) == 1 and prod(new_shape) < 0:
            inferred = prod(source) // -prod(new_shape)
            new_shape = tuple(inferred if n == -1 else n for n in new_shape)
        shape = ArrayFormat(memory.word, new_shape).shape
        if prod(shape) != prod(source):
            raise self.error(node, "reshape must preserve the number of elements")

        def item(pos):
            # Adding singleton axes for broadcasting needs no address arithmetic.
            if tuple(n for n in shape if n != 1) == tuple(n for n in source if n != 1):
                active = iter(i for i, n in zip(pos, shape) if n != 1)
                coords = tuple(0 if n == 1 else next(active) for n in source)
                return self.load(node, memory, coords)
            flat = pos[0]
            for n, index in zip(shape[1:], pos[1:]):
                flat = self.index_binary(node, "imul", flat, n)
                flat = self.index_binary(node, "iadd", flat, index)
            tail = []
            for n in reversed(source[1:]):
                tail.append(self.index_binary(node, "imod", flat, n))
                flat = self.index_binary(node, "ifloordiv", flat, n)
            return self.load(node, memory, (flat, *reversed(tail)))

        return self.array_map(node, shape, item)

    def array_write(self, node, memory, key, value):
        if not is_array(memory):
            raise self.error(node, "expected an APyTypes array assignment target")
        shape, address = self.selection(node, memory, key)
        if not shape:
            if is_array(value):
                self.check_broadcast(node, value, (1,))
                value = self.load(node, value, (0,))
            return self.store(node, memory, address(()), value)
        if is_array(value):
            self.check_broadcast(node, value, shape)
            if value == memory:
                # The RHS may be another name for the destination (x[::-1] = x).
                value = self.array_read(node, memory, ())

        def write(pos, _):
            item = self.broadcast_item(node, value, pos)
            self.store(node, memory, address(pos), item)

        self.array_loop(node, shape, write)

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
        shape = _broadcast_shape(
            left.format.shape if is_array(left) else (),
            right.format.shape if is_array(right) else (),
        )

        def item(pos):
            a, b = (self.broadcast_item(node, v, pos) for v in (left, right))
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
        if isinstance(fmt, FloatingFormat) and self.float_mode.name.startswith(
            "STOCH_"
        ):
            raise self.error(node, "stochastic quantization requires random state")
        if isinstance(fmt, (FixedFormat, ComplexFixedFormat)):
            fmt = type(fmt)(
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
        if isinstance(fmt, FloatingFormat):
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
        floating = isinstance(left.word, FloatingFormat)
        a, b = left.word.from_bits(0), right.word.from_bits(0)
        product_fmt = (
            scalar_format(float_binary("mul", a, b, QuantizationMode.TIES_EVEN))
            if floating
            else scalar_format(a * b)
        )
        context = self.accumulators.get(FloatFormat if floating else FixedFormat)
        if context:
            fmt = context.format
            if isinstance(product_fmt, ComplexFixedFormat):
                fmt = ComplexFixedFormat(fmt.int_bits, fmt.frac_bits)
            elif isinstance(product_fmt, ComplexFloatFormat):
                fmt = ComplexFloatFormat(fmt.exp_bits, fmt.man_bits, fmt.bias)
            mode = context.quantization
        elif floating:
            fmt, mode = product_fmt, self.float_mode
        else:
            fmt = type(product_fmt)(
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
