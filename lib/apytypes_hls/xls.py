"""Lower signed fixed-point, integer and Boolean kernels to Google XLS IR."""

from dataclasses import dataclass

from ._complex import lower_complex
from ._fixed_common import check_saturation, division_shift, integer_rounding
from .ir import (
    BoolFormat,
    CheckBound,
    Comparison,
    CompileError,
    FloatingFormat,
    If,
    IndexFormat,
    Instruction,
    Kernel,
    Operation,
    Store,
    Value,
)

_RELATIONS = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}

# XLS IR keywords and Verilog keywords that cannot be used as port names.
_RESERVED = set(
    """
    bits block chan false file_number fn next package proc ret token top true
    always and assign automatic begin buf bufif0 bufif1 case casex casez cell
    cmos config deassign default defparam design disable edge else end endcase
    endconfig endfunction endgenerate endmodule endprimitive endspecify endtable
    endtask event for force forever fork function generate genvar highz0 highz1
    if ifnone incdir include initial inout input instance integer join large
    liblist library localparam macromodule medium module nand negedge nmos nor
    noshowcancelled not notif0 notif1 or output parameter pmos posedge primitive
    pull0 pull1 pulldown pullup pulsestyle_onevent pulsestyle_ondetect rcmos
    real realtime reg release repeat rnmos rpmos rtran rtranif0 rtranif1
    scalared showcancelled signed small specify specparam strong0 strong1
    supply0 supply1 table task time tran tranif0 tranif1 tri tri0 tri1 triand
    trior trireg unsigned use uwire vectored wait wand weak0 weak1 while wire
    wor xnor xor
    """.split()
)


def _identifier(name: str, taken: set[str]) -> str:
    if not name.isascii() or not name.isidentifier():
        raise CompileError(f"unsupported XLS identifier: {name}")
    if name in _RESERVED or name in taken:
        name += "_"
        while name in taken:
            name += "_"
    return name


@dataclass(frozen=True)
class _Bits:
    name: str
    width: int

    def __str__(self) -> str:
        return self.name


class _Emitter:
    def __init__(self, kernel: Kernel):
        self.values: dict[Value, _Bits] = {}
        self.written = kernel.written_memories
        taken = {"out"}  # codegen_main's return port
        for v in kernel.inputs:
            name = _identifier(v.name, taken)
            self.values[v] = _Bits(name, v.format.bits)
            taken.add(name)
        self.lines: list[str] = []
        self.prefix = "v"
        while any(v.name.startswith(self.prefix) for v in kernel.inputs):
            self.prefix += "v"

    def node(self, width: int, expr: str) -> _Bits:
        result = _Bits(f"{self.prefix}{len(self.lines)}", width)
        self.lines.append(f"  {result}: bits[{width}] = {expr}")
        return result

    def literal(self, width: int, raw: int) -> _Bits:
        return self.node(width, f"literal(value=0x{raw:x})")

    def slice(self, x: _Bits, start: int, width: int) -> _Bits:
        if width == x.width:
            return x
        return self.node(width, f"bit_slice({x}, start={start}, width={width})")

    def resize(self, x: _Bits, width: int) -> _Bits:
        if width > x.width:
            return self.node(width, f"sign_ext({x}, new_bit_count={width})")
        return self.slice(x, 0, width)

    def pad(self, x: _Bits, count: int) -> _Bits:
        if not count:
            return x
        return self.node(x.width + count, f"concat({x}, {self.literal(count, 0)})")

    def align(self, value: Value, frac: int, width: int) -> _Bits:
        x = self.pad(self.values[value], frac - value.format.frac_bits)
        return self.resize(x, width)

    def select(self, test: _Bits, yes: _Bits, no: _Bits) -> _Bits:
        return self.node(yes.width, f"sel({test}, cases=[{no}, {yes}])")

    def compare(self, condition: Comparison) -> _Bits:
        a, b = condition.left, condition.right
        relation = _RELATIONS[condition.symbol]
        boolean = isinstance(a.format, BoolFormat)
        if boolean:
            x, y = self.values[a], self.values[b]
        elif isinstance(a.format, IndexFormat):
            width = max(a.format.bits, b.format.bits)
            x, y = (
                self.resize(self.values[a], width),
                self.resize(self.values[b], width),
            )
        else:
            frac = max(a.format.frac_bits, b.format.frac_bits)
            width = max(a.format.int_bits, b.format.int_bits) + frac
            x, y = self.align(a, frac, width), self.align(b, frac, width)
        if relation not in ("eq", "ne"):
            relation = ("u" if boolean else "s") + relation
        return self.node(1, f"{relation}({x}, {y})")

    def rounded(self, x: _Bits, drop: int, mode: str) -> _Bits:
        """Arithmetic shift gives floor. Add one for the selected remainders."""
        if drop > x.width and mode.startswith("TIES_"):
            return self.literal(x.width, 0)
        distance = self.literal(drop.bit_length(), drop)
        base = self.node(x.width, f"shra({x}, {distance})")
        if mode == "TO_NEG":
            return base
        rem = self.slice(x, 0, min(drop, x.width))
        if mode.startswith("TO_"):
            inc = self.node(1, f"or_reduce({rem})")
            if mode != "TO_POS":
                sign = self.slice(x, x.width - 1, 1)
                if mode == "TO_AWAY":
                    sign = self.node(1, f"not({sign})")
                inc = self.node(1, f"and({inc}, {sign})")
        else:
            half = self.literal(drop, 1 << (drop - 1))
            if mode in ("TIES_POS", "TIES_NEG"):
                relation = "uge" if mode == "TIES_POS" else "ugt"
                inc = self.node(1, f"{relation}({rem}, {half})")
            else:
                if mode in ("TIES_EVEN", "TIES_ODD"):
                    tie = self.slice(base, 0, 1)
                else:
                    tie = self.slice(x, x.width - 1, 1)
                if mode in ("TIES_ODD", "TIES_AWAY"):
                    tie = self.node(1, f"not({tie})")
                above = self.node(1, f"ugt({rem}, {half})")
                equal = self.node(1, f"eq({rem}, {half})")
                inc = self.select(equal, tie, above)
        if x.width > 1:
            inc = self.node(x.width, f"zero_ext({inc}, new_bit_count={x.width})")
        return self.node(x.width, f"add({base}, {inc})")

    def cast(self, op: Operation, x: _Bits) -> _Bits:
        mode = integer_rounding(op, "XLS")
        check_saturation(op)
        dst = op.result.format
        shift = dst.frac_bits - op.operands[0].format.frac_bits
        if shift < 0:
            x = self.rounded(x, -shift, mode)
        elif shift >= dst.bits and op.overflow.name == "WRAP":
            return self.literal(dst.bits, 0)
        else:
            x = self.pad(x, shift)
        result = self.resize(x, dst.bits)
        if op.overflow.name == "WRAP" or dst.bits >= x.width:
            return result
        # A signed narrowing fits iff sign-extending it restores the original.
        fits = self.node(1, f"eq({x}, {self.resize(result, x.width)})")
        negative = self.slice(x, x.width - 1, 1)
        limit = 1 << (dst.bits - 1)
        minimum = self.literal(dst.bits, limit)
        maximum = self.literal(dst.bits, limit - 1)
        return self.select(fits, result, self.select(negative, minimum, maximum))

    def index(self, op: Operation) -> _Bits:
        width = op.result.format.bits
        code = op.opcode
        if code == "iconst":
            return self.literal(width, op.immediate % (1 << width))
        if code == "icast":
            return self.resize(self.values[op.operands[0]], width)
        if code not in ("ifloordiv", "imod"):
            # Low bits suffice even when interval inference narrows the result.
            a, b = (self.resize(self.values[v], width) for v in op.operands)
            name = "smul" if code == "imul" else code[1:]
            return self.node(width, f"{name}({a}, {b})")

        # Keep the full operands and leave room for signed min / -1.
        n = max(v.format.bits for v in op.operands) + 1
        a, b = (self.resize(self.values[v], n) for v in op.operands)
        rem = self.node(n, f"smod({a}, {b})")
        different = self.node(
            1, f"xor({self.slice(a, n - 1, 1)}, {self.slice(b, n - 1, 1)})"
        )
        nonzero = self.node(1, f"or_reduce({rem})")
        adjust = self.node(1, f"and({different}, {nonzero})")
        if code == "imod":
            result = self.select(adjust, self.node(n, f"add({rem}, {b})"), rem)
        else:
            quotient = self.node(n, f"sdiv({a}, {b})")
            correction = self.node(n, f"zero_ext({adjust}, new_bit_count={n})")
            result = self.node(n, f"sub({quotient}, {correction})")
        return self.resize(result, width)

    def offset(self, memory, indices):
        # Row-major packing, element zero at the least significant end.
        width = memory.format.bits.bit_length()
        offset = self.resize(self.values[indices[0]], width)
        for n, i in zip(memory.format.shape[1:], indices[1:]):
            row = self.node(width, f"umul({offset}, {self.literal(width, n)})")
            offset = self.node(
                width, f"add({row}, {self.resize(self.values[i], width)})"
            )
        stride = self.literal(width, memory.word.bits)
        return self.node(width, f"umul({offset}, {stride})")

    def scalar(self, op: Operation) -> _Bits:
        fmt = op.result.format
        if isinstance(fmt, IndexFormat):
            return self.index(op)
        if isinstance(op.result.word, FloatingFormat):
            raise CompileError("XLS does not support floating point", op.location)
        code = op.opcode
        if code in ("zeros", "alloc"):
            return self.literal(fmt.bits, 0)
        if code in ("array", "rom"):
            items = [self.values[x] for x in reversed(op.operands)]
            if len(items) == 1:
                return items[0]
            return self.node(fmt.bits, f"concat({', '.join(map(str, items))})")
        if code == "load":
            memory, *indices = op.operands
            start = self.offset(memory, indices)
            return self.node(
                fmt.bits,
                f"dynamic_bit_slice({self.values[memory]}, {start}, width={fmt.bits})",
            )
        if code == "const":
            return self.literal(fmt.bits, op.immediate)
        x = self.values[op.operands[0]]
        if code in ("real", "imag"):
            return self.slice(x, fmt.bits if code == "imag" else 0, fmt.bits)
        if code == "complex":
            return self.node(fmt.bits, f"concat({self.values[op.operands[1]]}, {x})")
        if code in ("pos", "shl", "shr", "from_index"):
            # Shifts and exact index conversions only change the binary point.
            return x
        if code == "cast":
            return self.cast(op, x)
        if code == "not":
            return self.node(1, f"not({x})")
        if code in _RELATIONS:
            return self.compare(Comparison(op.operands[0], code, op.operands[1]))
        if code in ("neg", "abs"):
            wide = self.resize(x, fmt.bits)
            neg = self.node(fmt.bits, f"neg({wide})")
            if code == "abs":
                return self.select(self.slice(x, x.width - 1, 1), neg, wide)
            return neg
        if code == "mul":
            return self.node(fmt.bits, f"smul({x}, {self.values[op.operands[1]]})")
        if code == "div":
            y = self.values[op.operands[1]]
            num = self.resize(self.pad(x, division_shift(op)), fmt.bits)
            den = self.resize(y, fmt.bits)
            quotient = self.node(fmt.bits, f"sdiv({num}, {den})")
            nonzero = self.node(1, f"or_reduce({y})")
            return self.select(nonzero, quotient, self.literal(fmt.bits, 0))
        if code in ("add", "sub"):
            a, b = (self.align(v, fmt.frac_bits, fmt.bits) for v in op.operands)
            return self.node(fmt.bits, f"{code}({a}, {b})")
        raise CompileError(f"unsupported XLS operation: {code}", op.location)

    def block(self, operations: tuple[Instruction, ...]) -> None:
        for op in operations:
            if isinstance(op, CheckBound):
                continue  # Replay-only assertion, not a hardware operation.
            if isinstance(op, Store):
                memory = self.values[op.memory]
                start = self.offset(op.memory, op.indices)
                self.values[op.memory] = self.node(
                    memory.width,
                    f"bit_slice_update({memory}, {start}, {self.values[op.value]})",
                )
            elif isinstance(op, Operation):
                self.values[op.result] = self.scalar(op)
            elif isinstance(op, If):
                c = op.condition
                test = self.values[c] if isinstance(c, Value) else self.compare(c)
                before = {v: self.values[v] for v in self.written if v in self.values}
                self.block(op.then_body.operations)
                then = {v: self.values[v] for v in before}
                self.values.update(before)
                self.block(op.else_body.operations)
                for v in before:
                    if then[v] != self.values[v]:
                        self.values[v] = self.select(test, then[v], self.values[v])
                for result, a, b in zip(
                    op.results, op.then_body.outputs, op.else_body.outputs
                ):
                    self.values[result] = self.select(
                        test, self.values[a], self.values[b]
                    )
            else:
                # Snapshot all yields before rebinding arguments, including swaps.
                outputs = [self.values[v] for v in op.initial]
                stopped = None
                for iteration in range(op.trip_count):
                    if op.induction is not None:
                        width = op.induction.format.bits
                        index = op.start + iteration * op.step
                        self.values[op.induction] = self.literal(
                            width, index % (1 << width)
                        )
                    self.values.update(zip(op.arguments, outputs))
                    before = (
                        {v: self.values[v] for v in self.written if v in self.values}
                        if stopped is not None
                        else {}
                    )
                    self.block(op.body.operations)
                    current = [self.values[v] for v in op.body.outputs]
                    # The exiting iteration commits its updates. Freeze all
                    # yields, including the exit index and result, thereafter.
                    if stopped is not None:
                        for v, old in before.items():
                            if self.values[v] != old:
                                self.values[v] = self.select(
                                    stopped, old, self.values[v]
                                )
                        current = [
                            self.select(stopped, old, new)
                            for old, new in zip(outputs, current)
                        ]
                    outputs = current
                    if op.stop is not None:
                        stop = self.values[op.stop]
                        stopped = (
                            stop
                            if stopped is None
                            else self.node(1, f"or({stopped}, {stop})")
                        )
                self.values.update(zip(op.results, outputs))


def emit_ir(kernel: Kernel) -> str:
    """Emit one combinational XLS function with raw, exact-width ports."""
    kernel = lower_complex(kernel, split=False)
    name = _identifier(kernel.name, set())
    if kernel.memory_directives:
        raise CompileError("explicit memory directives require Vitis")
    if any(isinstance(v.word, FloatingFormat) for v in kernel.inputs):
        raise CompileError("XLS does not support floating-point ports")
    emitter = _Emitter(kernel)
    params = ", ".join(
        f"{emitter.values[v]}: bits[{v.format.bits}]" for v in kernel.inputs
    )
    emitter.block(kernel.operations)
    outputs = [emitter.values[v] for v in kernel.outputs]
    # Pure XLS functions have no in-place ports. Expose final memory state.
    outputs.extend(
        emitter.values[v]
        for v in kernel.inputs
        if v in emitter.written and v not in kernel.outputs
    )
    result = outputs[0]
    if len(outputs) > 1:
        result = emitter.node(
            sum(v.width for v in outputs), f"concat({', '.join(map(str, outputs))})"
        )
    # Even returning a parameter directly needs a return node in XLS IR.
    return "\n".join(
        [
            f"package {name}",
            "",
            f"top fn {name}({params}) -> bits[{result.width}] {{",
            *emitter.lines,
            f"  ret {emitter.prefix}out: bits[{result.width}] = identity({result})",
            "}",
            "",
        ]
    )
