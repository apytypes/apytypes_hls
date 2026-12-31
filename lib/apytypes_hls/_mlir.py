"""Translate a structured kernel to one verified xDSL/MLIR function."""

from io import StringIO

from xdsl.dialects import arith, func, scf
from xdsl.dialects.builtin import (
    ArrayAttr,
    DictionaryAttr,
    FileLineColLoc,
    IndexType,
    IntAttr,
    IntegerAttr,
    ModuleOp,
    StringAttr,
    i1,
)
from xdsl.ir import Block, SSAValue
from xdsl.printer import Printer

from .ir import (
    COMPARISONS,
    ArrayFormat,
    BoolFormat,
    CheckBound,
    Comparison,
    CompileError,
    ComplexFixedFormat,
    ComplexFloatFormat,
    FixedFormat,
    FloatFormat,
    For,
    If,
    IndexFormat,
    Operation,
    Store,
    Value,
)
from .mlir import (
    OPERATIONS,
    ArrayType,
    BoundedIndexType,
    ComplexFixedType,
    ComplexFloatType,
    FixedType,
    FloatType,
)


def _type(fmt):
    if isinstance(fmt, BoolFormat):
        return i1
    return {
        FixedFormat: FixedType,
        ComplexFixedFormat: ComplexFixedType,
        ComplexFloatFormat: ComplexFloatType,
        FloatFormat: FloatType,
        IndexFormat: BoundedIndexType,
        ArrayFormat: ArrayType,
    }[type(fmt)](fmt)


def _types(values):
    return [_type(v.format) for v in values]


def _integer(n):
    return IntegerAttr(n, max(64, 1 + max(n, ~n).bit_length()))


def _port_attrs(kernel, port):
    attrs = {}
    partitions = []
    for d in kernel.memory_directives:
        if d.port != port.name:
            continue
        fields = {"kind": StringAttr(d.kind)}
        if d.dim is None:
            if d.storage_type:
                fields["storage_type"] = StringAttr(d.storage_type)
            attrs["apy.interface"] = DictionaryAttr(fields)
        else:
            fields["dim"] = _integer(d.dim)
            if d.factor is not None:
                fields["factor"] = _integer(d.factor)
            partitions.append(DictionaryAttr(fields))
    if partitions:
        attrs["apy.partition"] = ArrayAttr(partitions)
    return DictionaryAttr(attrs)


def _append(block, operation, loc):
    operation.location = FileLineColLoc(
        StringAttr(loc.filename), IntAttr(loc.line), IntAttr(loc.column)
    )
    block.add_op(operation)
    return operation.results


def _apy(block, code, operands, fmt, attrs, loc):
    if code not in OPERATIONS:
        raise CompileError(f"unsupported MLIR operation: {code}", loc)
    op = OPERATIONS[code].create(
        operands=operands,
        result_types=[] if fmt is None else [_type(fmt)],
        attributes=attrs,
    )
    _append(block, op, loc)
    return op.results[0] if fmt is not None else None


def _constant(block, fmt, value, loc):
    code = "iconst" if isinstance(fmt, IndexFormat) else "const"
    return _apy(block, code, [], fmt, {"value": IntegerAttr(value, fmt.bits)}, loc)


class _Lowering:
    def __init__(self):
        self.values: dict[Value, SSAValue] = {}

    def lookup(self, values):
        return [self.values[v] for v in values]

    def operation(self, block, op):
        code, attrs = op.opcode, {}
        if code in COMPARISONS:
            attrs["predicate"] = StringAttr(code)
            code = "cmp"
        if code in ("const", "iconst"):
            return _constant(block, op.result.format, op.immediate, op.location)
        if op.immediate is not None:
            attrs["amount"] = _integer(op.immediate)
        if op.quantization is not None:
            attrs["quantization"] = StringAttr(op.quantization.name)
        if op.overflow is not None:
            attrs["overflow"] = StringAttr(op.overflow.name)
        return _apy(
            block, code, self.lookup(op.operands), op.result.format, attrs, op.location
        )

    def branch(self, block, op):
        cond = op.condition
        if isinstance(cond, Comparison):
            pred = _apy(
                block,
                "cmp",
                self.lookup((cond.left, cond.right)),
                BoolFormat(),
                {"predicate": StringAttr(cond.symbol)},
                op.location,
            )
        else:
            pred = self.values[cond]
        regions = []
        for body in (op.then_body, op.else_body):
            arm = Block()
            self.lower_block(arm, body.operations)
            arm.add_op(scf.YieldOp(*self.lookup(body.outputs)))
            regions.append([arm])
        branch = scf.IfOp(pred, _types(op.results), *regions)
        self.values.update(
            zip(op.results, _append(block, branch, op.location), strict=True)
        )

    def loop(self, block, op):
        if not 0 < op.trip_count < 1 << 63:
            raise CompileError(
                "MLIR loop trip count must fit a positive i64", op.location
            )
        # SCF requires a seed for every result. Additional locals are written
        # on the first (guaranteed) iteration before they can be used.
        initial = self.lookup(op.initial)
        for result in op.results[len(initial) :]:
            fmt = result.format
            seed = fmt.lower if isinstance(fmt, IndexFormat) else 0
            initial.append(_constant(block, fmt, seed, op.location))
        if op.stop is not None:
            initial.append(_constant(block, BoolFormat(), 0, op.location))

        bounds = [
            arith.ConstantOp.from_int_and_width(n, IndexType())
            for n in (0, op.trip_count, 1)
        ]
        block.add_ops(bounds)
        body = Block(arg_types=[IndexType(), *(v.type for v in initial)])
        iv, *carried = body.args
        self.values.update(zip(op.arguments, carried))
        active = body if op.stop is None else Block()
        if op.induction is not None:
            self.values[op.induction] = _apy(
                active,
                "induction",
                [iv],
                op.induction.format,
                {"start": _integer(op.start), "step": _integer(op.step)},
                op.location,
            )
        self.lower_block(active, op.body.operations)
        outputs = self.lookup(op.body.outputs)
        if op.stop is not None:
            # Freeze every carried value after the first exit. In particular,
            # do not execute later stores or speculative divisions.
            active.add_op(scf.YieldOp(*outputs, self.values[op.stop]))
            frozen = Block([scf.YieldOp(*carried)])
            guard = scf.IfOp(carried[-1], [v.type for v in carried], [frozen], [active])
            outputs = _append(body, guard, op.location)
        body.add_op(scf.YieldOp(*outputs))
        loop = scf.ForOp(*bounds, initial, body)
        self.values.update(zip(op.results, _append(block, loop, op.location)))

    def lower_block(self, block, operations):
        for op in operations:
            if isinstance(op, Operation):
                self.values[op.result] = self.operation(block, op)
            elif isinstance(op, Store):
                args = self.lookup((op.memory, *op.indices, op.value))
                _apy(block, "store", args, None, {}, op.location)
            elif isinstance(op, If):
                self.branch(block, op)
            elif isinstance(op, For):
                self.loop(block, op)
            elif not isinstance(op, CheckBound):  # replay-only assertion
                raise CompileError(f"unsupported MLIR instruction: {op}")

    def build(self, kernel):
        attrs = None
        if kernel.memory_directives:
            attrs = ArrayAttr(_port_attrs(kernel, v) for v in kernel.inputs)
        function = func.FuncOp(
            kernel.name,
            (_types(kernel.inputs), _types(kernel.outputs)),
            arg_attrs=attrs,
        )
        block = function.body.block
        for v, arg in zip(kernel.inputs, block.args, strict=True):
            if v.name.isascii() and v.name.isidentifier():
                arg.name_hint = v.name
            self.values[v] = arg
        self.lower_block(block, kernel.operations)
        block.add_op(func.ReturnOp(*self.lookup(kernel.outputs)))
        module = ModuleOp([function])
        module.verify()
        return module


def build_module(kernel) -> ModuleOp:
    return _Lowering().build(kernel)


def emit_mlir(kernel, *, debug=False):
    stream = StringIO()
    Printer(stream=stream, print_debuginfo=debug).print_op(kernel.to_mlir())
    return stream.getvalue() + "\n"
