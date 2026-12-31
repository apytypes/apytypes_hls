"""Registered xDSL types, operations and reference execution for the APy dialect."""

from dataclasses import astuple
from itertools import product
from math import prod

from apytypes import (
    APyCFixed,
    APyCFixedArray,
    APyCFloat,
    APyCFloatArray,
    APyFixed,
    APyFixedArray,
    APyFloat,
    APyFloatArray,
    OverflowMode,
    QuantizationMode,
)
from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, scf
from xdsl.interpreter import Interpreter, InterpreterFunctions, impl, register_impls
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.func import FuncFunctions
from xdsl.interpreters.scf import ScfFunctions
from xdsl.ir import Data, Dialect, TypeAttribute
from xdsl.irdl import (
    IRDLOperation,
    attr_def,
    irdl_attr_definition,
    irdl_op_definition,
    operand_def,
    opt_attr_def,
    result_def,
    var_operand_def,
)
from xdsl.parser import Parser
from xdsl.utils.exceptions import VerifyException

from .ir import (
    ARITHMETIC,
    COMPARISONS,
    COMPLEX_OPS,
    INDEX_ARITHMETIC,
    ArrayFormat,
    ComplexFixedFormat,
    ComplexFloatFormat,
    FixedFormat,
    FloatFormat,
    IndexFormat,
    float_binary,
    scalar_format,
)

SCALAR_OPS = (
    *ARITHMETIC,
    *COMPLEX_OPS,
    *("f" + op for op in ("add", "sub", "mul", "div", "neg", "pos", "abs")),
    *INDEX_ARITHMETIC,
    "const",
    "iconst",
    "cast",
    "fcast",
    "icast",
    "from_index",
    "not",
    "cmp",
    "induction",
)
MEMORY_OPS = ("load", "store", "alloc", "zeros", "array", "rom")


class _FormatType(TypeAttribute):
    """Reuse the frontend's format validation and canonical assembly spelling."""

    @classmethod
    def parse_parameter(cls, parser):
        fields = parser.parse_comma_separated_list(
            parser.Delimiter.ANGLE, lambda: parser.parse_integer(allow_boolean=False)
        )
        try:
            return cls.format_class(*fields)
        except (TypeError, ValueError) as exc:
            parser.raise_error(str(exc))

    def print_parameter(self, printer):
        with printer.in_angle_brackets():
            printer.print_list(astuple(self.data), printer.print_int)


@irdl_attr_definition
class FixedType(_FormatType, Data[FixedFormat]):
    """Signed :class:`~apytypes.APyFixed` word with a :class:`~apytypes_hls.FixedFormat` layout."""

    name = "apy.fixed"
    format_class = FixedFormat


@irdl_attr_definition
class ComplexFixedType(_FormatType, Data[ComplexFixedFormat]):
    """Signed complex word with a shared component format."""

    name = "apy.cfixed"
    format_class = ComplexFixedFormat


@irdl_attr_definition
class FloatType(_FormatType, Data[FloatFormat]):
    """An :class:`~apytypes.APyFloat` word with a :class:`~apytypes_hls.FloatFormat` layout."""

    name = "apy.float"
    format_class = FloatFormat


@irdl_attr_definition
class ComplexFloatType(_FormatType, Data[ComplexFloatFormat]):
    """Complex floating-point word with identical component layouts."""

    name = "apy.cfloat"
    format_class = ComplexFloatFormat


@irdl_attr_definition
class BoundedIndexType(_FormatType, Data[IndexFormat]):
    """Signed Python integer with the inclusive bounds of :class:`~apytypes_hls.IndexFormat`."""

    name = "apy.index"
    format_class = IndexFormat


@irdl_attr_definition
class ArrayType(_FormatType, Data[ArrayFormat]):
    """A memory reference with a static :class:`~apytypes_hls.ArrayFormat` layout."""

    name = "apy.array"
    format_class = ArrayFormat

    def print_parameter(self, printer):
        with printer.in_angle_brackets():
            for n in self.data.shape:
                printer.print_string(f"{n}, ")
            word = self.data.element
            printer.print_attribute(
                {
                    FixedFormat: FixedType,
                    ComplexFixedFormat: ComplexFixedType,
                    ComplexFloatFormat: ComplexFloatType,
                    FloatFormat: FloatType,
                }[type(word)](word)
            )

    @classmethod
    def parse_parameter(cls, parser):
        shape = []
        with parser.in_angle_brackets():
            while (n := parser.parse_optional_integer(allow_boolean=False)) is not None:
                shape.append(n)
                parser.parse_punctuation(",")
            word = parser.parse_type()
            if not isinstance(
                word, (FixedType, ComplexFixedType, FloatType, ComplexFloatType)
            ):
                parser.raise_error("expected a fixed or floating-point memory word")
        try:
            return ArrayFormat(word.data, tuple(shape))
        except ValueError as exc:
            parser.raise_error(str(exc))


def _verify_scalar(op):
    code = op.name.removeprefix("apy.")
    fmt = op.results[0].type
    attrs = op.attributes
    for ty in (*op.operand_types, fmt):
        if isinstance(ty, builtin.IntegerType) and ty != builtin.i1:
            raise VerifyException("only i1 is a logical APy value")
    if code == "induction" and not attrs["step"].value.data:
        raise VerifyException("induction step must not be zero")
    if "quantization" in attrs:
        mode = attrs["quantization"].data
        if mode not in QuantizationMode.__members__ or mode.startswith("STOCH_"):
            raise VerifyException("invalid deterministic quantization mode")
    if "overflow" in attrs and attrs["overflow"].data not in OverflowMode.__members__:
        raise VerifyException("invalid overflow mode")
    if code == "cmp":
        if attrs["predicate"].data not in COMPARISONS:
            raise VerifyException("invalid comparison predicate")
        lhs, rhs = op.operand_types
        if type(lhs) is not type(rhs):
            raise VerifyException(
                "comparison operands must have the same numeric family"
            )
    if code in ("fadd", "fsub", "fmul", "fdiv", "fcast") and any(
        type(ty) is not type(fmt) for ty in op.operand_types
    ):
        raise VerifyException(
            "floating-point operands and result must have the same numeric family"
        )
    if code in ("const", "iconst"):
        value = attrs["value"]
        bits = 1 if fmt == builtin.i1 else fmt.data.bits
        if value.type != builtin.IntegerType(bits):
            raise VerifyException("constant width does not match result")
        if (
            code == "iconst"
            and not fmt.data.lower <= value.value.data <= fmt.data.upper
        ):
            raise VerifyException("index constant outside its bounds")
    if code in COMPLEX_OPS:
        operands = [v.type.data.from_bits(0) for v in op.operands]
        if code == "complex" and op.operands[0].type != op.operands[1].type:
            raise VerifyException("complex components must have identical formats")
        if scalar_format(COMPLEX_OPS[code](*operands)) != fmt.data:
            raise VerifyException("incorrect complex result format")
    if code in ARITHMETIC or code == "cast":
        if any(type(ty) is not type(fmt) for ty in op.operand_types):
            raise VerifyException(
                "fixed-point operands and result must have the same numeric family"
            )
    if code in ARITHMETIC:
        # A lowered division may request just the required quotient bits.
        args = [v.type.data.from_bits(1) for v in op.operands]
        if "amount" in attrs:
            amount = attrs["amount"].value.data
            if code == "div" and (
                not isinstance(fmt, FixedType) or not 0 <= amount <= args[1].bits
            ):
                raise VerifyException("invalid real division shift")
            args.append(amount)
        if scalar_format(ARITHMETIC[code](*args)) != fmt.data:
            raise VerifyException("incorrect fixed-point arithmetic result format")
    elif code in ("fadd", "fsub", "fmul", "fdiv"):
        lhs, rhs = (v.type.data.from_bits(0) for v in op.operands)
        prototype = float_binary(code[1:], lhs, rhs, QuantizationMode.TIES_EVEN)
        if scalar_format(prototype) != fmt.data:
            raise VerifyException("incorrect floating-point arithmetic result format")
    elif code in ("fneg", "fpos", "fabs") and op.operands[0].type != fmt:
        raise VerifyException("floating-point sign operations preserve the format")


def _verify_memory(op):
    code = op.name.removeprefix("apy.")
    if code in ("load", "store"):
        memory = op.operands[0].type.data
        if code == "load":
            indices, word = op.operands[1:], op.results[0]
        else:
            indices, word = op.operands[1:-1], op.operands[-1]
            if getattr(op.operands[0].owner, "name", None) == "apy.rom":
                raise VerifyException("cannot write to ROM")
        if word.type.data != memory.element or len(indices) != len(memory.shape):
            raise VerifyException("memory word or index rank mismatch")
        for idx, n in zip(indices, memory.shape):
            bounds = idx.type.data
            if bounds.lower < 0 or bounds.upper >= n:
                raise VerifyException("memory index out of bounds")
    elif code in ("array", "rom"):
        memory = op.results[0].type.data
        if len(op.operands) != prod(memory.shape) or any(
            v.type.data != memory.element for v in op.operands
        ):
            raise VerifyException(
                "memory initializer does not match shape and word format"
            )


def _operation(code):
    """Build IRDL definitions from the same opcode families as the emitter."""
    word = FixedType | ComplexFixedType | FloatType | ComplexFloatType
    complex_word = ComplexFixedType | ComplexFloatType
    scalar = FixedType | FloatType | BoundedIndexType
    fields = {"name": "apy." + code}
    args = ()
    result = None
    if code in MEMORY_OPS:
        fields["verify_"] = _verify_memory
        if code in ("store", "load"):
            fields["memory"] = operand_def(ArrayType)
            fields["indices"] = var_operand_def(BoundedIndexType)
            if code == "store":
                fields["word"] = operand_def(word)
            else:
                result = word
        else:
            result = ArrayType
            if code in ("array", "rom"):
                fields["words"] = var_operand_def(word)
    else:
        fields["verify_"] = _verify_scalar
        if code in ("const", "iconst"):
            fields["value"] = attr_def(builtin.IntegerAttr)
            result = (
                BoundedIndexType if code == "iconst" else word | builtin.IntegerType
            )
        elif code == "induction":
            args, result = (builtin.IndexType,), BoundedIndexType
            fields["start"] = attr_def(builtin.IntegerAttr)
            fields["step"] = attr_def(builtin.IntegerAttr)
        elif code == "cmp":
            args, result = (scalar | builtin.IntegerType,) * 2, builtin.i1
            fields["predicate"] = attr_def(builtin.StringAttr)
        elif code == "not":
            args, result = (builtin.i1,), builtin.i1
        elif code == "from_index":
            args, result = (BoundedIndexType,), FixedType | FloatType
        elif code in ("real", "imag"):
            args, result = (complex_word,), FixedType | FloatType
        elif code == "complex":
            args, result = (FixedType | FloatType,) * 2, complex_word
        elif code == "conj":
            args, result = (complex_word,), complex_word
        elif code in ("abs", "fabs"):
            result = FixedType if code == "abs" else FloatType
            args = (result,)
        elif code in INDEX_ARITHMETIC or code == "icast":
            result = BoundedIndexType
            args = (result,) * (1 if code == "icast" else 2)
        else:
            floating = code.startswith("f")
            result = (
                FloatType | ComplexFloatType
                if floating
                else FixedType | ComplexFixedType
            )
            unary = code.removeprefix("f") in ("cast", "neg", "pos", "shl", "shr")
            args = (result,) * (1 if unary else 2)
            if code in ("shl", "shr"):
                fields["amount"] = attr_def(builtin.IntegerAttr)
            if code == "div":
                fields["amount"] = opt_attr_def(builtin.IntegerAttr)
            if code == "cast":
                fields["overflow"] = attr_def(builtin.StringAttr)
            if code in ("cast", "fcast") or (floating and not unary):
                fields["quantization"] = attr_def(builtin.StringAttr)
    for i, constraint in enumerate(args):
        fields[f"arg{i}"] = operand_def(constraint)
    if result is not None:
        fields["output"] = result_def(result)
    return irdl_op_definition(type(code.title() + "Op", (IRDLOperation,), fields))


OPERATIONS = {code: _operation(code) for code in (*SCALAR_OPS, *MEMORY_OPS)}
APy = Dialect(
    "apy",
    list(OPERATIONS.values()),
    [
        FixedType,
        ComplexFixedType,
        FloatType,
        ComplexFloatType,
        BoundedIndexType,
        ArrayType,
    ],
)


def parse_module(text: str) -> builtin.ModuleOp:
    """Parse and verify MLIR produced by :meth:`~apytypes_hls.Kernel.export_mlir`."""
    context = Context()
    for dialect in (builtin.Builtin, func.Func, arith.Arith, scf.Scf, APy):
        context.load_dialect(dialect)
    module = Parser(context, text).parse_module()
    module.verify()
    return module


def _evaluate(self, interpreter, op, args):
    """Execute one parsed operation; xDSL handles SSA bindings and control flow."""
    code = op.name.removeprefix("apy.")
    attrs = op.attributes
    if code in COMPLEX_OPS:
        return (COMPLEX_OPS[code](*args),)
    if code == "store":
        args[0][args[1:-1]] = args[-1]
        return ()
    if code == "load":
        return (args[0][args[1:]],)
    if code == "cmp":
        return (COMPARISONS[attrs["predicate"].data](*args),)
    if code == "not":
        return (not args[0],)
    if code == "induction":
        return (
            attrs["start"].value.data + args[0].value.data * attrs["step"].value.data,
        )
    if code == "iconst":
        return (attrs["value"].value.data,)
    if code == "icast":
        return args
    if code in INDEX_ARITHMETIC:
        return (INDEX_ARITHMETIC[code](*args),)
    ty = op.results[0].type
    if code == "const":
        raw = attrs["value"].value.data
        return (
            bool(raw)
            if ty == builtin.i1
            else ty.data.from_bits(raw % (1 << ty.data.bits)),
        )
    fmt = ty.data
    if isinstance(fmt, ArrayFormat):
        memory = fmt.zeros()
        if args:
            for value, pos in zip(
                args, product(*(range(n) for n in fmt.shape)), strict=True
            ):
                memory[pos] = value
        return (memory,)
    if code == "from_index":
        return (fmt.from_float(args[0]),)
    if "quantization" in attrs:
        mode = QuantizationMode[attrs["quantization"].data]
        if code == "cast":
            overflow = OverflowMode[attrs["overflow"].data]
            return (args[0].cast(fmt.int_bits, fmt.frac_bits, mode, overflow),)
        if code == "fcast":
            return (args[0].cast(fmt.exp_bits, fmt.man_bits, fmt.bias, mode),)
        return (float_binary(code[1:], *args, mode),)
    if "amount" in attrs:
        args = (*args, attrs["amount"].value.data)
    return (ARITHMETIC[code.removeprefix("f")](*args),)


APyFunctions = register_impls(
    type(
        "APyFunctions",
        (InterpreterFunctions,),
        {op.__name__: impl(op)(_evaluate) for op in APy.operations},
    )
)


def _check_arguments(function, args):
    ports = function.body.block.args
    if len(ports) != len(args):
        raise ValueError(f"expected {len(ports)} arguments, got {len(args)}")
    for i, (port, arg) in enumerate(zip(ports, args)):
        ty = port.type
        if ty == builtin.i1:
            valid = type(arg) is bool
        elif isinstance(ty, BoundedIndexType):
            valid = type(arg) is int and ty.data.lower <= arg <= ty.data.upper
        elif isinstance(ty, ArrayType):
            valid = (
                isinstance(
                    arg, (APyFixedArray, APyCFixedArray, APyFloatArray, APyCFloatArray)
                )
                and ArrayFormat.of(arg) == ty.data
            )
            if any(use.operation.name == "apy.store" for use in port.uses) and any(
                j != i and other is arg for j, other in enumerate(args)
            ):
                raise ValueError("writable memory cannot alias another port")
        else:
            valid = (
                isinstance(arg, (APyFixed, APyCFixed, APyFloat, APyCFloat))
                and scalar_format(arg) == ty.data
            )
        if not valid:
            raise ValueError(f"argument {i} must have format {ty}")


def interpret(module: builtin.ModuleOp, *args) -> tuple:
    """Execute a verified single-function export with positional APyTypes inputs.

    Parameters
    ----------
    module : xdsl.dialects.builtin.ModuleOp
        Module returned by :meth:`~apytypes_hls.Kernel.to_mlir` or :func:`parse_module`.
    *args : scalar or array
        Port values in signature order: real or complex APyTypes scalars
        and arrays, integers and Booleans. Writable arrays
        are changed in place. Callers must respect promised loop limits.

    Returns
    -------
    tuple
        Flattened results in :attr:`~apytypes_hls.Kernel.outputs` order.

    Raises
    ------
    ValueError
        If the input formats, bounds or aliasing constraints are violated.
    """
    (function,) = module.body.block.ops
    _check_arguments(function, args)
    interpreter = Interpreter(module)
    for functions in (FuncFunctions, ArithFunctions, ScfFunctions, APyFunctions):
        interpreter.register_implementations(functions())
    return interpreter.call_op(function, args)
