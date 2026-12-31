"""High-level synthesis from APyTypes programs."""

from .directives import interface, max_iterations, partition, range
from .frontend import compile
from .ir import (
    ArrayFormat,
    BoolFormat,
    CheckBound,
    Comparison,
    CompileError,
    ComplexFixedFormat,
    FixedFormat,
    FloatFormat,
    For,
    If,
    IndexFormat,
    Kernel,
    Operation,
    Region,
    SourceLocation,
    Store,
    Value,
)

__all__ = [
    "ArrayFormat",
    "BoolFormat",
    "CheckBound",
    "CompileError",
    "ComplexFixedFormat",
    "Comparison",
    "FixedFormat",
    "FloatFormat",
    "For",
    "If",
    "IndexFormat",
    "Kernel",
    "Operation",
    "Region",
    "SourceLocation",
    "Store",
    "Value",
    "compile",
    "interface",
    "max_iterations",
    "partition",
    "range",
]
