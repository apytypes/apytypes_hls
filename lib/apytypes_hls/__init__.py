"""High-level synthesis from APyTypes programs."""

from .directives import max_iterations, range
from .frontend import compile
from .ir import (
    BoolFormat,
    CheckBound,
    Comparison,
    CompileError,
    FixedFormat,
    FloatFormat,
    For,
    If,
    IndexFormat,
    Kernel,
    Operation,
    Region,
    SourceLocation,
    Value,
)

__all__ = [
    "BoolFormat",
    "CheckBound",
    "CompileError",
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
    "Value",
    "compile",
    "max_iterations",
    "range",
]
