"""High-level synthesis from APyTypes programs."""

from .directives import range
from .frontend import compile
from .ir import (
    BoolFormat,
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
    "range",
]
