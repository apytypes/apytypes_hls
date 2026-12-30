"""High-level synthesis from APyTypes programs."""

from .directives import range
from .frontend import compile
from .ir import (
    Comparison,
    CompileError,
    FixedFormat,
    FloatFormat,
    For,
    If,
    Kernel,
    Operation,
    Region,
    SourceLocation,
    Value,
)

__all__ = [
    "CompileError",
    "Comparison",
    "FixedFormat",
    "FloatFormat",
    "For",
    "If",
    "Kernel",
    "Operation",
    "Region",
    "SourceLocation",
    "Value",
    "compile",
    "range",
]
