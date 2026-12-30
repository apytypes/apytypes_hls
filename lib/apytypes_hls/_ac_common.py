"""Shared Algorithmic C quantization modes and exact constant construction."""

from apytypes import QuantizationMode

from .ir import CompileError, Operation

_ROUNDING = {
    "TO_NEG": "AC_TRN",
    "TO_ZERO": "AC_TRN_ZERO",
    "TIES_POS": "AC_RND",
    "TIES_NEG": "AC_RND_MIN_INF",
    "TIES_ZERO": "AC_RND_ZERO",
    "TIES_AWAY": "AC_RND_INF",
    "TIES_EVEN": "AC_RND_CONV",
    "TIES_ODD": "AC_RND_CONV_ODD",
}
RESERVED = {"main", "ac_fixed", "ac_int", *_ROUNDING.values(), "AC_WRAP", "AC_SAT"}


def rounding(op: Operation, target: str) -> str:
    mode = _ROUNDING.get(QuantizationMode(op.quantization.value).name)
    if not mode:
        raise CompileError(f"unsupported {target} {op.label()}", op.location)
    return mode


def raw_fixed(name: str, width: int, integer: int, raw: int) -> list[str]:
    """Build a signed mantissa or fixed constant without host rounding."""
    lines = [f"    ac_fixed<{width}, {integer}, true> {name} = 0;"]
    for offset in range(0, width, 32):
        size = min(32, width - offset)
        word = (raw >> offset) & ((1 << size) - 1)
        if word:
            lines.append(
                f"    {name}.set_slc({offset}, ac_int<{size}, false>(0x{word:x}u));"
            )
    return lines
