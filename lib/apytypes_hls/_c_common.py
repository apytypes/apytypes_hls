"""Name checks shared by the C and C++ exporters."""

from .ir import CompileError, Kernel

_RESERVED = set(
    """
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char
    char8_t char16_t char32_t class compl concept const consteval constexpr
    constinit const_cast continue co_await co_return co_yield decltype default
    delete do double dynamic_cast else enum explicit export extern false float
    for friend goto if inline int long mutable namespace new noexcept not not_eq
    nullptr operator or or_eq private protected public register reinterpret_cast
    requires return short signed sizeof static static_assert static_cast struct
    switch template this thread_local throw true try typedef typeid typename
    union unsigned using virtual void volatile wchar_t while xor xor_eq
    restrict _Alignas _Alignof _Atomic _Bool _Complex _Generic _Imaginary
    _Noreturn _Static_assert _Thread_local
""".split()
)


def temporary_prefix(kernel: Kernel, *, reserved: set[str]) -> str:
    """Keep the external names and allocate a disjoint namespace for temporaries."""
    names = [kernel.name, *(v.name for v in kernel.inputs)]
    for name in names:
        if (
            not name.isascii()
            or not name.isidentifier()
            or name in _RESERVED
            or name in reserved
            or "__" in name
        ):
            raise CompileError(f"unsupported C/C++ identifier: {name}")
    prefix = "v"
    while any(name.startswith(prefix) for name in names):
        prefix += "v"
    return prefix
