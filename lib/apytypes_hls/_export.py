"""Choose the source language, numeric implementation and matching launcher."""

from . import ac_fixed, ac_float, portable, vitis
from .float_c import emit_float
from .ir import BoolFormat, FloatFormat, IndexFormat, Kernel


def _float_format(kernel: Kernel) -> FloatFormat | None:
    """A Boolean or integer result alone does not identify the arithmetic backend."""
    fmt = kernel.output.format
    if isinstance(fmt, FloatFormat):
        return fmt
    if isinstance(fmt, (BoolFormat, IndexFormat)):
        for value in kernel.inputs:
            if isinstance(value.format, FloatFormat):
                return value.format
        for op in kernel.scalar_operations():
            if isinstance(op.result.format, FloatFormat):
                return op.result.format
    return None


def emit_cpp(kernel: Kernel, target: str | None, allow_flush_to_zero: bool) -> str:
    if not isinstance(allow_flush_to_zero, bool):
        raise TypeError("allow_flush_to_zero must be a bool")
    floating = _float_format(kernel) is not None
    if target is None:
        target = "vitis" if floating else "ac_fixed"
    if target == "vitis":
        return vitis.emit_cpp(kernel, allow_flush_to_zero=allow_flush_to_zero)
    if target == "ac_float" or (target == "catapult" and floating):
        return ac_float.emit_cpp(kernel, target)
    if target in ("ac_fixed", "catapult"):
        return ac_fixed.emit_cpp(kernel, target)
    if target not in ("bambu", "dynamatic"):
        raise ValueError(f"unsupported C++ target: {target}")
    return _source(kernel, target, False)[0]


def _source(kernel: Kernel, target: str, force_c99: bool) -> tuple[str, str, str]:
    """Keep source, filename and required compiler options together."""
    if not isinstance(force_c99, bool):
        raise TypeError("force_c99 must be a bool")
    if target not in ("bambu", "dynamatic"):
        raise ValueError(f"unsupported C target: {target}")
    filename = f"{kernel.name}.c"
    fmt = _float_format(kernel)
    if fmt is not None:
        source, options = emit_float(kernel, target, fmt)
        return source, filename, options
    if target == "bambu" and not force_c99 and not ac_fixed.needs_c99(kernel):
        # Infer scalar AC ports instead of a memory bus for the reference.
        options = "--std=c++14 --generate-interface=INFER"
        return ac_fixed.emit_cpp(kernel, target), f"{kernel.name}.cpp", options
    return portable.emit_c(kernel, target, force_c99=force_c99), filename, ""


def emit_c(kernel: Kernel, target: str, force_c99: bool) -> str:
    if not isinstance(force_c99, bool):
        raise TypeError("force_c99 must be a bool")
    return _source(kernel, target, force_c99 or target == "bambu")[0]


def emit_project(kernel: Kernel, target: str, force_c99: bool) -> dict[str, str]:
    script = '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\n'
    if target == "xls":
        if not isinstance(force_c99, bool):
            raise TypeError("force_c99 must be a bool")
        if force_c99:
            raise ValueError("force_c99 is not applicable to XLS IR")
        name = kernel.name
        source = kernel.export_xls()
        script += f"""\
opt_main {name}.ir > {name}.opt.ir
exec codegen_main --generator=combinational --use_system_verilog=false {name}.opt.ir > {name}.v
"""
        return {f"{name}.ir": source, "run.sh": script}
    source, filename, options = _source(kernel, target, force_c99)
    if target == "bambu":
        script += f"exec bambu {filename} --top-fname={kernel.name}"
        script += f" {options}\n" if options else "\n"
    else:
        script += f"""\
: "${{DYNAMATIC_DIR:?Set DYNAMATIC_DIR to the Dynamatic installation root}}"
project=$(pwd)
cd "$DYNAMATIC_DIR"
cat > "$project/run.dyn" <<EOF
set-src $project/{filename}
compile
write-hdl
exit
EOF
exec ./bin/dynamatic --run "$project/run.dyn" --exit-on-failure
"""
    return {filename: source, "run.sh": script}
