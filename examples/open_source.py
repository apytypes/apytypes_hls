"""Generate fixed- and floating-point projects for Bambu and Dynamatic."""

from pathlib import Path

from filter_step import filter_step
from mixed_precision import multiply_add

import apytypes_hls as hls


def write_project(kernel: hls.Kernel, target: str, directory: Path) -> None:
    """Write the selected source and launcher without running synthesis."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in kernel.export_project(target).items():
        (directory / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"{target}: sh {directory.as_posix()}/run.sh")


if __name__ == "__main__":
    signal = hls.FixedFormat(3, 5)
    gain = hls.FixedFormat(2, 4)
    kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})
    for target, fmt in (
        ("bambu", hls.FloatFormat(6, 12, 10)),
        ("dynamatic", hls.FloatFormat(8, 23)),
    ):
        root = Path("build") / "hls"
        write_project(kernel, target, root / target)
        # Both tools require uniform precision in this exporter.
        floating = hls.compile(multiply_add, inputs={"u": fmt, "v": fmt, "c": fmt})
        write_project(floating, target, root / f"{target}-float")
