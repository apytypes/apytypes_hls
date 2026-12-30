"""Generate standalone Bambu and Dynamatic projects for the filter example."""

from pathlib import Path

from filter_step import filter_step

import apytypes_hls as hls

if __name__ == "__main__":
    signal = hls.FixedFormat(3, 5)
    gain = hls.FixedFormat(2, 4)
    kernel = hls.compile(filter_step, inputs={"x": signal, "a": gain, "b": signal})
    for target in ("bambu", "dynamatic"):
        directory = Path("build") / "hls" / target
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in kernel.export_project(target).items():
            (directory / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"{target}: sh {directory.as_posix()}/run.sh")
