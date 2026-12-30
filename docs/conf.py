"""Sphinx configuration for apytypes_hls."""

from importlib.metadata import version as package_version
from pathlib import Path

project = "apytypes_hls"
release = package_version(project)
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx_gallery.gen_gallery",
]
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "ignore_pattern": r"^(?!(bambu|catapult|dynamatic|vitis|xls)\.py$)",
    "filename_pattern": r"\.py$",
    "within_subsection_order": "FileNameSortKey",
    # Regenerate files even when only the exporter has changed.
    "run_stale_examples": True,
    "capture_repr": (),
    "image_scrapers": (),
    "reset_modules": (),
    "notebook_extensions": set(),
    "write_computation_times": False,
    "min_reported_time": 1,
}
intersphinx_mapping = {"apytypes": ("https://apytypes.org/", None)}
napoleon_google_docstring = False
napoleon_preprocess_types = True
html_theme = "furo"
html_static_path = ["_static"]
html_logo = "_static/apytypeshlslogo.svg"
html_favicon = "_static/apytypeshlsicon.ico"
html_css_files = ["gallery.css"]
html_title = "APyTypes HLS documentation"
html_baseurl = "https://apytypes.github.io/apytypes_hls/"
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
autodoc_typehints_format = "short"

# The compiler needs real source files, not functions defined at a doctest prompt.
doctest_path = [str(Path(__file__).resolve().parents[1] / "examples")]
