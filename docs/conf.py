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
]
intersphinx_mapping = {"apytypes": ("https://apytypes.org/", None)}
napoleon_google_docstring = False
napoleon_preprocess_types = True
html_theme = "furo"
html_title = f"{project} {release}"
html_baseurl = "https://apytypes.github.io/apytypes_hls/"
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
autodoc_typehints_format = "short"

# The compiler needs real source files, not functions defined at a doctest prompt.
doctest_path = [str(Path(__file__).resolve().parents[1] / "examples")]
