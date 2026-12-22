# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import os
import shutil
import sys

import docutils.nodes
import sphinxcontrib.katex

with open("../src/struphy/console/main.py") as f:
    exec(f.read())

# -- Project information -----------------------------------------------------
import importlib.metadata

__version__ = importlib.metadata.version("struphy")

project = "struphy"
copyright = "2019-2026 (c) Struphy dev team | Max Planck Institute for Plasma Physics"
author = "Struphy dev team | Max Planck Institute for Plasma Physics"
version = __version__

# The full version, including alpha/beta/rc tags
release = __version__

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.coverage",
    "sphinxcontrib.katex",
    "sphinx.ext.viewcode",
    "nbsphinx",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.graphviz",
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.bibtex",
]

# Math with KaTeX, rendered to HTML at build time (needs Node.js, `node` on PATH; KaTeX itself ships with
# sphinxcontrib-katex). The browser then only loads the KaTeX CSS and fonts: pages with many formulas (e.g.
# models-all.html, ~1300 math blocks) appear at once, without client-side typesetting (MathJax took ~15 s there).
# Without node (e.g. local builds), KaTeX renders the math in the browser instead; that fallback is only good
# for a quick look (`:nowrap:` and MyST amsmath blocks then show as raw TeX). Formulas KaTeX can't parse are
# reported as warnings at the end of the build (_warn_katex_errors). With prerendering, don't build with
# `sphinx-build -j N`: the forked workers would share one KaTeX server connection.
katex_prerender = shutil.which("node") is not None
if not katex_prerender:
    print("conf.py: node not found, KaTeX renders the math in the browser (katex_prerender = False)")

_katex_get_latex = sphinxcontrib.katex.get_latex


def _katex_get_latex_aligned(node):
    r"""Wrap display math like sphinx.ext.mathjax does, which sphinxcontrib-katex doesn't.

    Blank-line separated parts of a ``.. math::`` block go on separate lines (``aligned``), and parts
    containing ``\\`` into ``split``. Without this, KaTeX puts the parts side by side.
    """
    latex = _katex_get_latex(node)
    if not isinstance(node, docutils.nodes.math_block) or node.get("nowrap", node.get("no-wrap", False)):
        return latex
    parts = [part for part in latex.split("\n\n") if part.strip()]
    parts = [r"\begin{split}" + part + r"\end{split}" if r"\\" in part else part for part in parts]
    if len(parts) > 1:
        return r"\begin{aligned}" + r"\\".join(parts) + r"\end{aligned}"
    return parts[0] if parts else latex


# html_visit_displaymath of sphinxcontrib-katex looks up get_latex at call time
sphinxcontrib.katex.get_latex = _katex_get_latex_aligned

# Bibliography (sphinxcontrib-bibtex): all references in doc/references.bib. Pages cite with :footcite:p:`key`
# (or :footcite:t:`key`) and list their references at the end with ".. footbibliography::".
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"
bibtex_foot_reference_style = "foot"

_skip_tutorials = os.environ.get("STRUPHY_DOCS_SKIP_TUTORIALS") == "1"
if not _skip_tutorials:
    extensions.append("sphinx_collections")
else:
    tags.add("skip_tutorials")  # noqa: F821 - injected by Sphinx


def _struphy_is_compiled():
    """Whether `struphy compile` has been run (state.yml exists in the installed package)."""
    try:
        from struphy.utils.utils import STRUPHY_LIBPATH
    except ImportError:
        return False
    return os.path.isfile(os.path.join(STRUPHY_LIBPATH, "state.yml"))


# Notebooks are slow to run and many depend on compiled Struphy kernels,
# so only execute them when Struphy has been compiled; otherwise reuse stored outputs.
nbsphinx_execute = "auto" if _struphy_is_compiled() else "never"
# nbsphinx_kernel_name = "local-env"  # This is just for Stefan's local machine, where the system kernel does not work.

napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = True
napoleon_attr_annotations = False

# Set path to outside sources for sphinxcontrib-collections.
if not _skip_tutorials:
    collections = {
        "notebooks": {
            "driver": "copy_folder",
            "source": "../tutorials/",
            "target": "tutorials/",
            "ignore": ["*.py", ".sh"],
        }
    }

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
if _skip_tutorials:
    exclude_patterns.extend(["sections/tutorials.rst", "sections/dev_guide.rst"])

# mock imports
# autodoc_mock_imports = ["mpi4py"]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# html_theme = 'sphinx_rtd_theme'
# html_theme = 'classic'
# html_theme = 'press'
html_theme = "pydata_sphinx_theme"

html_theme_options = {
    "sidebarwidth": 270,
    "show_nav_level": 3,
    "show_toc_level": 1,
    "navigation_depth": 4,
    "header_links_before_dropdown": 8,
    "primary_sidebar_end": ["sidebar-ethical-ads"],
    "external_links": [
        {"name": "Struphy repo", "url": "https://github.com/struphy-hub/struphy"},
        {
            "name": "Struphy LinkedIn",
            "url": "https://www.linkedin.com/company/struphy/",
        },
        {
            "name": "Struphy MatrixChat",
            "url": "https://matrix.to/#/!wqjcJpsUvAbTPOUXen:mpg.de?via=mpg.de&via=academiccloud.de",
        },
    ],
}

# html_theme_options = {
#     "rightsidebar": "false",
#     "stickysidebar": "true",
#     "footerbgcolor": "Coral",
#     "externalrefs": "true",
#     #"body_min_width": 800,
# }

html_sidebars = {
    "**": ["globaltoc.html", "relations.html", "searchbox.html"],
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# These paths are either relative to html_static_path
# or fully qualified paths (eg. https://...)
html_css_files = [
    "css/custom.css",
]

# other
highlight_language = "none"

autodoc_member_order = "bysource"

html_logo = "dog-cartoon-struphy.jpg"
# html_theme_options = {
#     'display_version': True,
#     'style_external_links': True,
# }

# inheritance diagrams
inheritance_graph_attrs = dict(
    rankdir="LR",
    ratio="auto",
    size='"4.0, 20.0"',
    fontsize="8",
    resolution=300.0,
)

inheritance_node_attrs = dict(
    shape="ellipse",
    fontsize="8",
    height=0.25,
    color="maroon4",
    style="filled",
)

# markdown parsing
myst_enable_extensions = [
    "amsmath",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]

myst_dmath_allow_labels = True


def _append_propagator_links(app, what, name, obj, options, lines):
    """Append the propagators of a model in splitting order to the docstring of ``doc_discretization``.

    The list is generated from the model's ``Propagators`` (see ``StruphyModel.propagators_links``), so that inherited
    models show their own propagators. Docstrings that already list the propagators (a numbered list starting with
    ``1. :class:`~struphy.propagators.``) are left as they are.
    """
    if not name.endswith(".doc_discretization"):
        return
    model = getattr(obj, "__self__", None)
    if model is None or not hasattr(model, "propagators_links"):
        return
    if any(line.strip().startswith("1. :class:`~struphy.propagators.") for line in lines):
        return
    try:
        links = model.propagators_links()
    except Exception as e:  # the docs must build also if a Propagators class cannot be instantiated
        print(f"WARNING: could not list the propagators of {model.__name__}: {e}")
        return
    lines += [""] + links.splitlines() + [""]


def _warn_katex_errors(app, exception):
    """Warn about formulas KaTeX could not render.

    With katex_prerender, sphinxcontrib-katex renders with throwOnError=False: a formula KaTeX can't parse
    shows up as red TeX source in the page, without any build warning.
    """
    if exception is not None or not katex_prerender or app.builder.format != "html":
        return
    import html
    import re
    from pathlib import Path

    from sphinx.util import logging

    logger = logging.getLogger(__name__)
    # parse errors: the whole formula becomes <span class="katex-error" title="message">source</span>
    parse_error = re.compile(r'<span class="katex-error" title="([^"]*)"[^>]*>(.*?)</span>', re.S)
    # unknown commands: the formula is rendered, with the command as red text (errorColor #cc0000)
    math_ml = re.compile(r"<math\b.*?</math>", re.S)
    unknown_cmd = re.compile(r'<mstyle mathcolor="#cc0000"><mtext>(\\[^<]*)</mtext></mstyle>')
    tex_source = re.compile(r'<annotation encoding="application/x-tex">(.*?)</annotation>', re.S)
    for page in sorted(Path(app.outdir).rglob("*.html")):
        text = page.read_text(encoding="utf-8", errors="ignore")
        if "#cc0000" not in text:
            continue
        name = page.relative_to(app.outdir)
        for message, tex in parse_error.findall(text):
            logger.warning("KaTeX error in %s: %s | %s", name, html.unescape(message), html.unescape(tex)[:200])
        for block in math_ml.findall(text):
            commands = unknown_cmd.findall(block)
            if commands:
                source = tex_source.search(block)
                tex = html.unescape(source.group(1)).strip() if source else ""
                logger.warning("KaTeX unknown command %s in %s | %s", ", ".join(commands), name, tex[:200])


def setup(app):
    app.connect("autodoc-process-docstring", _append_propagator_links)
    app.connect("build-finished", _warn_katex_errors)
