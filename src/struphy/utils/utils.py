import atexit
import inspect
import json
import logging
import logging.config
import os
import pathlib
import subprocess
import tempfile
import warnings
from typing import Literal, get_args

import numpy as np
import yaml
from maybempi import MPI

import struphy

logger = logging.getLogger("struphy")

# Get the path to the Struphy library
STRUPHY_LIBPATH = struphy.__path__[0]


def read_state(libpath=STRUPHY_LIBPATH):
    """
    Reads the 'state.yml' file located in the Struphy library path.

    Returns:
    --------
    dict
        A dictionary containing the parsed YAML content of the 'state.yml' file.
        If the file is not found or there is an error parsing the YAML file,
        an empty dictionary is returned. An empty file also gives an empty dictionary.
    """

    state_file = os.path.join(libpath, "state.yml")
    try:
        with open(state_file, "r") as f:
            state = yaml.load(f, Loader=yaml.FullLoader) or {}
    except FileNotFoundError as e:
        logger.info(f"The state file '{state_file}' was not found. Creating a new one.")
        state = {}
    except yaml.YAMLError as e:
        logger.info(f"Error {e}: parsing the YAML file")
        state = {}

    return state


def get_paths(state, libpath=STRUPHY_LIBPATH):
    """Get input, output, and batch paths from the state or set defaults."""
    i_path = state.get("i_path", os.path.join(libpath, "io/inp"))
    o_path = state.get("o_path", os.path.join(libpath, "io/out"))
    b_path = state.get("b_path", os.path.join(libpath, "io/batch"))

    return i_path, o_path, b_path


def update_state(state):
    """Update i_path, o_path, b_path in state if they are not set."""
    i_path, o_path, b_path = get_paths(state=state)
    state["i_path"] = i_path
    state["o_path"] = o_path
    state["b_path"] = b_path


def save_state(state, libpath=STRUPHY_LIBPATH):
    """Save the state to state.yml and write the kernels to kernels.txt."""
    state_file = os.path.join(libpath, "state.yml")
    dict_to_yaml(state, state_file)
    if "kernels" in state:
        kernel_file = os.path.join(libpath, "kernels.txt")
        kernels_to_txt(state["kernels"], kernel_file)


def print_all_attr(obj):
    """Print all object's attributes that do not start with "_" to screen."""
    import cunumpy as xp

    for k in dir(obj):
        if k[0] != "_":
            v = getattr(obj, k)
            if isinstance(v, xp.ndarray):
                v = f"{type(getattr(obj, k))} of shape {v.shape}"
            if "proj_" in k or "quad_grid_" in k:
                v = "(arrays not displayed)"
            logger.info(f"{k:<26}{v}")


def _replace_atomically(write, output: str):
    """Call write(file) on a temporary file next to output, then move it to output.

    Concurrent readers (e.g. several ranks running the CLI) then see either the
    old or the new file, never a partially written one."""
    tmp = f"{output}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    try:
        with open(tmp, "w") as file:
            write(file)
        os.replace(tmp, output)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def dict_to_yaml(dictionary: dict, output: str):
    """Write dictionary to file and save in output."""
    _replace_atomically(
        lambda file: yaml.dump(
            dictionary,
            file,
            Dumper=MyDumper,
            default_flow_style=None,
            sort_keys=False,
            indent=4,
            line_break="\n",
        ),
        output,
    )
    # logger.info(f"dict written to {output}.")


def kernels_to_txt(kernels: list, output: str):
    """Write state[kernels] to .txt file for pyccel make."""
    _replace_atomically(lambda file: file.writelines(f"{ker}\n" for ker in kernels), output)
    # logger.info(f"kernels written to {output}.")


def check_option(opt, *options):
    """Check if opt is contained in options; if opt is a list, checks for each element."""
    opts = []
    for o in options:
        opts.extend(get_args(o))
    if not isinstance(opt, list | tuple):
        opt = [opt]
    for o in opt:
        assert o in opts, f"Option '{o}' is not in {opts}."


def unit_basis(basis):
    """``basis`` with the deprecated name ``"norm"`` of the unit tangent basis replaced by ``"unit"`` (with a
    ``FutureWarning``, shown to users by default); other values are returned unchanged.

    The unit basis vectors are the normalized tangent vectors :math:`\\hat{\\mathbf e}_i / |\\hat{\\mathbf e}_i|` with
    :math:`\\hat{\\mathbf e}_i = \\partial F / \\partial \\eta_i`, see the section "Geometric finite elements" of the
    documentation."""
    if basis == "norm":
        warnings.warn(
            'The basis "norm" is deprecated, use "unit" (components with respect to the unit tangent vectors).',
            FutureWarning,
            stacklevel=3,
        )
        return "unit"
    return basis


class MyDumper(yaml.SafeDumper):
    # HACK: insert blank lines between top-level objects
    # inspired by https://stackoverflow.com/a/44284819/3786245
    def write_line_break(self, data=None):
        super().write_line_break(data)

        if len(self.indents) == 1:
            super().write_line_break()

    def ignore_aliases(self, data):
        return True


def _represent_numpy_scalar(dumper, data):
    """Represent NumPy scalar values using their native Python value."""
    return dumper.represent_data(data.item())


def _represent_numpy_array(dumper, data):
    """Represent NumPy arrays as regular YAML sequences."""
    return dumper.represent_data(data.tolist())


MyDumper.add_multi_representer(np.generic, _represent_numpy_scalar)
MyDumper.add_multi_representer(np.ndarray, _represent_numpy_array)


def subp_run(cmd, cwd="libpath", check=True):
    """Call subprocess.run and print run command."""
    from struphy.utils.utils import STRUPHY_LIBPATH

    if cwd == "libpath":
        cwd = STRUPHY_LIBPATH

    print(f"\nRunning the following command as a subprocess:\n{' '.join(cmd)}\nfrom {cwd}")
    subprocess.run(cmd, cwd=cwd, check=check)


def _git_output(args: list, cwd: str, timeout: float = 5.0) -> str | None:
    """Stripped stdout of ``git <args>`` run in ``cwd``; None if git is missing, fails or times out."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            # read-only: don't let `git status` refresh (lock) the index of the checkout
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _feectools_info() -> dict:
    """Version and git commit of the imported feectools (None where unknown), see :func:`code_info`."""
    import importlib.metadata
    import importlib.util

    try:
        version = importlib.metadata.version("feectools")
    except Exception:
        version = None
    commit = None
    try:
        # feectools is a namespace package (no __init__.py): its folder from the search locations
        spec = importlib.util.find_spec("feectools")
        locations = list(spec.submodule_search_locations or []) if spec is not None else []
        path = locations[0] if locations else None
    except Exception:
        path = None
    # the folder must be tracked by the repository (e.g. the submodule), not just lie inside one
    if path and _git_output(["ls-files", "--", "."], cwd=path):
        commit = _git_output(["rev-parse", "HEAD"], cwd=path) or None
    return {"feectools_version": version, "feectools_git_commit": commit}


def code_info(libpath: str = STRUPHY_LIBPATH) -> dict:
    """Version and git state of the Struphy code that is running, for the run metadata.

    Runs a few short ``git`` subprocesses, so call it on one rank only. It never raises.

    Parameters
    ----------
    libpath : str
        Directory of the imported ``struphy`` package.

    Returns
    -------
    dict
        ``version``: installed Struphy version (None if the package metadata is missing);
        ``git_commit``: full SHA of ``HEAD`` if ``struphy`` is imported from a git checkout (e.g. an
        editable install), else None; ``git_dirty``: whether tracked files of the source folder (the parent
        of the package, ``src/``) have uncommitted changes, None if not a checkout; ``git_branch``: branch
        name, None if not a checkout or in detached-HEAD state; ``feectools_version`` and ``feectools_git_commit``:
        the same for the FEEC library feectools (its changes are not seen by ``git_dirty``; the commit is given if
        feectools is imported from a git checkout, e.g. the submodule of an editable install).
    """
    import importlib.metadata

    try:
        version = importlib.metadata.version("struphy")
    except Exception:
        version = None
    info = {"version": version, "git_commit": None, "git_dirty": None, "git_branch": None}
    info.update(_feectools_info())

    # struphy must be tracked by the repository, not just lie inside one (e.g. a venv in a user's project)
    if _git_output(["ls-files", "--error-unmatch", "__init__.py"], cwd=libpath) is None:
        return info
    commit = _git_output(["rev-parse", "HEAD"], cwd=libpath)
    if not commit:
        return info
    info["git_commit"] = commit
    src = os.path.dirname(libpath)
    status = _git_output(["status", "--porcelain", "--untracked-files=no", "--", "."], cwd=src)
    info["git_dirty"] = None if status is None else bool(status)
    branch = _git_output(["rev-parse", "--abbrev-ref", "HEAD"], cwd=libpath)
    info["git_branch"] = branch if branch and branch != "HEAD" else None
    return info


def __dataclass_repr_no_defaults__(obj):
    out = f"{type(obj).__name__}("
    for k, v in obj.__dict__.items():
        if k not in obj.__dataclass_fields__:
            continue
        default_value = obj.__dataclass_fields__[k].default
        if v != default_value:
            out += f"{k}={repr(v)}, "
    out = out.rstrip(", ") + ")"
    return out


def __dataclass_repr_all_stacked__(obj):
    out = f"{type(obj).__name__}(\n"
    for k, v in obj.__dict__.items():
        if k not in obj.__dataclass_fields__:
            continue
        out += " " * 4
        out += f"{k}={repr(v)},\n"
    out = out.rstrip(", ") + ")"
    return out


def __class_with_params_repr_no_defaults__(cls_instance):
    sig = inspect.signature(cls_instance.__class__.__init__)
    defaults = {k: v.default for k, v in sig.parameters.items() if k != "self"}
    out = f"{cls_instance.__class__.__name__}("
    for k, v in cls_instance.params.items():
        if k in defaults and v != defaults[k]:
            out += f"{k}={v!r}, "
    out += ")"
    return out


def all_class_params_are_default(cls_instance):
    return cls_instance.__repr_no_defaults__() == cls_instance.__class__.__name__ + "()"


def ruff_autofix_and_format(code: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w+") as tmp:
        tmp.write(code)
        tmp.flush()
        # Run Ruff to autofix (remove unused imports)
        subprocess.run(
            ["ruff", "check", "--select", "F401", "--fix", tmp.name],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Run Ruff formatter
        subprocess.run(
            ["ruff", "format", tmp.name],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tmp.seek(0)
        result = tmp.read()
    return result


def all_subclasses(cls):
    subclasses = cls.__subclasses__()
    subclasses = subclasses + [g for s in subclasses for g in all_subclasses(s)]
    return subclasses


if __name__ == "__main__":
    from struphy import set_logging_level

    logger = logging.getLogger("struphy")
    logger.debug("debug message", extra={"x": "hello"})
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")
    try:
        1 / 0
    except ZeroDivisionError:
        logger.exception("exception message")

    set_logging_level(logging.DEBUG)

    logger.debug("\ndebug message", extra={"x": "hello"})
    logger.info("info message")
