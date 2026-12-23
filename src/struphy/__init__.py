# Logging parameters and filters
import atexit
import logging
import logging.config
import os
from typing import TYPE_CHECKING

from maybempi import launched_under_mpi


class RankZeroFilter(logging.Filter):
    def __init__(self, rank: int):
        super().__init__()
        self.rank = rank

    def filter(self, record):
        return self.rank == 0


class BelowWarningFilter(logging.Filter):
    """Let only DEBUG and INFO records pass (WARNING and above go to stderr)."""

    def filter(self, record):
        return record.levelno < logging.WARNING


# logger configuration
config = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "simple": {"format": "%(message)s"},
        "detailed": {
            "format": "[%(levelname)s|%(module)s|L%(lineno)d] %(asctime)s: %(message)s",
            "datefmt": "%Y-%m-%dT%H:%M:%S%z",
        },
    },
    "filters": {
        "below_warning": {"()": BelowWarningFilter},
    },
    "handlers": {
        "stdout": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "simple",
            "filters": ["below_warning"],
            "stream": "ext://sys.stdout",
        },
        "stderr": {
            "class": "logging.StreamHandler",
            "level": "WARNING",
            "formatter": "simple",
            "stream": "ext://sys.stderr",
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "DEBUG",
            "formatter": "detailed",
            # Overridable via STRUPHY_LOG_FILE so processes sharing a cwd (e.g. several
            # profiling jobs launched from the same case directory) don't rotate the
            # same file concurrently -- RotatingFileHandler's rollover isn't safe across
            # separate OS processes and races with FileNotFoundError when they collide.
            "filename": os.environ.get("STRUPHY_LOG_FILE", "struphy.log"),
            "maxBytes": 10000,
            "backupCount": 3,
        },
    },
    "loggers": {
        "struphy": {"level": "WARNING", "handlers": ["stdout", "stderr", "file"]},
        # feectools (e.g. the iterative solvers in feectools.linalg.solvers) logs to the same handlers
        "feectools": {"level": "WARNING", "handlers": ["stdout", "stderr", "file"]},
    },
}


def set_logging_level(level: int = logging.WARNING, feectools_level: int | None = None):
    """Set the logging levels of the struphy and feectools loggers.

    Useful levels are:
    * logging.DEBUG: for detailed debugging information, e.g. the solver iterations of every time step.
    * logging.INFO: for general informational messages about the simulation setup and progress, plus key events.
    * logging.WARNING: for warnings about potential issues that do not stop the simulation (e.g. a linear solve that
      did not converge).
    * logging.ERROR: for errors that occur during the simulation, which may affect results but do not necessarily stop the simulation.
    * logging.CRITICAL: for critical errors that likely cause the simulation to stop or produce invalid results.

    Which handler a record ends up in is fixed by the configuration and not changed here:
    DEBUG/INFO go to stdout, WARNING and above to stderr; records that pass the logger level are also written to the log file.

    Parameters
    ----------
    level : int
        Level of the "struphy" logger. At DEBUG, the propagators log the statistics of their solvers in every time step
        (e.g. ``Iterations for ShearAlfven: 14``).

    feectools_level : int, optional
        Level of the "feectools" logger; the same as ``level`` if None. At DEBUG, the feectools solvers log the
        residual of every iteration and a summary of every solve, which is a lot of output; e.g.
        ``set_logging_level(logging.DEBUG, feectools_level=logging.WARNING)`` shows only the per-step statistics.
    """
    logger = logging.getLogger("struphy")
    logger.setLevel(level)
    logging.getLogger("feectools").setLevel(level if feectools_level is None else feectools_level)

    logger.debug(
        f"\nNew logger level: {logger.level}, effective: {logger.getEffectiveLevel()}, propagate: {logger.propagate}"
    )
    for h in logger.handlers:
        logger.debug(f"{type(h).__name__}: handler level: {h.level}")


def setup_logging(logging_level: int = logging.WARNING):
    """Setup logging configuration for struphy."""
    logger = logging.getLogger("struphy")

    log_path = config["handlers"]["file"]["filename"]
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    logging.config.dictConfig(config)

    set_logging_level(logging_level)

    # Add RankZeroFilter to all handlers. maybempi decides from the environment of the MPI launcher
    # (mpirun, mpiexec, srun, ...) whether this process is an MPI rank, without importing mpi4py, which
    # would initialize MPI. Serial runs never import mpi4py: `from maybempi import MPI` is then a serial
    # stand-in. MAYBEMPI=0/1 overrides the detection.
    if not launched_under_mpi():
        rank = 0
    else:
        # feectools binds this rank's GPU (CuPy backend) before MPI starts, as CUDA-aware MPI requires
        import feectools.ddm  # noqa: F401
        from maybempi import MPI

        rank = MPI.COMM_WORLD.Get_rank()
    rank_filter = RankZeroFilter(rank)

    # Apply filter to struphy and feectools logger handlers (dictConfig shares the handler objects; addFilter
    # does not add a filter twice)
    for name in ("struphy", "feectools"):
        for handler in logging.getLogger(name).handlers:
            handler.addFilter(rank_filter)

    # Apply filter to root logger handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        handler.addFilter(rank_filter)

    # Start queue handler listener if present
    queue_handler = None
    for handler in logger.handlers:
        if hasattr(handler, "listener"):
            queue_handler = handler
            break
    if queue_handler is not None:
        queue_handler.listener.start()
        atexit.register(queue_handler.listener.stop)


# Default logging setup
logger = logging.getLogger("struphy")
setup_logging(logging_level=logging.WARNING)
logger.info(f"Logging setup complete, log-file at {config['handlers']['file']['filename']}")

# Public API components.
#
# They are resolved lazily (PEP 562): ``import struphy`` stays cheap, and
# ``from struphy import X`` only imports the module that actually provides ``X``.
# Importing everything eagerly pulled in the whole package (geometry, models,
# post-processing, feectools, ...), costing several seconds.
_LAZY_API = {
    "Compiler": "struphy.api.compiler",
    "domains": "struphy.api.domains",
    "equils": "struphy.api.equils",
    "grids": "struphy.api.grids",
    "MultiGridOptions": "struphy.api.linear_algebra",
    "maxwellians": "struphy.api.maxwellians",
    "ButcherTableau": "struphy.api.ode",
    "BaseUnits": "struphy.api.options",
    "DerhamOptions": "struphy.api.options",
    "EnvironmentOptions": "struphy.api.options",
    "FieldsBackground": "struphy.api.options",
    "ProfilingOptions": "struphy.api.options",
    "Time": "struphy.api.options",
    "BinningPlot": "struphy.api.particles",
    "BoundaryParameters": "struphy.api.particles",
    "KernelDensityPlot": "struphy.api.particles",
    "LoadingParameters": "struphy.api.particles",
    "SavingParameters": "struphy.api.particles",
    "SortingParameters": "struphy.api.particles",
    "SPHParameters": "struphy.api.particles",
    "WeightsParameters": "struphy.api.particles",
    "perturbations": "struphy.api.perturbations",
    "Output": "struphy.api.post_processing",
    "open_output": "struphy.api.post_processing",
    "Simulation": "struphy.api.simulation",
}

if TYPE_CHECKING:  # static analysis and IDEs see the eager imports
    from struphy.api.compiler import Compiler
    from struphy.api.domains import domains
    from struphy.api.equils import equils
    from struphy.api.grids import grids
    from struphy.api.linear_algebra import MultiGridOptions
    from struphy.api.maxwellians import maxwellians
    from struphy.api.ode import ButcherTableau
    from struphy.api.options import (
        BaseUnits,
        DerhamOptions,
        EnvironmentOptions,
        FieldsBackground,
        ProfilingOptions,
        Time,
    )
    from struphy.api.particles import (
        BinningPlot,
        BoundaryParameters,
        KernelDensityPlot,
        LoadingParameters,
        SavingParameters,
        SortingParameters,
        SPHParameters,
        WeightsParameters,
    )
    from struphy.api.perturbations import perturbations
    from struphy.api.post_processing import Output, open_output
    from struphy.api.simulation import Simulation

__all__ = [
    "Compiler",
    "domains",
    "equils",
    "grids",
    "maxwellians",
    "EnvironmentOptions",
    "BaseUnits",
    "Time",
    "ProfilingOptions",
    "perturbations",
    "LoadingParameters",
    "WeightsParameters",
    "BoundaryParameters",
    "SortingParameters",
    "SPHParameters",
    "SavingParameters",
    "BinningPlot",
    "KernelDensityPlot",
    "DerhamOptions",
    "FieldsBackground",
    "ButcherTableau",
    "MultiGridOptions",
    "Output",
    "open_output",
    "Simulation",
]


def __getattr__(name: str):
    module_name = _LAZY_API.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value  # cache: later lookups bypass __getattr__
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_API))
