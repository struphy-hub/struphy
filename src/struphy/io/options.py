import logging
import os
import warnings
from dataclasses import InitVar, dataclass, fields
from typing import Any, Callable, Literal

from scope_profiler import ProfilingOptions

from struphy.utils.utils import (
    __class_with_params_repr_no_defaults__,
    __dataclass_repr_all_stacked__,
    __dataclass_repr_no_defaults__,
    all_class_params_are_default,
    check_option,
)

logger = logging.getLogger("struphy")


@dataclass
class OptionsBase:
    def to_dict(self) -> dict:
        """Convert dataclass instance to dictionary."""
        return {field.name: getattr(self, field.name) for field in fields(type(self)) if field.init}

    @classmethod
    def from_dict(cls, dct) -> "Any":
        """Create dataclass instance from dictionary."""
        valid_fields = {field.name for field in fields(cls) if field.init}
        return cls(**{key: value for key, value in dct.items() if key in valid_fields})

    def __repr__(self):
        return __dataclass_repr_all_stacked__(self)


@dataclass
class LiteralOptions:
    """
    (String) options for parameters in launch files, including:

    * Time stepping
    * Derham finite element spaces
    * Background/equilibrium types
    * Model types
    * Initial conditions / perturbations
    * Linear, nonlinear, explicit (Butcher) and saddle-point solvers
    * Drawing of markers, type of PIC methods
    * Noise filtering in PIC
    * Smoothing kernels for SPH methods
    * Particle binning in phase space
    """

    # time
    SplitAlgos = Literal["LieTrotter", "Strang"]

    # derham
    OptsFEECSpace = Literal["H1", "Hcurl", "Hdiv", "L2", "H1vec"]
    OptsVecSpace = Literal["Hcurl", "Hdiv", "H1vec"]
    OptsInitProjection = Literal["commuting", "L2"]
    OptsNonTrivialBoundaryCondition = Literal["free", "dirichlet"]

    # fields backgrounds
    BackgroundTypes = Literal["LogicalConst", "FluidEquilibrium"]

    # kinetic backgrounds
    VelocityCoordinates = Literal["cartesian", "vpara_mu", "vpara_vperp", "vpara_energy"]
    OptsGaussianCoordinate = Literal["cartesian", "polar", "mu", "energy"]
    KineticDimensionsToPlot = Literal["e1", "e2", "e3", "v1", "v2", "v3"]

    # models
    ModelTypes = Literal["Toy", "Kinetic", "Fluid", "Hybrid"]

    # perturbations
    NoiseDirections = Literal["e1", "e2", "e3", "e1e2", "e1e3", "e2e3", "e1e2e3"]
    # "norm" is the deprecated name of "unit"
    GivenInBasis = Literal["0", "1", "2", "3", "v", "physical", "physical_at_eta", "unit", "norm", None]

    # solvers
    OptsSymmSolver = Literal["pcg", "pcg_sr", "cg"]
    OptsGenSolver = Literal["pbicgstab", "bicgstab", "gmres"]
    OptsMassPrecond = Literal["MassMatrixPreconditioner", "PolarMassMatrixPreconditioner", None]
    OptsShearAlfvenPrecond = Literal[
        "MassMatrixPreconditioner",
        "PolarMassMatrixPreconditioner",
        "MultiGrid",
        "StiffnessPreconditioner",
        "ToroidalFourierPreconditioner",
        None,
    ]
    OptsSoundWavePrecond = Literal[
        "StiffnessPreconditioner", "MassMatrixPreconditioner", "PolarMassMatrixPreconditioner", None
    ]
    OptsMaxwellPrecond = Literal[
        "StiffnessPreconditioner", "MassMatrixPreconditioner", "PolarMassMatrixPreconditioner", None
    ]
    OptsShearAlfvenCurlCurlPrecond = Literal[
        "auto", "HiptmairXu", "MassMatrixPreconditioner", "PolarMassMatrixPreconditioner", None
    ]
    OptsPoloidalSolver = Literal["schur", "lu", "ilu"]
    OptsDiffusionPrecond = Literal[
        "auto",
        "MultiGrid",
        "StiffnessPreconditioner",
        "MassMatrixPreconditioner",
        "PolarMassMatrixPreconditioner",
        None,
    ]
    OptsCurlCurlPrecond = Literal[
        "MultiGrid",
        "HiptmairXu",
        "StiffnessPreconditioner",
        "MassMatrixPreconditioner",
        "PolarMassMatrixPreconditioner",
        None,
    ]
    OptsSaddlePointSolver = Literal["uzawa"]
    OptsDirectSolver = Literal["SparseSolver", "ScipySparse", "InexactNPInverse", "DirectNPInverse"]
    OptsNonlinearSolver = Literal["Picard", "Newton"]
    # weights of the nonlinear terms in the steps of the perturbative models: at t^n or at t^{n+1/2} (Picard)
    OptsTimeWeights = Literal["frozen", "midpoint"]
    OptsButcher = Literal["rk4", "forward_euler", "heun2", "rk2", "heun3", "3/8 rule"]

    # markers
    OptsPICSpace = Literal[
        "Particles6D", "DeltaFParticles6D", "PauliParticles6D", "Particles5D", "Particles5Dvperp", "Particles3D"
    ]
    OptsMarkerBC = Literal["periodic", "reflect", "remove", "refill"]
    OptsRecontructBC = Literal["periodic", "mirror", "fixed", "noslip"]
    OptsRefillBC = Literal["inner", "outer"]
    OptsLoading = Literal[
        "pseudo_random",
        "sobol_standard",
        "sobol_antithetic",
        "external",
        "restart",
        "tesselation",
    ]
    OptsSpatialLoading = Literal["uniform", "disc"]
    OptsMPIsort = Literal["each", "last", None]

    # filters
    OptsFilter = Literal["fourier_in_tor", "hybrid", "three_point", "fourier_mask", None]

    # sph: radial smoothing kernels in physical space (see struphy.pic.sph_radial_kernels)
    OptsKernel = Literal["gaussian", "wendland_c2", "cubic_spline"]

    # Create new Literal to determine type of binning output
    BinningQuantity = Literal[
        "density",
        "current_1",
        "current_2",
        "current_3",
        "energy_tensor_11",
        "energy_tensor_22",
        "energy_tensor_33",
        "energy_tensor_12",
        "energy_tensor_13",
        "energy_tensor_23",
        "heat_flux_1",
        "heat_flux_2",
        "heat_flux_3",
    ]


@dataclass(repr=False)
class Time(OptionsBase):
    """Set options for time stepping in parameter/launch files.

    Parameters
    ----------
    dt : float
        Time step.

    Tend : float
        End time.

    split_algo : LiteralOptions.SplitAlgos
        Splitting algorithm (the order of the propagators is defined in the model).
    """

    dt: float = 0.01
    Tend: float = 0.03
    split_algo: LiteralOptions.SplitAlgos = "LieTrotter"

    def __post_init__(self):
        check_option(self.split_algo, LiteralOptions.SplitAlgos)

    def __repr_no_defaults__(self):
        return __dataclass_repr_no_defaults__(self)

    @property
    def is_default(self):
        return all_class_params_are_default(self)


@dataclass
class BaseUnits(OptionsBase):
    """Set base units in parameter/launch files from which other units are derived. See :ref:`normalization`.

    Parameters
    ----------
    x : float
        Unit of length in meters.

    B : float
        Unit of magnetic field in Tesla.

    n : float
        Unit of particle number density in 1e20/m^3.

    kBT : float, optional
        Unit of internal energy in keV.
        Only in effect if the velocity scale is set to 'thermal'.
    """

    x: float = 1.0
    B: float = 1.0
    n: float = 1.0
    kBT: float = None

    def __repr_no_defaults__(self):
        return __dataclass_repr_no_defaults__(self)

    @property
    def is_default(self):
        return all_class_params_are_default(self)


NonTrivialBC = LiteralOptions.OptsNonTrivialBoundaryCondition


@dataclass(repr=False)
class DerhamOptions(OptionsBase):
    """Set options for the 3D discrete de Rham spaces in parameter/launch files.

    This dataclass controls spline degrees, boundary conditions and quadrature
    settings used to build the FEEC de Rham sequence. See :ref:`geomFE`.

    Parameters
    ----------
    degree : tuple[int, int, int]
        Spline degree in each logical direction ``(eta_1, eta_2, eta_3)``.

    bcs : tuple[None | tuple[NonTrivialBC, NonTrivialBC], None | tuple[NonTrivialBC, NonTrivialBC], None | tuple[NonTrivialBC, NonTrivialBC]]
        Boundary condition selector for each direction.
        Use ``None`` in a direction for periodic boundaries, or a tuple
        ``(left, right)`` with entries in ``{"free", "dirichlet"}`` for non-periodic boundaries.

    nquads : tuple[int, int, int] | None
        Number of Gauss-Legendre quadrature points per direction for cell
        integrals. If ``None``, backend defaults are used.

    nquads_proj : tuple[int, int, int] | None
        Number of Gauss-Legendre quadrature points per direction for geometric
        projector/histopolation integrals. If ``None``, backend defaults are
        used.

    polar_splines : bool
        Smoothness at a possible polar singularity at ``eta_1 = 0``.
        ``False`` gives standard tensor-product splines, ``True`` gives C1 polar
        splines.

    local_projectors : bool
        Whether to build local commuting projectors based on
        quasi-inter-/histopolation.

    polar_poloidal_solver : str
        Solver for the poloidal (eta_1-eta_2) matrices in the 2D x 1D Kronecker
        solves of the polar commuting projectors (only used with ``polar_splines=True``):
        ``"schur"`` (exact, block elimination of the pole block), ``"lu"``
        (exact, sparse LU) or ``"ilu"`` (incomplete LU as preconditioner).
    """

    degree: tuple[int, int, int] = (1, 1, 1)
    bcs: tuple[
        None | tuple[NonTrivialBC, NonTrivialBC],
        None | tuple[NonTrivialBC, NonTrivialBC],
        None | tuple[NonTrivialBC, NonTrivialBC],
    ] = (None, None, None)
    nquads: tuple[int, int, int] | None = None
    nquads_proj: tuple[int, int, int] | None = None
    polar_splines: bool = False
    local_projectors: bool = False
    polar_poloidal_solver: LiteralOptions.OptsPoloidalSolver = "schur"

    def __post_init__(self):
        check_option(self.polar_poloidal_solver, LiteralOptions.OptsPoloidalSolver)
        for bc in self.bcs:
            if bc is not None:
                assert isinstance(bc, tuple) and len(bc) == 2, (
                    "Boundary conditions must be given as a tuple (left, right) for each direction."
                )
                check_option(bc[0], LiteralOptions.OptsNonTrivialBoundaryCondition)
                check_option(bc[1], LiteralOptions.OptsNonTrivialBoundaryCondition)

    # def __str__(self):
    #     for k, v in self.__dict__.items():
    #         logger.info(f"{k + ':':<20}{v}")
    #     return ""

    def __repr_no_defaults__(self):
        return __dataclass_repr_no_defaults__(self)

    def __repr_all_stacked__(self):
        return __dataclass_repr_all_stacked__(self)

    @property
    def is_default(self):
        return all_class_params_are_default(self)


@dataclass(repr=False)
class FieldsBackground(OptionsBase):
    """Set options for static fluid backgrounds/equilibria in parameter/launch files.

    Parameters
    ----------
    type : BackgroundTypes
        Type of background.

    values : tuple[float]
        Values for LogicalConst on the unit cube.
        Can be length 1 for scalar functions; must be length 3 for vector-valued functions.

    variable : str
        Name of the method in :class:`~struphy.fields_background.base.FluidEquilibrium` that should be the background.
    """

    type: LiteralOptions.BackgroundTypes = "LogicalConst"
    values: tuple = (1.5, 0.7, 2.4)
    variable: str = None

    def __post_init__(self):
        check_option(self.type, LiteralOptions.BackgroundTypes)

    def __repr_no_defaults__(self):
        return __dataclass_repr_no_defaults__(self)

    @property
    def is_default(self):
        return all_class_params_are_default(self)


@dataclass(repr=False)
class EnvironmentOptions(OptionsBase):
    """Set environment options for launching run on current architecture
    (these options do not influence the simulation result).

    Parameters
    ----------
    path_out : str, optional
        Output folder of the simulation (default: ``"sim_1"``). A relative path is resolved against the
        current working directory when the options are created, so ``path_out`` is always absolute afterwards.
        The folder is created if it does not exist, or cleaned for a new run.

    sim_label: str | None, optional
        Label for the simulation (default=None)

    restart : bool
        Whether to restart a run (default=False).

    max_runtime : int
        Maximum run time of simulation in minutes. Will finish the time integration once this limit is reached (default=300).

    save_step : int
        When to save data output: every time step (save_step=1), every second time step (save_step=2), etc (default=1).

    save_restart : bool
        Whether to write the restart checkpoint (full marker arrays and FEEC
        restart coefficients, written once at setup and once at the end of
        the run). Restart data can dominate the run time for large particle
        counts; set to ``False`` to skip it when restart capability isn't
        needed, e.g. for pure timing/benchmark runs (default=True).

    sort_step: int, optional
        Sort markers in memory every N time steps (default=0, which means markers are sorted only at the start of simulation)

    num_clones: int, optional
        Number of domain clones (default=1)

    out_folders, sim_folder : str, optional
        Deprecated, use ``path_out``. If given, ``path_out`` is ``os.path.join(out_folders, sim_folder)``
        (with defaults the current working directory and ``"sim_1"``).
    """

    path_out: str | None = None
    sim_label: str | None = None
    restart: bool = False
    max_runtime: int = 300
    save_step: int = 1
    save_restart: bool = True
    sort_step: int = 0
    num_clones: int = 1
    # deprecated, mapped to path_out (InitVars are not fields: not stored, serialized or repr'd)
    out_folders: InitVar[str | None] = None
    sim_folder: InitVar[str | None] = None

    def __post_init__(self, out_folders: str | None, sim_folder: str | None):
        if out_folders is not None or sim_folder is not None:
            if self.path_out is not None:
                raise ValueError(
                    "EnvironmentOptions: give either path_out or the deprecated out_folders/sim_folder, not both."
                )
            warnings.warn(
                "EnvironmentOptions(out_folders=..., sim_folder=...) is deprecated, "
                "use EnvironmentOptions(path_out=os.path.join(out_folders, sim_folder)).",
                FutureWarning,  # shown by default, also when the params file is not __main__
                stacklevel=3,
            )
            self.path_out = os.path.join(
                os.getcwd() if out_folders is None else out_folders,
                "sim_1" if sim_folder is None else sim_folder,
            )
        if self.path_out is None:
            self.path_out = "sim_1"
        self.path_out = os.path.abspath(os.fspath(self.path_out))

    @classmethod
    def from_dict(cls, dct) -> "EnvironmentOptions":
        """Create the options from a dictionary; also reads the old keys ``out_folders``/``sim_folder``
        (``run_metadata.json`` of runs made before ``path_out``), without a warning."""
        dct = dict(dct)
        out_folders = dct.pop("out_folders", None)
        sim_folder = dct.pop("sim_folder", None)
        if "path_out" not in dct and (out_folders is not None or sim_folder is not None):
            dct["path_out"] = os.path.join(
                os.getcwd() if out_folders is None else out_folders,
                "sim_1" if sim_folder is None else sim_folder,
            )
        return super().from_dict(dct)

    # def __str__(self):
    #     for k, v in self.__dict__.items():
    #         logger.info(f"{k + ':':<20}{v}")
    #     return ""

    def __repr_no_defaults__(self):
        return __dataclass_repr_no_defaults__(self)

    def __repr_all_stacked__(self):
        return __dataclass_repr_all_stacked__(self)

    @property
    def is_default(self):
        return all_class_params_are_default(self)


"""Profiling options are provided directly by scope-profiler."""
