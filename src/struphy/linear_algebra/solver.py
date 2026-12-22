from dataclasses import dataclass

from struphy.io.options import LiteralOptions


@dataclass
class SolverParameters:
    """Parameters for psydac solvers.

    Solver iterations are logged at level DEBUG (struphy logger: per-step statistics of the propagators;
    feectools logger: residuals of every iteration); a solve that does not converge logs a WARNING.
    """

    tol: float = 1e-8
    maxiter: int = 3000
    recycle: bool = True


@dataclass
class DiscreteGradientSolverParameters:
    """Parameters for discrete gradient solvers."""

    relaxation_factor: float = 0.5
    tol: float = 1e-7
    tol_energy: float = 1e-13
    maxiter: int = 100


@dataclass
class NonlinearSolverParameters:
    """Parameters for psydac solvers."""

    tol: float = 1e-8
    maxiter: int = 100
    type: LiteralOptions.OptsNonlinearSolver = "Picard"
    linearize: bool = False
