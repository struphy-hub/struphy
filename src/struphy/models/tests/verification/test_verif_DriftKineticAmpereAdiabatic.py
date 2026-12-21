"""Verification of DriftKineticAmpereAdiabatic (the electrostatic field formulation, Ampère's law in weak gradient
form, with the implicit coupling step of DriftKineticMaxwellCoupling): the slab ion-temperature-gradient (ITG) mode
against the global linear eigenvalue problem of the quasi-neutral model (``dk_slab_itg_utils``), the same set-up as
test_verif_DriftKineticElectrostaticAdiabatic.py.

For alpha_par = 0 the field formulation is equivalent to quasi-neutrality; the regularization alpha_par k_par^2
next to k_perp^2 changes the ITG by (k_par/k_perp)^2 ~ 4e-5 only.

Run it with::

    mpirun -n 2 pytest -p no:xdist --with-mpi src/struphy/models/tests/verification/test_verif_DriftKineticAmpereAdiabatic.py
"""

import logging

import pytest

from struphy import set_logging_level

set_logging_level(logging.WARNING)


@pytest.mark.parametrize("alpha_par", [0.0, 1.0])
def test_slab_itg(alpha_par):
    """Growth rate of the slab ITG within 20 % of the eigenvalue problem, frequency within 30 %, with the E x B
    background moment from the analytical f0 (exb_weights="control_variate"), for the standard field formulation
    (alpha_par = 0, S-dae) and the regularized one (alpha_par = 1, R-cn). Measured on 2 ranks (alpha_par = 0):
    gamma -12 %, omega -19 %; the frequency offset of about -20 % is the same as in
    test_verif_DriftKineticElectrostaticAdiabatic.py (open)."""
    from struphy import models
    from struphy.linear_algebra.solver import SolverParameters
    from struphy.models.tests.verification.dk_slab_itg_utils import fit_growth, run_slab_itg

    model = models.DriftKineticAmpereAdiabatic(epsilon=1.0, kappa=1.0)
    model.em_fields.phi.save_data = False
    props = model.propagators
    for push in [n for n in vars(props) if n.startswith("push_")]:
        getattr(props, push).options = getattr(props, push).Options(algo="explicit")
    props.coupling.options = props.coupling.Options(
        lam=0.0,
        alpha_par=alpha_par,
        algo="implicit",
        matrix_free=True,
        exb_weights="control_variate",
        solver="fgmres",
        solver_params=SolverParameters(tol=1e-10, maxiter=3000),
    )

    t, amp, omega_ref = run_slab_itg(model, dt=5.0, n_steps=240)
    omega = fit_growth(t, amp, (400.0, 1200.0))
    from maybempi import MPI

    if MPI.COMM_WORLD.Get_rank() == 0:
        print(
            f"\nslab ITG: omega = {omega.real:.4e} + {omega.imag:.4e} i, reference {omega_ref.real:.4e} + "
            f"{omega_ref.imag:.4e} i (omega_r {omega.real / omega_ref.real - 1:+.1%}, gamma "
            f"{omega.imag / omega_ref.imag - 1:+.1%})"
        )
    assert abs(omega.imag / omega_ref.imag - 1.0) < 0.20, (omega, omega_ref)
    assert abs(omega.real / omega_ref.real - 1.0) < 0.30, (omega, omega_ref)
