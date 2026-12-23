"""Verification of DriftKineticElectrostaticAdiabatic: the slab ion-temperature-gradient (ITG) mode against the global
linear eigenvalue problem of the model (``dk_slab_itg_utils``), for the time stepping schemes "frozen" (explicit
pushers, potential frozen between quasi-neutrality solves) and "split" (implicit parallel step coupled to
quasi-neutrality).

Slab with walls at Lx = 14.4 rho_i, B0 = e_z, tanh profiles with L_n = 18 rho_i and eta = 5 at the centre (width
1.45 rho_i), the mode k_y rho_i = 0.68, k_par rho_i = 4.2e-3: reference omega = -2.45e-3 + 4.07e-3 i Omega_ci. The
run starts from a small eigenmode seed (1e-5: the linear phase must be visible; a seed of 1e-2 starts this mode at
nonlinear saturation) and fits ln|phi| and the phase of the projection on the eigenfunction over t = 400 ... 1200.

Run it with::

    mpirun -n 2 pytest -p no:xdist --with-mpi src/struphy/models/tests/verification/test_verif_DriftKineticElectrostaticAdiabatic.py
"""

import logging

import pytest

from struphy import set_logging_level

set_logging_level(logging.WARNING)


@pytest.mark.parametrize("time_stepping", ["frozen", "split"])
def test_slab_itg(time_stepping):
    """Growth rate and frequency of the slab ITG within 10 % and 15 % of the eigenvalue problem (2 ranks, 400
    markers per cell, measured: frozen gamma +2.0 %, omega -7.5 %; split gamma +4.5 %, omega -1.1 %).

    400 markers per cell: with 100, a nearly undamped drift wave of the electron direction (reference
    +2.21e-2 - 2.2e-5 i) grows from the marker noise at about 3-6e-3 in both schemes (not with
    DriftKineticAmpereAdiabatic) and spoils the fit (frozen omega -45 %); its growth decreases with the number of
    markers."""
    from maybempi import MPI

    from struphy import models
    from struphy.linear_algebra.solver import SolverParameters
    from struphy.models.tests.verification.dk_slab_itg_utils import fit_growth, run_slab_itg

    model = models.DriftKineticElectrostaticAdiabatic(epsilon=1.0, time_stepping=time_stepping)
    model.em_fields.phi.save_data = False
    props = model.propagators
    sp = SolverParameters(tol=1e-10, maxiter=3000)
    for push in [n for n in vars(props) if n.startswith("push_")]:
        getattr(props, push).options = getattr(props, push).Options(algo="explicit", evaluate_e_field=True)
    if time_stepping == "frozen":
        props.gc_poisson.options = props.gc_poisson.Options(which_geometry=None, solver_params=sp)
    else:
        props.parallel.options = props.parallel.Options(solver_params=sp, poisson_solver_params=sp)

    t, amp, omega_ref = run_slab_itg(model, dt=5.0, n_steps=240, ppc=400)
    omega = fit_growth(t, amp, (400.0, 1200.0))
    if MPI.COMM_WORLD.Get_rank() == 0:
        print(
            f"\nslab ITG: omega = {omega.real:.4e} + {omega.imag:.4e} i, reference {omega_ref.real:.4e} + "
            f"{omega_ref.imag:.4e} i (omega_r {omega.real / omega_ref.real - 1:+.1%}, gamma "
            f"{omega.imag / omega_ref.imag - 1:+.1%})"
        )
    assert abs(omega.imag / omega_ref.imag - 1.0) < 0.10, (omega, omega_ref)
    assert abs(omega.real / omega_ref.real - 1.0) < 0.15, (omega, omega_ref)
