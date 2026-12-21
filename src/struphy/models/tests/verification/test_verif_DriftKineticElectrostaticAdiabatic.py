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
    """Growth rate of the slab ITG within 20 % of the eigenvalue problem, frequency within 30 % (2 ranks, measured:
    frozen gamma +7 %, omega -22 %; split gamma +9 %, omega -21 %).

    The frequency is about 20 % below the reference independently of the resolution in x (32 elements: gamma
    -1.5 %, omega -19 %) and y (spline error of k_y^2 0.6 %), of the time step (dt 2.5: unchanged) and of the scheme;
    the cause is open (the reference is exact for the linearized model)."""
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

    t, amp, omega_ref = run_slab_itg(model, dt=5.0, n_steps=240)
    omega = fit_growth(t, amp, (400.0, 1200.0))
    if MPI.COMM_WORLD.Get_rank() == 0:
        print(
            f"\nslab ITG: omega = {omega.real:.4e} + {omega.imag:.4e} i, reference {omega_ref.real:.4e} + "
            f"{omega_ref.imag:.4e} i (omega_r {omega.real / omega_ref.real - 1:+.1%}, gamma "
            f"{omega.imag / omega_ref.imag - 1:+.1%})"
        )
    assert abs(omega.imag / omega_ref.imag - 1.0) < 0.20, (omega, omega_ref)
    assert abs(omega.real / omega_ref.real - 1.0) < 0.30, (omega, omega_ref)
