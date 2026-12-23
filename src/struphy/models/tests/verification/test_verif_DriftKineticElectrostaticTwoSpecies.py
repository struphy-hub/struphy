"""Verification of DriftKineticElectrostaticTwoSpecies: the omega_H mode of a cold ion-electron guiding-center plasma
in a slab with uniform B0 = e_z, with the regularized quasi-neutrality operator.

For k = (kx, 0, kz), cold species (parallel acceleration dv/dt = E_par / epsilon_s, density response
n_s = kz^2 phi / (epsilon_s omega^2)) and the quasi-neutrality equation
P (kx^2 + alpha_par kz^2) phi = (n_i - n_e) / epsilon_i with P = 1 + m_e/m_i, the frequency is

.. math::

    \\omega^2 = \\frac{k_z^2\\, (1 + M)}{\\varepsilon_i^2\\, P\\, (k_x^2 + \\alpha_\\parallel k_z^2)}\\,,\\qquad
    M = \\frac{m_i}{m_e}\\,,

with epsilon_e = -epsilon_i / M (charge -1). For alpha_par = 0 this is the omega_H mode
omega_LH kz / kx, unbounded for kx -> 0; the regularization bounds it by its value at kx = 0. The ions and electrons are
loaded with the same seed (identical positions, so the charge noise cancels), the ion density is perturbed.

Run it on several processes with::

    mpirun -n 4 pytest -p no:xdist --with-mpi src/struphy/models/tests/verification/test_verif_DriftKineticElectrostaticTwoSpecies.py
"""

import logging

import numpy as np
import pytest

from struphy import set_logging_level
from struphy.models.tests.verification.test_verif_DriftKineticMaxwell import _fit

set_logging_level(logging.WARNING)

EPSILON = 0.5
MASS_RATIO = 25.0
LX, LZ = 1.0, 4.0
VTH = 1e-6  # cold
AMP = 1e-2


def _omega(alpha_par, mass_ratio=MASS_RATIO):
    kx, kz = 2 * np.pi / LX, 2 * np.pi / LZ
    pol = 1.0 + 1.0 / mass_ratio
    return (kz**2 * (1.0 + mass_ratio) / (EPSILON**2 * pol * (kx**2 + alpha_par * kz**2))) ** 0.5


def _phi_signal(alpha_par, dt, n_steps, mass_ratio=MASS_RATIO, time_stepping="frozen"):
    """Time series of en_phi / en_phi(0) with the time discretization ``time_stepping`` of the model."""
    from struphy import (
        DerhamOptions,
        LoadingParameters,
        Simulation,
        domains,
        equils,
        grids,
        maxwellians,
        models,
        perturbations,
    )
    from struphy.linear_algebra.solver import SolverParameters

    model = models.DriftKineticElectrostaticTwoSpecies(
        epsilon=EPSILON,
        mass_number=1.0,
        mass_number_e=1.0 / mass_ratio,
        epsilon_e=-EPSILON / mass_ratio,
        time_stepping=time_stepping,
    )
    cold = dict(vth_para=(VTH, None), vth_perp=(VTH, None), B0=1.0)
    for species in (model.kinetic_ions, model.kinetic_electrons):
        # the same seed: identical marker positions, the charge noise cancels
        species.set_markers(loading_params=LoadingParameters(ppc=50, seed=1234, moments=(0.0, 0.0, VTH, VTH), B0=1.0))
        species.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
    model.kinetic_ions.var.add_initial_condition(
        maxwellians.GyroMaxwellian2D(
            n=(1.0, perturbations.ModesCos(ls=(1,), ns=(1,), amps=(AMP,))),
            **cold,
        )
    )
    model.kinetic_electrons.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
    props = model.propagators
    sp = SolverParameters(tol=1e-12, maxiter=3000)
    if time_stepping == "frozen":
        props.gc_poisson.options = props.gc_poisson.Options(which_geometry=None, alpha_par=alpha_par, solver_params=sp)
        pushers = ("push_bxe", "push_bxe_e", "push_parallel", "push_parallel_e")
    elif time_stepping == "split":
        props.parallel.options = props.parallel.Options(alpha_par=alpha_par, solver_params=sp, poisson_solver_params=sp)
        pushers = ("push_bxe", "push_bxe_e")
    else:
        props.rk4.options = props.rk4.Options(alpha_par=alpha_par, poisson_solver_params=sp)
        pushers = ()
    for push in pushers:
        getattr(props, push).options = getattr(props, push).Options(algo="explicit", evaluate_e_field=True)
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0z=1.0),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()

    en_0 = model._compute_en_phi()
    signal = [1.0]
    for _ in range(n_steps):
        for name in list(vars(props)):  # splitting order of the model
            getattr(props, name)(dt)
        signal.append(model._compute_en_phi() / en_0)
    return dt * np.arange(n_steps + 1), np.array(signal)


@pytest.mark.parametrize(
    "alpha_par, mass_ratio, n_steps",
    # mass ratio 4: polarization factor P = 1.25 (an 11 % change of omega), longer run for the lower frequency
    [(4.0, MASS_RATIO, 300), (16.0, MASS_RATIO, 300), (4.0, 4.0, 600)],
)
def test_omega_h_mode(alpha_par, mass_ratio, n_steps):
    """The frequency of the potential (en_phi ~ cos^2(omega t)) matches the regularized omega_H mode to 3 %.

    The explicit pushers (Lie splitting with the quasi-neutrality solve, potential frozen in each push) are stable
    only for dt times the largest frequency of the system small enough. That is the omega_H mode at the smallest
    kx on the grid (here kx = 0): omega^2 = (1 + M) / (epsilon_i^2 P alpha_par), i.e. 10 for alpha_par = 1 and
    unbounded for alpha_par = 0. With dt = 0.02 the runs with alpha_par = 1 and 0 grow from the noise in these modes;
    alpha_par = 4 and 16 are stable."""
    omega = _omega(alpha_par, mass_ratio)
    t, s = _phi_signal(alpha_par, dt=0.02, n_steps=n_steps, mass_ratio=mass_ratio)
    # en_phi ~ cos^2(omega t) = (1 + cos(2 omega t)) / 2
    omegas = _fit(t, s, (2 * omega,)) / 2
    assert abs(omegas[0] / omega - 1.0) < 0.03, (omegas, omega)


@pytest.mark.parametrize("time_stepping", ["split", "rk4"])
def test_omega_h_mode_time_stepping(time_stepping):
    """The same mode (alpha_par = 4, mass ratio 25) with the other time discretizations of the model: the implicit
    parallel step (``"split"``, implicit mid-point) and explicit RK4 with the quasi-neutrality solved at every stage
    (``"rk4"``) give the frequency to 3 %."""
    omega = _omega(4.0)
    t, s = _phi_signal(4.0, dt=0.02, n_steps=300, time_stepping=time_stepping)
    omegas = _fit(t, s, (2 * omega,)) / 2
    assert abs(omegas[0] / omega - 1.0) < 0.03, (omegas, omega)


def test_landau_damped_omega_h_warm_electrons():
    """The omega_H mode with warm electrons (mass ratio 200, T_e = T_i, mu = 0, k_perp rho_i = 0.5,
    k_par rho_i = 0.04, zeta_e = 2: electron Landau damping gamma/omega = -0.12), parallel polarization
    alpha_par = 16 (the explicit pushers are stable at dt = 0.02), control variate, b0 tilted by 10 degrees against the
    grid, initial electron density perturbation. Frequency and damping of the mode amplitude of phi against the root of
    the exact dispersion relation (dk_electron_utils.UniformPlasma.d_electrostatic).

    The damping is limited by the marker noise, which adds damping: with 7700 markers per species (16 x 16 cells,
    30 per cell) gamma is 1.5 times the exact value and omega 3 % low, with 4 times more markers 1.3 times and 1.7 % low
    (independent of dt and of the fit window). The test therefore checks omega to 6 % and gamma to the noise level."""
    from struphy.models.tests.verification.dk_electron_utils import UniformPlasma, fit_modes, run_uniform_mode

    plasma = UniformPlasma(mass_ratio=200.0, beta=0.01, alpha_par=16.0)
    k_perp, k_par = 0.5, 0.04
    omega = plasma.root("electrostatic", 40 * k_par - 2j * k_par, k_perp, k_par)
    t, amps, _ = run_uniform_mode(
        "electrostatic",
        plasma,
        k_perp,
        k_par,
        dt=0.02,
        n_steps=400,
        ppc=30,
        init="density",
        perturbed="electrons",
        amp=1e-3,
        variant="frozen",
    )
    signal = amps.real if np.std(amps.real) >= np.std(amps.imag) else amps.imag
    fit = fit_modes(t, signal, [omega])[0]
    assert abs(fit.real / omega.real - 1.0) < 0.06, (fit, omega)
    assert 0.8 < fit.imag / omega.imag < 2.2, (fit, omega)
