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


def _phi_signal(alpha_par, dt, n_steps, mass_ratio=MASS_RATIO):
    """Time series of en_phi / en_phi(0) and of the total energy."""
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
        epsilon=EPSILON, mass_number=1.0, mass_number_e=1.0 / mass_ratio, epsilon_e=-EPSILON / mass_ratio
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
    prop = model.propagators.gc_poisson
    prop.options = prop.Options(
        which_geometry=None, alpha_par=alpha_par, solver_params=SolverParameters(tol=1e-12, maxiter=3000)
    )
    for push in ("push_bxe", "push_bxe_e", "push_parallel", "push_parallel_e"):
        getattr(model.propagators, push).options = getattr(model.propagators, push).Options(
            algo="explicit", evaluate_e_field=True
        )
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0z=1.0),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()

    props = model.propagators
    en_0 = model._compute_en_phi()
    signal = [1.0]
    for _ in range(n_steps):
        for name in props.splitting_order:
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
