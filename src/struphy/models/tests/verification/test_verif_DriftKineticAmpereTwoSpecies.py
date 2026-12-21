"""Verification of DriftKineticAmpereTwoSpecies (and with it the electrostatic version of
DriftKineticMaxwellCoupling): the omega_H mode of a cold ion-electron guiding-center plasma in a slab with uniform
B0 = e_z, the setup of test_verif_DriftKineticElectrostaticTwoSpecies.py in the field formulation (Ampère's law in
weak gradient form).

For k = (kx, 0, kz) and cold species the frequency is

.. math::

    \\omega^2 = \\frac{k_z^2\\, (1 + M)}{\\varepsilon_i^2\\, P\\, (k_x^2 + \\alpha_\\parallel k_z^2)}\\,,\\qquad
    M = \\frac{m_i}{m_e}\\,,\\quad P = 1 + \\frac{1}{M}\\,,

for alpha_par = 0 the omega_H mode omega_LH kz / kx, which the quasi-neutrality formulation with explicit pushers
cannot step at dt = 0.02 (the k_perp = 0 modes are unbounded); the implicit coupling step is stable for any dt.
For alpha_par = 0 the quasi-neutrality operator is singular for the k_perp = 0 modes, so the marker noise in these
modes is removed with the field filter (fourier_mask, k_perp_min = 1 < kx = 2 pi), also in the initial
quasi-neutrality solve (without it, the initial solve stalls, and on several processes breaks down with NaN).

Run it on several processes with::

    mpirun -n 4 pytest -p no:xdist --with-mpi src/struphy/models/tests/verification/test_verif_DriftKineticAmpereTwoSpecies.py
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


def _omega(alpha_par):
    kx, kz = 2 * np.pi / LX, 2 * np.pi / LZ
    pol = 1.0 + 1.0 / MASS_RATIO
    return (kz**2 * (1.0 + MASS_RATIO) / (EPSILON**2 * pol * (kx**2 + alpha_par * kz**2))) ** 0.5


def _field_energy_signal(alpha_par, algo, dt, n_steps):
    """Time series of en_E / en_E(0) (all propagators, Lie-Trotter in the splitting order of the model)."""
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
    from struphy.pic.accumulation.filter import FilterParameters

    model = models.DriftKineticAmpereTwoSpecies(
        epsilon=EPSILON,
        kappa=1.0,
        mass_number=1.0,
        mass_number_e=1.0 / MASS_RATIO,
        epsilon_e=-EPSILON / MASS_RATIO,
        kappa_e=MASS_RATIO**0.5,
    )
    cold = dict(vth_para=(VTH, None), vth_perp=(VTH, None), B0=1.0)
    for species in (model.kinetic_ions, model.kinetic_electrons):
        # the same seed: identical marker positions, the charge noise cancels
        species.set_markers(loading_params=LoadingParameters(ppc=50, seed=1234, moments=(0.0, 0.0, VTH, VTH), B0=1.0))
        species.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
    model.kinetic_ions.var.add_initial_condition(
        maxwellians.GyroMaxwellian2D(n=(1.0, perturbations.ModesCos(ls=(1,), ns=(1,), amps=(AMP,))), **cold)
    )
    model.kinetic_electrons.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(1.0, None), **cold))
    props = model.propagators
    # alpha_par = 0: remove the k_perp = 0 modes (singular quasi-neutrality operator, see the module docstring)
    filter_params = FilterParameters(use_filter="fourier_mask", k_perp_min=1.0) if alpha_par == 0.0 else None
    props.coupling.options = props.coupling.Options(
        lam=0.0,
        alpha_par=alpha_par,
        algo=algo,
        matrix_free=True,
        solver_params=SolverParameters(tol=1e-12, maxiter=3000),
        filter_params=filter_params,
    )
    for push in ("push_bxe", "push_bxe_e", "push_parallel", "push_parallel_e"):
        getattr(props, push).options = getattr(props, push).Options(algo="explicit")
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0z=1.0),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()

    coupling = props.coupling
    coupling.prepare_time_step(dt)
    en_0 = coupling.energies()[0]
    signal = [1.0]
    for _ in range(n_steps):
        for name in list(vars(props)):  # splitting order of the model
            getattr(props, name)(dt)
        signal.append(coupling.energies()[0] / en_0)
    return dt * np.arange(n_steps + 1), np.array(signal)


@pytest.mark.parametrize("alpha_par, algo", [(4.0, "implicit"), (0.0, "implicit"), (4.0, "explicit")])
def test_omega_h_mode(alpha_par, algo):
    """The frequency of the field energy (en_E ~ cos^2(omega t)) matches the omega_H mode to 2 %, with the
    Crank-Nicolson coupling (also for alpha_par = 0, the standard model) and the explicit Stoermer-Verlet coupling
    (alpha_par = 4, omega_max = 2.4: stable at dt = 0.02); measured -0.7 %, +0.6 %, -0.7 %."""
    omega = _omega(alpha_par)
    t, s = _field_energy_signal(alpha_par, algo, dt=0.02, n_steps=300)
    omegas = _fit(t, s, (2 * omega,)) / 2
    assert abs(omegas[0] / omega - 1.0) < 0.02, (omegas, omega)
