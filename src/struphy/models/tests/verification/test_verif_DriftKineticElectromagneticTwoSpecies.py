"""Verification of DriftKineticElectromagneticTwoSpecies: the inertial Alfvén wave (and, for small kappa, the
omega_H mode) of a cold ion-electron guiding-center plasma in a slab with a uniform B0 of unit magnitude.

For a wave vector k with k_par = k . b0, k_perp^2 = k^2 - k_par^2, cold species (parallel acceleration
dv/dt = E_par / epsilon_s, E_par = -i k_par phi + i omega A_par, density response n_s = k_par n0 v_s / omega), the
quasi-neutrality equation P (k_perp^2 + alpha_par k_par^2) phi = (n_i - n_e) / epsilon_i and the parallel Ampère law
k_perp^2 A_par = epsilon_i kappa_i^2 (j_i - j_e), the frequency is

.. math::

    \\omega^2 = \\frac{S\\, k_\\parallel^2}{\\varepsilon_i^2 P\\, (k_\\perp^2 + \\alpha_\\parallel k_\\parallel^2)
    (1 + \\kappa_i^2 S / k_\\perp^2)}\\,,\\qquad S = 1 + \\frac{m_i}{m_e}\\,,\\qquad P = 1 + \\frac{m_e}{m_i}\\,,

with epsilon_e = -epsilon_i / M (charge -1, M = m_i/m_e). For kappa_i -> 0 it is the omega_H mode of
DriftKineticElectrostaticTwoSpecies, for kappa_i^2 S >> k_perp^2 the shear Alfvén wave k_par v_A / sqrt(P) with the
inertial correction 1 / (1 + k_perp^2 d_e^2), d_e^2 = 1 / (kappa_i^2 S). The ions and electrons are loaded with the
same seed (identical positions, so the charge noise cancels), the ion density is perturbed. The standard
quasi-neutrality operator (alpha_par = 0) is singular for k_perp = 0: with B0 along a periodic grid direction, the
modes with kx = 0 are such modes, hence the tilted B0 in that case.

Run it on several processes with::

    mpirun -n 4 python -m pytest -p no:xdist --with-mpi src/struphy/models/tests/verification/test_verif_DriftKineticElectromagneticTwoSpecies.py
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


def _omega(kappa, alpha_par, bx=0.0):
    """Frequency of the mode cos(kx x + kz z), kx = 2 pi / LX, kz = 2 pi / LZ, for B0 = (bx, 0, sqrt(1 - bx^2))."""
    kx, kz = 2 * np.pi / LX, 2 * np.pi / LZ
    k_par = bx * kx + np.sqrt(1.0 - bx**2) * kz
    k_perp2 = kx**2 + kz**2 - k_par**2
    s, pol = 1.0 + MASS_RATIO, 1.0 + 1.0 / MASS_RATIO
    return (
        s * k_par**2 / (EPSILON**2 * pol * (k_perp2 + alpha_par * k_par**2) * (1.0 + kappa**2 * s / k_perp2))
    ) ** 0.5


def _signal(kappa, alpha_par, bx, dt, n_steps, time_stepping="rk4"):
    """Time series of en_phi and en_A (normalized) and the relative change of the total energy."""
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

    model = models.DriftKineticElectromagneticTwoSpecies(
        epsilon=EPSILON,
        kappa=kappa,
        mass_number=1.0,
        mass_number_e=1.0 / MASS_RATIO,
        epsilon_e=-EPSILON / MASS_RATIO,
        time_stepping=time_stepping,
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
    sp = SolverParameters(tol=1e-12, maxiter=3000)
    if time_stepping == "rk4":
        props.pullback.options = props.pullback.Options(
            alpha_par=alpha_par, poisson_solver_params=sp, ampere_solver_params=sp, mass_solver_params=sp
        )
    else:
        props.parallel.options = props.parallel.Options(
            alpha_par=alpha_par,
            solver_params=SolverParameters(tol=1e-10, maxiter=1000),
            poisson_solver_params=sp,
            mass_solver_params=sp,
        )
    names = list(vars(props))
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0x=bx, B0z=np.sqrt(1.0 - bx**2)),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()

    def total_energy():
        energy = model._compute_en_phi() + model._compute_en_A()
        for species, factor in ((model.kinetic_ions, 1.0), (model.kinetic_electrons, 1.0 / MASS_RATIO)):
            particles = species.var.particles
            markers = particles.markers[:, particles.valid_mks]
            local = factor * 0.5 * np.sum(markers[particles.index["weights"]] * markers[3] ** 2)
            comm = particles.mpi_comm
            if comm is not None and comm.Get_size() > 1:
                local = comm.allreduce(local)
            energy += local
        return energy

    energy_0 = total_energy()
    en_phi, en_a = [model._compute_en_phi()], [model._compute_en_A()]
    for _ in range(n_steps):
        # Lie-Trotter splitting in the splitting order (a single propagator for rk4)
        for name in names:
            getattr(props, name)(dt)
        en_phi.append(model._compute_en_phi())
        en_a.append(model._compute_en_A())
    t = dt * np.arange(n_steps + 1)
    return t, np.array(en_phi), np.array(en_a), total_energy() / energy_0 - 1.0


@pytest.mark.parametrize(
    "time_stepping, kappa, alpha_par, bx, dt, n_steps",
    [
        # nearly electrostatic: the (regularized) omega_H mode, omega = 2.42
        ("rk4", 0.1, 1.0, 0.0, 0.02, 200),
        ("split", 0.1, 1.0, 0.0, 0.02, 200),
        # inertial Alfven wave, omega = 0.488 (the regularization changes it by 3 %)
        ("rk4", 6.0, 1.0, 0.0, 0.05, 300),
        ("split", 6.0, 1.0, 0.0, 0.05, 300),
        # standard quasi-neutrality operator, B0 tilted against the grid (no k_perp = 0 mode), omega = 1.06; rk4 is
        # unstable for dt = 0.1 here (grid-scale omega_H modes), the implicit parallel step of split is not
        ("rk4", 6.0, 0.0, 0.3, 0.05, 300),
        ("split", 6.0, 0.0, 0.3, 0.2, 75),
    ],
)
def test_inertial_alfven_wave(time_stepping, kappa, alpha_par, bx, dt, n_steps):
    """The frequency of the potentials (en_phi, en_A ~ cos^2(omega t)) matches the dispersion relation to 2 %; the
    explicit RK4 step with pullback conserves the total energy up to 2 %, the split scheme (energy-conserving
    implicit parallel step) up to 0.1 % (the quasi-neutrality solve at the new positions)."""
    omega = _omega(kappa, alpha_par, bx)
    t, en_phi, en_a, energy_change = _signal(kappa, alpha_par, bx, dt, n_steps, time_stepping)
    omega_phi = _fit(t, en_phi / en_phi[0], (2 * omega,))[0] / 2
    assert abs(omega_phi / omega - 1.0) < 0.02, (omega_phi, omega)
    if kappa > 1.0:
        # the magnetic energy oscillates with the same frequency
        omega_a = _fit(t, en_a / en_a.max(), (2 * omega,))[0] / 2
        assert abs(omega_a / omega - 1.0) < 0.02, (omega_a, omega)
    assert abs(energy_change) < (2e-2 if time_stepping == "rk4" else 1e-3), energy_change


def test_split_initial_ampere():
    """time_stepping="split" starting from an electron parallel flow (warm electrons, control variate): the setup
    solves the parallel Ampère law for the initial a_par. Without it (a_par = 0 with an initial current) the implicit
    mid-point step, which enforces Ampère's law at the mid-point, leaves an undamped period-2 oscillation of the
    residual, a^{n+1} - a_* = -(a^n - a_*), as large as the wave itself."""
    from struphy.models.tests.verification.dk_electron_utils import UniformPlasma, run_uniform_mode

    plasma = UniformPlasma(mass_ratio=200.0, beta=0.01)
    t, amps, model = run_uniform_mode(
        "potentials", plasma, 0.3, 0.3 / plasma.v_alfven, dt=0.25, n_steps=6, ppc=20, variant="split", init="u_e"
    )
    scale = np.max(np.abs(amps))
    # no constant offset of a_par from the net (noise) current (S is singular on the constants; without the
    # compatible right-hand side the constant was ~1e13 times the wave); the steps leave the gauge free: ~1e-5 drift
    a = model.em_fields.a_par.spline.vector.toarray()
    assert abs(np.mean(a)) < 1e-3 * np.max(np.abs(a)), (np.mean(a), np.max(np.abs(a)))
    # the initial A_par carries the initial current
    assert abs(amps[0]) > 0.5 * scale, amps
    # no period-2 component: |a^n - (a^{n-1} + a^{n+1})/2| is only the curvature of the wave, (omega dt)^2/2 ~ 3e-3
    alternating = np.abs(amps[1:-1] - 0.5 * (amps[:-2] + amps[2:]))
    assert np.max(alternating) < 0.02 * scale, alternating / scale


def test_split_grid_aligned_b0_keeps_a_par():
    """With b0 along a logical axis (several elements along it), every a_par constant across b0 is in the kernel of
    the parallel Ampère operator: the initial Ampère solve is skipped (with a warning) and the given a_par (zero) is
    kept, instead of dividing the k_perp = 0 noise current by the stabilization of the singular operator."""
    t, en_phi, en_a, energy_change = _signal(6.0, 1.0, 0.0, 0.05, 2, "split")
    # _signal sets no initial a_par: the kept a_par is zero
    assert en_a[0] == 0.0, en_a
    assert np.all(np.isfinite(en_phi)) and np.all(np.isfinite(en_a)), (en_phi, en_a)


def _filtered_run(family, variant, dt, n_steps):
    """Warm electrons with the control variate in the box where the delta-f weights of the electrons are most
    unstable at alpha_par = 0 (mass ratio 200, beta = 0.04, k_perp rho_i = 0.1, 20 markers per cell), with the field
    filter (k_perp rho_i >= 0.05, |n| <= 5). Returns the field rms per step, the wave mode (1, 0, -1) and the largest
    nearly field-aligned mode (0, 0, +-1)."""
    from struphy.models.tests.verification.dk_electron_utils import UniformPlasma, mode_amplitude, run_uniform_mode

    plasma = UniformPlasma(mass_ratio=200.0, beta=0.04)
    pts = (np.arange(32) + 0.5) / 32
    rms, aligned = [], []

    def callback(model, step):
        field = model.em_fields.a_par if family == "potentials" else model.em_fields.b_field
        comp = None if family == "potentials" else 1
        vals = np.asarray(field.spline(pts, np.array([0.5]), pts, squeeze_out=False))
        vals = vals if comp is None else vals[comp]
        rms.append(float(np.sqrt(np.mean(vals**2))))
        aligned.append(max(abs(mode_amplitude(field.spline, 0, n, comp=comp)) for n in (1, -1)))

    t, amps, _ = run_uniform_mode(
        family,
        plasma,
        0.1,
        0.1 / plasma.v_alfven,
        dt=dt,
        n_steps=n_steps,
        ppc=20,
        variant=variant,
        init="u_e" if family == "potentials" else "b_y",
        amp=1e-3,
        filter_k_perp_min=0.05,
        callback=callback,
    )
    return np.array(rms), np.abs(amps), np.array(aligned)


@pytest.mark.parametrize("variant, dt, n_steps", [("split", 0.25, 20), ("rk4", 0.0125, 50)])
def test_field_filter_delta_f(variant, dt, n_steps):
    """With the control variate at alpha_par = 0, the electron delta-f weights grow, driven by noise, in the nearly
    field-aligned box modes (field operators ~ k_perp^2): without filter the field rms grows by x128 in 20 split
    steps (the rk4 run blows up). With the field filter (FilterParameters(use_filter="fourier_mask") of
    field_aligned_mask) the run is stable, the field-aligned modes stay out, and the wave decays."""
    rms, amps, aligned = _filtered_run("potentials", variant, dt, n_steps)
    assert np.all(np.isfinite(rms)) and rms[-1] < 2.0 * rms[0], rms
    assert np.max(aligned) < 1e-10 * np.max(amps), (aligned, amps)
    assert amps[-1] < 1.2 * amps[1], amps
