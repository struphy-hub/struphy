"""Verification of DriftKineticMaxwellTwoSpecies: the shear (inertial) Alfvén wave of a cold ion-electron
guiding-center plasma in a slab with uniform B0 = e_z, against the roots of the dispersion relation

.. math::

    \\omega^2 (\\lambda^2 \\mathbf E + \\chi \\mathbf E_\\perp + \\chi \\alpha_\\parallel E_z \\mathbf e_z)
    = c_1 (k^2 \\mathbf E - \\mathbf k\\, \\mathbf k \\cdot \\mathbf E)
    + P E_z \\mathbf e_z - \\mathrm i \\omega H\\, \\mathbf E \\times \\mathbf e_z\\,,

with the sums over the species :math:`\\chi = \\sum_s (\\varepsilon_s \\kappa_s)^2`, :math:`P = \\sum_s c_{2,s}
c_{3,s} n_0` (parallel response, dominated by the electrons) and :math:`H = \\sum_s c_{2,s} n_0`, which vanishes for
the quasi-neutral plasma (:math:`c_{2,s} \\propto q_s n_s`): the E x B currents of ions and electrons cancel. The
electron parameters are those of a mass ratio :math:`M`: :math:`\\varepsilon_e = -\\varepsilon_i/M`,
:math:`\\kappa_e = \\sqrt M \\kappa_i`, so :math:`c_{2,e} = -c_{2,i}`, :math:`c_{3,e} = -M c_{3,i}`,
:math:`\\chi_e = \\chi_i/M`, and :math:`P = (1 + M)\\, c_{2,i} c_{3,i}`. The ions alone would give
:math:`P = c_{2,i} c_{3,i}`, :math:`H = c_{2,i}` and the shear frequency 0.264 instead of 0.503 here.

Run it on several processes with::

    mpirun -n 4 pytest -p no:xdist --with-mpi src/struphy/models/tests/verification/test_verif_DriftKineticMaxwellTwoSpecies.py
"""

import logging

import numpy as np
import pytest

from struphy import set_logging_level
from struphy.models.tests.verification.test_verif_DriftKineticMaxwell import _fit

set_logging_level(logging.WARNING)

# ion parameters (thermal normalization of the model): chi_i = (EPSILON KAPPA)^2 = 9, c2_i = 18, c3_i = 2
EPSILON, LAM, KAPPA = 0.5, 2.0, 6.0
MASS_RATIO = 25.0
LX, LZ = 1.0, 4.0
VTH = 1e-6  # cold


def _coefficients(with_electrons=True):
    """chi, P and H of the cold two-species slab (or of the ions alone)."""
    c2_i, c3_i, chi_i = KAPPA**2 * EPSILON, 1.0 / EPSILON, (EPSILON * KAPPA) ** 2
    if not with_electrons:
        return chi_i, c2_i * c3_i, c2_i
    eps_e, kappa_e = -EPSILON / MASS_RATIO, KAPPA * MASS_RATIO**0.5
    c2_e, c3_e, chi_e = kappa_e**2 * eps_e, 1.0 / eps_e, (eps_e * kappa_e) ** 2
    return chi_i + chi_e, c2_i * c3_i + c2_e * c3_e, c2_i + c2_e


def _dispersion_roots(alpha_par=0.0, with_electrons=True):
    """Positive real roots omega of the determinant of the cold-slab dispersion matrix for lam = 0 (polynomial of
    degree 6, interpolated exactly from 7 values)."""
    c1 = 1.0
    chi, P, H = _coefficients(with_electrons)
    k = np.array([2 * np.pi / LX, 0.0, 2 * np.pi / LZ])
    proj_pol = np.diag([1.0, 1.0, alpha_par])
    cross_z = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # E -> E x e_z

    def det(w):
        mat = (
            w**2 * chi * proj_pol
            - c1 * (k @ k * np.eye(3) - np.outer(k, k))
            - P * np.diag([0.0, 0.0, 1.0])
            + 1j * w * H * cross_z
        )
        return np.linalg.det(mat)

    scale = max(1.0, (P / chi) ** 0.5)
    nodes = np.linspace(-1.0, 1.0, 7) * scale
    coeffs = np.polyfit(nodes, [det(w).real for w in nodes], 6)
    roots = np.roots(coeffs)
    return np.sort(roots[(abs(roots.imag) < 1e-8 * scale) & (roots.real > 1e-8)].real)


def _alfven_signal(dt, n_steps, alpha_par=0.0, algo="implicit", control_variate=False):
    """Time series s(t) = b(t)^T M2 b(0) / |b(0)|^2 of the shear Alfvén wave (lam = 0, with the E x B current),
    excited by a B_y perturbation, and the relative change of the energy (full-f or control-variate weights)."""
    from struphy import (
        DerhamOptions,
        LoadingParameters,
        Simulation,
        WeightsParameters,
        domains,
        equils,
        grids,
        maxwellians,
        models,
        perturbations,
    )
    from struphy.linear_algebra.solver import SolverParameters

    model = models.DriftKineticMaxwellTwoSpecies(
        epsilon=EPSILON,
        lam=LAM,
        kappa=KAPPA,
        mass_number_e=1.0 / MASS_RATIO,
        epsilon_e=-EPSILON / MASS_RATIO,
        lam_e=-LAM * MASS_RATIO,
        kappa_e=KAPPA * MASS_RATIO**0.5,
    )
    cold = dict(n=(1.0, None), vth_para=(VTH, None), vth_perp=(VTH, None), B0=1.0)
    for species, seed in ((model.kinetic_ions, 1234), (model.kinetic_electrons, 4321)):
        species.set_markers(
            loading_params=LoadingParameters(ppc=20, seed=seed, moments=(0.0, 0.0, VTH, VTH), B0=1.0),
            weights_params=WeightsParameters(control_variate=control_variate),
        )
        species.var.add_background(maxwellians.GyroMaxwellian2D(**cold))
        species.var.add_initial_condition(maxwellians.GyroMaxwellian2D(**cold))
    model.em_fields.b_field.add_perturbation(
        perturbations.ModesSin(ls=(1,), ns=(1,), given_in_basis="2", comp=1, amps=(1e-2,))
    )
    prop = model.propagators.coupling
    prop.options = prop.Options(
        lam=0.0,
        alpha_par=alpha_par,
        algo=algo,
        matrix_free=True,
        solver_params=SolverParameters(tol=1e-12, maxiter=3000),
    )
    Simulation(
        model=model,
        domain=domains.Cuboid(r1=LX, r2=1.0, r3=LZ),
        equil=equils.HomogenSlab(B0z=1.0),
        grid=grids.TensorProductGrid(num_elements=(8, 1, 8)),
        derham_opts=DerhamOptions(degree=(3, 1, 3)),
    ).allocate()

    # the coefficients of the coupling are those of the dispersion relation
    chi, P, H = _coefficients()
    assert np.isclose(prop._chi, chi, rtol=1e-12)
    assert np.isclose(sum(c2 * c3 for c2, c3 in zip(prop._c2s, prop._c3s)), P, rtol=1e-12)
    assert abs(sum(prop._c2s)) < 1e-12 * prop._c2s[0]

    props = model.propagators
    prop.prepare_time_step(dt)  # the initial projection for alpha_par = 0
    energy_0 = prop.energy()
    b = model.em_fields.b_field.spline.vector
    m2_b_init = prop._M2.dot(b.copy())
    signal = [b.inner(m2_b_init)]
    for _ in range(n_steps):
        props.coupling(dt)
        props.push_parallel(dt)
        props.push_parallel_e(dt)
        props.push_bxe(dt)
        props.push_bxe_e(dt)
        signal.append(b.inner(m2_b_init))
    return dt * np.arange(n_steps + 1), np.array(signal) / signal[0], prop.energy() / energy_0 - 1.0


def test_shear_alfven_wave():
    """Quasi-neutral limit lam = 0 (constraint, implicit): the shear Alfvén frequency of the ion-electron plasma, which
    differs clearly from that with the ions alone."""
    roots = _dispersion_roots()
    roots_ions = _dispersion_roots(with_electrons=False)
    assert roots[0] / roots_ions[0] > 1.5, (roots, roots_ions)
    t, s, energy_change = _alfven_signal(0.25, 160)
    omegas = _fit(t, s, (roots[0],))
    assert abs(omegas[0] / roots[0] - 1.0) < 0.02, (omegas, roots)
    assert abs(energy_change) < 1e-7


@pytest.mark.parametrize("algo", ["implicit", "explicit"])
def test_shear_alfven_wave_regularized(algo):
    """lam = 0 with alpha_par = 1: the shear frequency changes only slightly; the regularization mode near
    omega^2 = (P + c1 k_x^2) / (chi alpha_par), dominated by the electron response P, is excited by the projection-free
    initial state. Both are found at the roots; the explicit scheme conserves the energy up to O(dt^2)."""
    roots = _dispersion_roots(alpha_par=1.0)
    roots_0 = _dispersion_roots()
    assert abs(roots[0] / roots_0[0] - 1.0) < 1e-3, (roots, roots_0)
    # dt omega_reg = 0.5 (Crank-Nicolson / Stormer-Verlet phase error about 2 %), two shear periods
    t, s, energy_change = _alfven_signal(0.05, 500, alpha_par=1.0, algo=algo)
    omegas = _fit(t, s, (roots[0], roots[-1]))
    assert abs(omegas[0] / roots[0] - 1.0) < 0.02, (omegas, roots)
    assert abs(omegas[1] / roots[-1] - 1.0) < 0.04, (omegas, roots)
    assert abs(energy_change) < (1e-7 if algo == "implicit" else 1e-2)


@pytest.mark.parametrize("alpha_par", [0.0, 1.0])
def test_shear_alfven_wave_control_variate(alpha_par):
    """Control variate (delta-f weights, here all zero at t = 0): the particle matrices use the full-f weights w0, so
    the response of the background is in the implicit step, also in the unregularized quasi-neutral limit
    alpha_par = 0. Same frequencies as with full-f weights; the energy (full-f weights in the kinetic part) is
    conserved up to the noise of the background current (frequencies equal to full-f to 1e-6)."""
    roots = _dispersion_roots(alpha_par=alpha_par)
    t, s, energy_change = _alfven_signal(0.25, 160, alpha_par=alpha_par, control_variate=True)
    omegas = _fit(t, s, (roots[0],))
    assert abs(omegas[0] / roots[0] - 1.0) < 0.02, (omegas, roots)
    # the noise of the background current is large for a cold f0 (f0/s jumps between 1 and 0 once a marker moved by
    # more than VTH): 3e-5 (alpha_par = 0) and 5e-4 (alpha_par = 1), against 2e-10 with full-f weights
    assert abs(energy_change) < 2e-3


def test_free_streaming_warm_electrons():
    """Warm electrons (mass ratio 200, mu = 0, control variate) streaming along b0 tilted by 10 degrees against the
    grid, without fields (only the parallel push of the electrons): the density mode (1, 0, -1) decays by phase mixing
    as exp(-(k_par v_te t)^2 / 2)."""
    from struphy.models.tests.verification.dk_electron_utils import UniformPlasma, run_uniform_mode

    plasma = UniformPlasma(mass_ratio=200.0, beta=0.01)
    k_perp, k_par = 0.3, 0.3 / plasma.v_alfven
    t, amps, _ = run_uniform_mode(
        "efield",
        plasma,
        k_perp,
        k_par,
        dt=0.25,
        n_steps=30,
        ppc=50,
        variant="implicit",
        perturbed="electrons",
        propagators=["push_parallel_e"],
        signal="density_e",
        amp=1e-2,
    )
    exact = np.exp(-((k_par * plasma.vt_e * t) ** 2) / 2)
    assert np.max(np.abs(np.abs(amps / amps[0]) - exact)) < 0.03


def test_kinetic_alfven_wave_warm_electrons():
    """Kinetic Alfvén wave with warm ions and electrons (mass ratio 200, T_e = T_i, mu = 0, beta = 0.01,
    k_perp rho_i = 0.3, k_par v_A = 0.3 Omega_ci, zeta_e = 0.72: electron Landau damping gamma/omega = -0.05) in the
    regularized quasi-neutral limit (lam = 0, alpha_par = 1) with the control variate, b0 tilted by 10 degrees against
    the grid. Initial b_y perturbation; the frequency and the damping of the wave and the frequency of the
    regularization mode (Crank-Nicolson alias at dt = 0.5) are fitted to the mode amplitude of b_y and compared with
    the roots of the exact dispersion relation of the model (dk_electron_utils.UniformPlasma.d_efield). Measured:
    omega -1.5 % (the grid error of the cold test), gamma -0.7 %, regularization mode +0.8 %.

    With alpha_par = 0 the electron delta-f weights are unstable at this marker number (noise-driven growth in the
    nearly field-aligned box modes, where the field operators ~ k_perp^2 are tiny)."""
    from struphy.models.tests.verification.dk_electron_utils import UniformPlasma, fit_modes, run_uniform_mode

    plasma = UniformPlasma(mass_ratio=200.0, beta=0.01, alpha_par=1.0)
    k_perp, k_par_va, dt = 0.3, 0.3, 0.5
    k_par = k_par_va / plasma.v_alfven
    omega = plasma.root("efield", k_par_va, k_perp, k_par)
    # regularization mode: root near omega^2 ~ (omega_LH^2 + k_perp^2 v_A^2) / alpha_par (omega_LH^2 = M here)
    omega_reg = plasma.root(
        "efield", np.sqrt((plasma.M + k_perp**2 * plasma.v_alfven**2) / plasma.alpha_par), k_perp, k_par
    )
    omega_reg = omega_reg.real
    omega_reg_cn = 2 * np.arctan(omega_reg * dt / 2) / dt
    t, amps, _ = run_uniform_mode(
        "efield", plasma, k_perp, k_par, dt=dt, n_steps=85, ppc=50, variant="implicit", init="b_y", amp=1e-3
    )
    signal = amps.real if np.std(amps.real) >= np.std(amps.imag) else amps.imag
    fit, fit_reg = fit_modes(t, signal, [omega, complex(omega_reg_cn, -1e-3)])
    assert abs(fit.real / omega.real - 1.0) < 0.03, (fit, omega)
    assert abs(fit.imag / omega.imag - 1.0) < 0.3, (fit, omega)
    assert abs(fit_reg.real / omega_reg_cn - 1.0) < 0.03, (fit_reg, omega_reg_cn)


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


def test_field_filter_delta_f():
    """With the control variate at lam = alpha_par = 0 (DAE), the electron delta-f weights grow, driven by noise, in
    the nearly field-aligned box modes: without filter the field rms grows by x64 in 20 steps. With the field filter
    (P A P for the particle matrices, the Schur system projected onto the kept modes) the run is stable, the
    field-aligned modes stay out, and the wave decays."""
    rms, amps, aligned = _filtered_run("efield", "implicit", 0.25, 20)
    assert np.all(np.isfinite(rms)) and rms[-1] < 2.0 * rms[0], rms
    assert np.max(aligned) < 1e-10 * np.max(amps), (aligned, amps)
    assert amps[-1] < 1.2 * amps[1], amps
