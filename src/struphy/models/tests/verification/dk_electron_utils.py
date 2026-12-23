"""Helpers for the verification of the drift-kinetic models with warm (kinetic) electrons in a uniform plasma:
exact linear dispersion relations in the units of the models, the slab with a tilted magnetic field, mode
projections of the fields and fits of damped oscillations.

Units (as in :class:`~struphy.models.DriftKineticMaxwellTwoSpecies`,
:class:`~struphy.models.DriftKineticElectromagneticTwoSpecies` and
:class:`~struphy.models.DriftKineticElectrostaticTwoSpecies`): the ion thermal speed :math:`\\hat v = \\sqrt{T_i/m_i}`,
lengths :math:`\\hat x`, so that :math:`\\varepsilon_i = \\rho_i/\\hat x` (``epsilon = 1`` means
:math:`\\hat x = \\rho_i` and :math:`\\hat t = 1/\\Omega_{ci}`), and :math:`\\varepsilon_i^2 \\kappa_i^2 =
\\hat v^2/v_A^2 = \\beta_i/2`. Electrons with mass ratio :math:`M = m_i/m_e` and :math:`\\tau = T_e/T_i`:
:math:`\\varepsilon_e = -\\varepsilon_i/M`, :math:`\\kappa_e = \\sqrt M \\kappa_i`, thermal speed
:math:`\\sqrt{M\\tau}`.

The markers have :math:`\\mu = 0` (cold perpendicular distribution): the uniform-plasma response is then the parallel
Landau response of each species,

.. math::

    n_{1,s} = -\\frac{1}{\\varepsilon_s v_{ts}^2}\\, G(\\zeta_s)\\, \\psi\\,,\\qquad
    G(\\zeta) = 1 + \\zeta Z(\\zeta)\\,,\\qquad \\zeta_s = \\frac{\\omega}{\\sqrt 2 |k_\\parallel| v_{ts}}\\,,

with :math:`E_\\parallel = -\\mathrm i k_\\parallel \\psi` (:math:`\\varepsilon_s` has the sign of the charge),
plus the polarization and the :math:`E \\times B` drift. Mode amplitudes are only meaningful relative to each other
(ratios in time, fitted frequencies), not in absolute value.
"""

import numpy as np
from scipy.special import wofz


def G(zeta):
    """:math:`1 + \\zeta Z(\\zeta)` with the plasma dispersion function :math:`Z(\\zeta) = \\mathrm i \\sqrt\\pi
    w(\\zeta)` (entire, i.e. Landau continued for damped modes)."""
    zeta = np.asarray(zeta, dtype=complex)
    return 1.0 + zeta * 1j * np.sqrt(np.pi) * wofz(zeta)


class UniformPlasma:
    """Two-species uniform plasma (ions Z_i = 1 and electrons) in the units of the drift-kinetic models.

    Parameters
    ----------
    mass_ratio : float
        :math:`M = m_i/m_e`.
    beta : float
        :math:`\\beta_i = 2 \\mu_0 n T_i/B^2`, so that :math:`\\varepsilon_i^2 \\kappa_i^2 = \\beta/2`.
    tau : float
        :math:`T_e/T_i`.
    epsilon : float
        :math:`\\varepsilon_i = \\rho_i/\\hat x`.
    alpha_par : float
        Parallel polarization (regularization) of the models.
    """

    def __init__(self, mass_ratio: float, beta: float, tau: float = 1.0, epsilon: float = 1.0, alpha_par: float = 0.0):
        self.M = mass_ratio
        self.beta = beta
        self.tau = tau
        self.epsilon = epsilon
        self.alpha_par = alpha_par
        self.kappa = np.sqrt(beta / 2.0) / epsilon
        self.vt_i = 1.0
        self.vt_e = np.sqrt(mass_ratio * tau)
        # polarization factor P = 1 + m_e/m_i (sum over the species of eps_s^2 kappa_s^2, in units of the ions)
        self.P = 1.0 + 1.0 / mass_ratio

    # model parameters
    @property
    def model_params_dkm(self) -> dict:
        """Constructor arguments of :class:`~struphy.models.DriftKineticMaxwellTwoSpecies` (lam only enters the
        displacement current, switched off with the coupling option ``lam=0``)."""
        M = self.M
        return dict(
            epsilon=self.epsilon,
            lam=1.0,
            kappa=self.kappa,
            mass_number=1.0,
            mass_number_e=1.0 / M,
            epsilon_e=-self.epsilon / M,
            lam_e=-M,
            kappa_e=self.kappa * np.sqrt(M),
        )

    @property
    def model_params_dkem(self) -> dict:
        """Constructor arguments of :class:`~struphy.models.DriftKineticElectromagneticTwoSpecies`."""
        M = self.M
        return dict(
            epsilon=self.epsilon,
            kappa=self.kappa,
            mass_number=1.0,
            mass_number_e=1.0 / M,
            epsilon_e=-self.epsilon / M,
        )

    @property
    def model_params_dkes(self) -> dict:
        """Constructor arguments of :class:`~struphy.models.DriftKineticElectrostaticTwoSpecies`."""
        M = self.M
        return dict(epsilon=self.epsilon, mass_number=1.0, mass_number_e=1.0 / M, epsilon_e=-self.epsilon / M)

    @property
    def v_alfven(self) -> float:
        """Alfvén speed :math:`1/(\\varepsilon_i \\kappa_i)` in units of the ion thermal speed."""
        return 1.0 / (self.epsilon * self.kappa)

    # parallel response
    def K(self, w, k_par):
        """:math:`\\sum_s G(\\zeta_s) / (\\varepsilon_i^2 T_s/T_i)`: :math:`(1/\\varepsilon_i) \\sum_s Z_s n_{1,s} =
        -K \\psi`."""
        kp = abs(k_par)
        g_i = G(w / (np.sqrt(2) * kp * self.vt_i))
        g_e = G(w / (np.sqrt(2) * kp * self.vt_e))
        return (g_i + g_e / self.tau) / self.epsilon**2

    def parallel_response(self, w, k_par):
        """Coefficient :math:`P_\\parallel(\\omega)` of the parallel current in Ampère's law of the E formulation,
        :math:`\\sum_s c_{2,s} j_{\\parallel,s} = \\mathrm i P_\\parallel E_\\parallel/\\omega` (cold limit:
        :math:`\\sum_s c_{2,s} c_{3,s} n_0`)."""
        kp = abs(k_par)
        k2 = self.kappa**2
        out = 0.0
        for c2c3, vt in ((k2, self.vt_i), (k2 * self.M, self.vt_e)):
            zeta = w / (np.sqrt(2) * kp * vt)
            out = out + c2c3 * (-(w**2) / (kp**2 * vt**2)) * G(zeta)
        return out

    # dispersion functions
    def d_electrostatic(self, w, k_perp, k_par):
        """:class:`~struphy.models.DriftKineticElectrostaticTwoSpecies`: :math:`P (k_\\perp^2 + \\alpha_\\parallel
        k_\\parallel^2) + K`."""
        return self.P * (k_perp**2 + self.alpha_par * k_par**2) + self.K(w, k_par)

    def d_potentials(self, w, k_perp, k_par):
        """:class:`~struphy.models.DriftKineticElectromagneticTwoSpecies` (phi, A_par):
        :math:`1 + K/(P k_\\alpha^2) - \\varepsilon_i^2 \\kappa_i^2 \\omega^2 K/(k_\\parallel^2 k_\\perp^2)`."""
        K = self.K(w, k_par)
        k_a2 = k_perp**2 + self.alpha_par * k_par**2
        return 1.0 + K / (self.P * k_a2) - (self.epsilon * self.kappa) ** 2 * w**2 * K / (k_par**2 * k_perp**2)

    def d_efield(self, w, k_perp, k_par):
        """:class:`~struphy.models.DriftKineticMaxwellTwoSpecies` (E, B, lam = 0, c1 = 1), determinant of
        :math:`\\omega^2 \\chi (\\mathbb I_\\perp + \\alpha_\\parallel \\mathbf e_z \\mathbf e_z^\\top) - (k^2 \\mathbb I -
        \\mathbf k \\mathbf k^\\top) - P_\\parallel(\\omega) \\mathbf e_z \\mathbf e_z^\\top` (the E x B currents of the
        species cancel), :math:`\\mathbf b_0 = \\mathbf e_z`, :math:`\\mathbf k = (k_\\perp, 0, k_\\parallel)`, scaled by
        :math:`k^4`."""
        chi = (self.epsilon * self.kappa) ** 2 * self.P
        k = np.array([k_perp, 0.0, k_par])
        k2 = k @ k
        mat = w**2 * chi * np.diag([1.0, 1.0, self.alpha_par]) - (k2 * np.eye(3) - np.outer(k, k))
        mat = mat.astype(complex)
        mat[2, 2] -= self.parallel_response(w, k_par)
        return np.linalg.det(mat) / k2**2

    def root(self, kind: str, guess: complex, k_perp: float, k_par: float, tol: float = 1e-12, maxiter: int = 100):
        """Complex root :math:`\\omega` (secant iterations) of the dispersion function ``kind`` in
        ``("electrostatic", "potentials", "efield")``, started at ``guess``."""
        f = {"electrostatic": self.d_electrostatic, "potentials": self.d_potentials, "efield": self.d_efield}[kind]
        w0, w1 = complex(guess), complex(guess) * (1.0 + 1e-3) + 1e-6j
        f0, f1 = f(w0, k_perp, k_par), f(w1, k_perp, k_par)
        for _ in range(maxiter):
            w2 = w1 - f1 * (w1 - w0) / (f1 - f0)
            if abs(w2 - w1) < tol * abs(w2):
                return w2
            w0, f0, w1, f1 = w1, f1, w2, f(w2, k_perp, k_par)
        raise RuntimeError(f"root of {kind} not converged from {guess} (last {w1}).")


def tilted_slab(k_perp: float, k_par: float, theta_deg: float, n_x: int = 1, n_z: int = -1):
    """Periodic box for the single Fourier mode :math:`(n_x, 0, n_z)` with the given :math:`k_\\perp` and
    :math:`k_\\parallel` relative to :math:`\\mathbf b_0 = (\\sin\\theta, 0, \\cos\\theta)`.

    Returns
    -------
    (Lx, Lz, b0x, b0z) : box lengths and the components of the unit field.
    """
    th = np.deg2rad(theta_deg)
    kx = k_perp * np.cos(th) + k_par * np.sin(th)
    kz = -k_perp * np.sin(th) + k_par * np.cos(th)
    Lx = 2 * np.pi * abs(n_x) / abs(kx)
    Lz = 2 * np.pi * abs(n_z) / abs(kz)
    # signs of the mode numbers must match those of kx, kz
    if np.sign(kx) != np.sign(n_x) or np.sign(kz) != np.sign(n_z):
        raise ValueError(
            f"The mode ({n_x}, 0, {n_z}) cannot have k_perp={k_perp}, k_par={k_par} at theta={theta_deg} deg "
            f"(kx={kx:.3g}, kz={kz:.3g}): choose other signs of the mode numbers or a larger tilt."
        )
    return Lx, Lz, np.sin(th), np.cos(th)


def fit_modes(t, s, omega_guesses, constant: bool = True):
    """Least-squares fit of a real signal by a sum of damped oscillations,
    :math:`s(t) = \\sum_k \\mathrm{Re}\\,[A_k e^{-\\mathrm i \\omega_k t}] (+ c)`, started at the complex
    frequencies ``omega_guesses``. Returns the fitted complex frequencies (same order)."""
    from scipy.optimize import least_squares

    t = np.asarray(t)
    s = np.asarray(s)
    scale = np.max(np.abs(s))
    n = len(omega_guesses)

    def basis(w):
        cols = []
        for wk in w:
            env = np.exp(wk.imag * t)
            cols += [np.cos(wk.real * t) * env, np.sin(wk.real * t) * env]
        if constant:
            cols.append(np.ones_like(t))
        return np.stack(cols, axis=1)

    def residual(p):
        w = [complex(p[2 * k], p[2 * k + 1]) for k in range(n)]
        B = basis(w)
        coef = np.linalg.lstsq(B, s, rcond=None)[0]  # variable projection: linear amplitudes
        return (B @ coef - s) / scale

    p0 = np.ravel([[complex(w).real, complex(w).imag] for w in omega_guesses])
    res = least_squares(residual, p0, x_scale="jac")
    return [complex(res.x[2 * k], res.x[2 * k + 1]) for k in range(n)]


def fit_damped(t, s, omega_guess: complex):
    """Least-squares fit of :math:`s(t) = \\mathrm{Re}\\, [A e^{-\\mathrm i \\omega t}]` (plus a constant) to a real
    signal, started at ``omega_guess`` (complex, :math:`\\mathrm{Im}\\,\\omega = \\gamma`). Returns the fitted complex
    :math:`\\omega`."""
    from scipy.optimize import least_squares

    t = np.asarray(t)
    s = np.asarray(s)
    scale = np.max(np.abs(s))

    def model(p):
        wr, g, ar, ai, c = p
        return (ar * np.cos(wr * t) + ai * np.sin(wr * t)) * np.exp(g * t) + c

    # initial amplitudes from a linear fit at the guessed frequency
    wr0, g0 = omega_guess.real, omega_guess.imag
    basis = np.stack([np.cos(wr0 * t) * np.exp(g0 * t), np.sin(wr0 * t) * np.exp(g0 * t), np.ones_like(t)], axis=1)
    coef = np.linalg.lstsq(basis, s, rcond=None)[0]
    p0 = [wr0, g0, coef[0], coef[1], coef[2]]
    res = least_squares(lambda p: (model(p) - s) / scale, p0, x_scale="jac")
    wr, g = res.x[:2]
    return complex(wr, g)


def mode_amplitude(spline, n_x: int, n_z: int, n_pts: int = 32, comp: int | None = None):
    """Complex amplitude :math:`\\langle f\\, e^{-\\mathrm i (k_x x + k_z z)} \\rangle` of the Fourier mode
    :math:`(n_x, 0, n_z)` of a spline field on the Cuboid :math:`[0, L_x] \\times [0, 1] \\times [0, L_z]` (logical
    point values; for a vector field the component ``comp``). Collective (all ranks evaluate)."""
    e1 = (np.arange(n_pts) + 0.5) / n_pts
    e3 = (np.arange(n_pts) + 0.5) / n_pts
    vals = spline(e1, np.array([0.5]), e3, squeeze_out=False)
    if comp is not None:
        vals = vals[comp]
    vals = np.asarray(vals)[:, 0, :]
    phase = np.exp(-2j * np.pi * (n_x * e1[:, None] + n_z * e3[None, :]))
    return complex(np.mean(vals * phase))


def marker_mode_amplitude(particles, n_x: int, n_z: int) -> complex:
    r""":math:`\sum_p w_p e^{-2 \pi \mathrm i (n_x \eta_{1,p} + n_z \eta_{3,p})}` over the markers of all ranks
    (and clones); a collective operation."""
    from maybempi import MPI

    valid = particles.valid_mks
    markers = particles.markers
    w = markers[particles.index["weights"], valid]
    phase = np.exp(-2j * np.pi * (n_x * markers[0, valid] + n_z * markers[2, valid]))
    loc = np.array([np.sum(w * phase)])
    if particles.mpi_comm is not None and particles.mpi_comm.Get_size() > 1:
        particles.mpi_comm.Allreduce(MPI.IN_PLACE, loc, op=MPI.SUM)
    if particles.clone_config is not None:
        particles.clone_config.inter_comm.Allreduce(MPI.IN_PLACE, loc, op=MPI.SUM)
    return complex(loc[0])


def run_uniform_mode(
    family: str,
    plasma: UniformPlasma,
    k_perp: float,
    k_par: float,
    dt: float,
    n_steps: int,
    theta_deg: float = 10.0,
    num_elements=(16, 1, 16),
    degree=(3, 1, 3),
    ppc: int = 100,
    amp: float = 1e-3,
    variant: str = "split",
    control_variate: bool = True,
    vth_perp: float = 1e-6,
    seed: int = 1234,
    solver_tol: float = 1e-10,
    prop_options: dict | None = None,
    perturbed: str = "ions",
    init: str = "density",
    propagators: list | None = None,
    signal: str = "field",
    num_clones: int = 1,
    filter_k_perp_min: float | None = None,
    filter_n_max: tuple | None = None,
    callback=None,
):
    """Run a drift-kinetic model in the uniform slab with :math:`\\mathbf b_0` tilted by ``theta_deg`` in the x-z
    plane and an initial perturbation (``init``) of the single Fourier mode :math:`(1, 0, -1)` with the given
    :math:`k_\\perp`, :math:`k_\\parallel`. The propagators are applied in the model's splitting order (Lie-Trotter,
    first order in time, as in the verification tests of the models).

    Parameters
    ----------
    family : str
        ``"potentials"`` (DriftKineticElectromagneticTwoSpecies, ``variant`` = ``"split"`` or ``"rk4"``),
        ``"efield"`` (DriftKineticMaxwellTwoSpecies, ``variant`` = ``"implicit"`` or ``"explicit"``) or
        ``"electrostatic"`` (DriftKineticElectrostaticTwoSpecies, ``variant`` = its ``time_stepping``:
        ``"frozen"``, ``"split"`` or ``"rk4"``).
    prop_options : dict, optional
        Further options of the field propagator (``parallel``, ``pullback``, ``coupling``, ``rk4`` or
        ``gc_poisson``).
    perturbed : str
        Species with the density perturbation of the mode (``"ions"`` or ``"electrons"``), for ``init="density"``.
    init : str
        Initial perturbation of the mode, of relative amplitude ``amp``: ``"density"`` (density of ``perturbed``),
        ``"u_e"`` (parallel flow ``amp * v_te`` of the electrons, i.e. a parallel current) or ``"b_y"`` (magnetic
        field component y, only ``family="efield"``). The Alfvén branch is best excited without density perturbation:
        the ballistic response of a density perturbation decays only on the slow time :math:`1/(k_\\parallel v_{ti})`.
    propagators : list, optional
        Names of the propagators to step (default: all, in splitting order).
    signal : str
        ``"field"`` (see Returns) or ``"density_e"``: the mode of the electron marker density,
        :math:`\\sum_p w_p e^{-\\mathrm i \\mathbf k \\cdot \\mathbf x_p}` (all ranks).
    num_clones : int
        Number of domain clones (the markers are split among the clones, the grid among the ranks of a clone).
    filter_k_perp_min : float, optional
        Field filter (``FilterParameters(use_filter="fourier_mask")`` with
        :func:`~struphy.pic.accumulation.filter.field_aligned_mask`) of the field propagator: drop the Fourier modes
        with :math:`k_\\perp <` ``filter_k_perp_min`` (the nearly field-aligned box modes) and those beyond
        ``filter_n_max`` (default: 2/3 of the largest mode number of each direction). None: no filter.
    filter_n_max : tuple of int, optional
        Largest kept mode number per direction for the filter.
    callback : callable, optional
        Called as ``callback(model, step)`` after each step.

    Returns
    -------
    t : array
        Times.
    amps : complex array
        Mode amplitude of the signal: A_par (potentials), b_y (efield) or phi (electrostatic) for
        ``signal="field"``.
    model : the model.
    """
    from maybempi import MPI

    from struphy import (
        DerhamOptions,
        EnvironmentOptions,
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
    from struphy.utils.threads import limit_blas_threads

    # these runs bypass Simulation.run: one BLAS thread per MPI rank
    limit_blas_threads(MPI.COMM_WORLD)
    Lx, Lz, b0x, b0z = tilted_slab(k_perp, k_par, theta_deg)
    sp = SolverParameters(tol=solver_tol, maxiter=3000)
    domain = domains.Cuboid(r1=Lx, r2=1.0, r3=Lz)
    equil = equils.HomogenSlab(B0x=b0x, B0z=b0z)
    if family == "potentials":
        model = models.DriftKineticElectromagneticTwoSpecies(**plasma.model_params_dkem, time_stepping=variant)
    elif family == "efield":
        model = models.DriftKineticMaxwellTwoSpecies(**plasma.model_params_dkm)
    elif family == "electrostatic":
        # variant: time_stepping of the model ("frozen", "split" or "rk4")
        model = models.DriftKineticElectrostaticTwoSpecies(**plasma.model_params_dkes, time_stepping=variant)
    else:
        raise ValueError(family)

    for species, vth, s in ((model.kinetic_ions, plasma.vt_i, seed), (model.kinetic_electrons, plasma.vt_e, seed + 1)):
        species.set_markers(
            loading_params=LoadingParameters(ppc=ppc, seed=s, moments=(0.0, 0.0, vth, vth_perp), B0=1.0),
            weights_params=WeightsParameters(control_variate=control_variate),
        )
        kw = dict(vth_para=(vth, None), vth_perp=(vth_perp, None), B0=1.0)
        species.var.add_background(maxwellians.GyroMaxwellian2D(n=(1.0, None), **kw))
        mode = perturbations.ModesCos(ls=(1,), ns=(-1,), amps=(amp,))
        if init == "density" and species is getattr(model, f"kinetic_{perturbed}"):
            init_kw = dict(n=(1.0, mode))
        elif init == "u_e" and species is model.kinetic_electrons:
            init_kw = dict(n=(1.0, None), u_para=(0.0, perturbations.ModesCos(ls=(1,), ns=(-1,), amps=(amp * vth,))))
        else:
            init_kw = dict(n=(1.0, None))
        species.var.add_initial_condition(maxwellians.GyroMaxwellian2D(**init_kw, **kw))
    if init == "b_y":
        assert family == "efield", "init='b_y' needs the E formulation (family='efield')."
        model.em_fields.b_field.add_perturbation(
            # the logical 2-form component y of the Cuboid is Lx Lz B_y: physical amplitude amp
            perturbations.ModesSin(ls=(1,), ns=(-1,), given_in_basis="2", comp=1, amps=(amp * Lx * Lz,))
        )

    props = model.propagators
    a = plasma.alpha_par
    extra = {} if prop_options is None else dict(prop_options)
    if filter_k_perp_min is not None:
        from struphy.pic.accumulation.filter import FilterParameters

        extra["filter_params"] = FilterParameters(
            use_filter="fourier_mask",
            k_perp_min=filter_k_perp_min,
            n_max=None if filter_n_max is None else tuple(filter_n_max),
        )
    if family == "potentials":
        if variant == "rk4":
            props.pullback.options = props.pullback.Options(
                alpha_par=a, poisson_solver_params=sp, ampere_solver_params=sp, mass_solver_params=sp, **extra
            )
        else:
            props.parallel.options = props.parallel.Options(
                alpha_par=a, solver_params=sp, poisson_solver_params=sp, mass_solver_params=sp, **extra
            )
    elif family == "efield":
        props.coupling.options = props.coupling.Options(
            lam=0.0, alpha_par=a, algo=variant, matrix_free=True, solver_params=sp, **extra
        )
        for push in ("push_bxe", "push_bxe_e"):
            getattr(props, push).options = getattr(props, push).Options(algo="explicit")
    elif variant == "rk4":
        props.rk4.options = props.rk4.Options(alpha_par=a, poisson_solver_params=sp, **extra)
    elif variant == "split":
        props.parallel.options = props.parallel.Options(
            alpha_par=a, solver_params=sp, poisson_solver_params=sp, **extra
        )
        for push in ("push_bxe", "push_bxe_e"):
            getattr(props, push).options = getattr(props, push).Options(algo="explicit", evaluate_e_field=True)
    else:
        # the filter of the frozen scheme acts on the charge deposits of the quasi-neutrality solve (per species)
        if "filter_params" in extra:
            extra["filter_params"] = {
                sp_.var: extra["filter_params"] for sp_ in (model.kinetic_ions, model.kinetic_electrons)
            }
        props.gc_poisson.options = props.gc_poisson.Options(which_geometry=None, alpha_par=a, solver_params=sp, **extra)
        for push in ("push_bxe", "push_bxe_e", "push_parallel", "push_parallel_e"):
            getattr(props, push).options = getattr(props, push).Options(algo="explicit", evaluate_e_field=True)

    sim = Simulation(
        model=model,
        domain=domain,
        equil=equil,
        grid=grids.TensorProductGrid(num_elements=num_elements),
        derham_opts=DerhamOptions(degree=degree),
        env=EnvironmentOptions(num_clones=num_clones),
    )
    sim.allocate()

    if family == "potentials":
        field, comp = model.em_fields.a_par, None
    elif family == "efield":
        field, comp = model.em_fields.b_field, 1
    else:
        field, comp = model.em_fields.phi, None

    names = list(vars(props)) if propagators is None else list(propagators)  # splitting order of the model
    if family == "efield":
        props.coupling.prepare_time_step(dt)

    def amplitude():
        if signal == "density_e":
            return marker_mode_amplitude(model.kinetic_electrons.var.particles, 1, -1)
        return mode_amplitude(field.spline, 1, -1, comp=comp)

    amps = [amplitude()]
    for step in range(n_steps):
        for name in names:
            getattr(props, name)(dt)
        amps.append(amplitude())
        if callback is not None:
            callback(model, step)
    return dt * np.arange(n_steps + 1), np.array(amps), model
