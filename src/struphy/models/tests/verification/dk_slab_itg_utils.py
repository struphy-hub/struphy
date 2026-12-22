r"""Slab ion-temperature-gradient (ITG) mode of the drift-kinetic models with adiabatic electrons: the reference
eigenvalue problem and the set-up shared by the verification tests and the example ``slab_itg``.

Units: lengths in :math:`\rho_i = v_{ti}/\Omega_{ci}`, times in :math:`1/\Omega_{ci}`, temperatures in :math:`T_0`
(the models with :math:`\varepsilon = 1`, unit temperature and :math:`|B_0| = 1`).

Setting. A slab :math:`0 < x < L_x` with walls (:math:`\phi = 0`, markers removed), periodic in y and z, uniform
:math:`\mathbf B_0 = \mathbf e_z`, the profiles

.. math::

    \ln n(x) = g(x)\,,\qquad \ln T(x) = \eta\, g(x)\,,\qquad T_e = T_i\,,

with ``kind="exp"``: :math:`g = -(x - x_0)/L_n` or ``kind="tanh"``: :math:`g = -(w/L_n)\tanh((x - x_0)/w)` (gradient
:math:`-1/L_n` at :math:`x_0`, flat towards the walls), and a mode
:math:`\phi(x)\, e^{\mathrm i (k_y y + k_z z - \omega t)}`. The guiding-center Maxwellian :math:`n(x)\, M_{T(x)}` is
an exact equilibrium (no drift across the field in a uniform field). Linearized, the drift-kinetic equation has no
x-derivative (E x B drift of the background gradients, parallel streaming and acceleration), so the ion density
response is local in x,

.. math::

    \delta n_i = -\frac{n}{T}\Big[1 + \zeta Z(\zeta)\Big(1 - \frac{\omega_*}{\omega}\big(1 - \tfrac 32 \eta\big)\Big)
    - \frac{\omega_* \eta}{\omega}\, \zeta\big(\zeta + \zeta^2 Z(\zeta) + Z(\zeta)\big)\Big]\phi\,,\qquad
    \zeta = \frac{\omega}{\sqrt 2 |k_\parallel| v_t}\,,\quad \omega_* = k_y T \frac{\mathrm d \ln n}{\mathrm d x}\,,

with the plasma dispersion function Z and :math:`v_t = \sqrt T`. With the polarization of the model and adiabatic
electrons, quasi-neutrality is the ODE

.. math::

    -\frac{\mathrm d}{\mathrm d x}\Big(n \frac{\mathrm d \phi}{\mathrm d x}\Big) + \Big[n k_y^2 + \frac{n}{T}\Big]\phi
    - \delta n_i[\phi] = 0\,,\qquad \phi(0) = \phi(L_x) = 0\,.

:class:`SlabITGEigen` discretizes it with second-order finite differences and finds :math:`\omega` from
:math:`\det A(\omega) = 0` (Muller's method on :math:`1/(s^\top A(\omega)^{-1} s)`). This is exact for the
linearized models: no FLR, no magnetic drifts. (The frequency of earlier runs was about 20 % too low because of
grids with 3 cubic elements in the periodic y direction, whose projections are wrong; such grids are now rejected.)
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import wofz


def plasma_z(zeta):
    """Plasma dispersion function Z (Landau prescription)."""
    return 1j * np.sqrt(np.pi) * wofz(zeta)


@dataclass
class SlabProfiles:
    """Density and temperature profiles :math:`n = e^{g}`, :math:`T = e^{\\eta g}` (lengths in rho_i).

    Parameters
    ----------
    Lx : float
        Distance of the walls.
    Ln : float
        Density gradient length at ``x0``.
    eta : float
        :math:`\\eta = L_n / L_T`.
    kind : {"exp", "tanh"}
        Constant gradients or a tanh profile (gradient :math:`-1/L_n` at ``x0``, flat towards the walls).
    width : float, optional
        Width of the tanh (default ``Lx / 4``).
    x0 : float, optional
        Centre (default ``Lx / 2``).
    """

    Lx: float
    Ln: float
    eta: float
    kind: str = "tanh"
    width: float | None = None
    x0: float | None = None

    def __post_init__(self):
        assert self.kind in ("exp", "tanh"), self.kind
        if self.x0 is None:
            self.x0 = 0.5 * self.Lx
        if self.width is None:
            self.width = 0.25 * self.Lx

    def g(self, x):
        if self.kind == "exp":
            return -(x - self.x0) / self.Ln
        return -(self.width / self.Ln) * np.tanh((x - self.x0) / self.width)

    def dg(self, x):
        if self.kind == "exp":
            return -np.ones_like(x) / self.Ln
        return -(1.0 / self.Ln) / np.cosh((x - self.x0) / self.width) ** 2

    def n(self, x):
        return np.exp(self.g(x))

    def T(self, x):
        return np.exp(self.eta * self.g(x))


def muller(f, z0, z1, z2, tol=1e-13, maxiter=200):
    """Root of the complex function ``f`` by Muller's method from three starting points."""
    f0, f1, f2 = f(z0), f(z1), f(z2)
    for _ in range(maxiter):
        h1, h2 = z1 - z0, z2 - z1
        d1, d2 = (f1 - f0) / h1, (f2 - f1) / h2
        a = (d2 - d1) / (h2 + h1)
        b = a * h2 + d2
        disc = np.sqrt(b * b - 4 * f2 * a)
        den = b + disc if abs(b + disc) > abs(b - disc) else b - disc
        dz = -2 * f2 / den
        z0, z1, z2 = z1, z2, z2 + dz
        f0, f1, f2 = f1, f2, f(z2)
        if abs(dz) < tol * max(1.0, abs(z2)):
            return z2
    raise RuntimeError("Muller's method did not converge")


class SlabITGEigen:
    """Global linear eigenvalue problem of the slab ITG with adiabatic electrons (see the module docstring).

    Parameters
    ----------
    prof : SlabProfiles
        Profiles.
    ky, kz : float
        Wavenumbers per rho_i (B0 = e_z: k_par = kz, k_perp = ky).
    N : int
        Interior grid points of the finite differences.
    """

    def __init__(self, prof: SlabProfiles, ky: float, kz: float, N: int = 200):
        self.prof, self.ky, self.kz, self.N = prof, ky, kz, N
        self.h = prof.Lx / (N + 1)
        self.x = self.h * np.arange(1, N + 1)
        xh = self.h * (np.arange(N + 1) + 0.5)
        n_h = prof.n(xh)
        main = (n_h[:-1] + n_h[1:]) / self.h**2
        off = -n_h[1:-1] / self.h**2
        self.L = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        self.n, self.T, self.dlnn = prof.n(self.x), prof.T(self.x), prof.dg(self.x)
        self.trial = np.sin(np.pi * self.x / prof.Lx)
        self.phi = None

    def chi_i(self, w):
        """Local ion response, delta n_i = -chi_i phi."""
        eta = self.prof.eta
        z = w / (np.sqrt(2) * abs(self.kz) * np.sqrt(self.T))
        Z = plasma_z(z)
        ws = self.ky * self.T * self.dlnn
        bracket = 1 + z * Z * (1 - ws / w * (1 - 1.5 * eta)) - ws * eta / w * z * ((z + z**2 * Z) + Z)
        return self.n / self.T * bracket

    def A(self, w):
        return self.L + np.diag(self.n * self.ky**2 + self.n / self.T + self.chi_i(w))

    def f(self, w):
        return 1.0 / (self.trial @ np.linalg.solve(self.A(w), self.trial))

    def root(self, guess: complex) -> complex:
        """Eigenfrequency near ``guess`` (in Omega_ci); stores the eigenfunction ``phi`` on ``x`` (max |phi| = 1,
        real at its maximum)."""
        g = complex(guess)
        w = muller(self.f, g, g * 1.01, g * (1 + 0.01j))
        vals, vecs = np.linalg.eig(self.A(w))
        k = np.argmin(abs(vals))
        self.phi = vecs[:, k] / vecs[np.argmax(abs(vecs[:, k])), k]
        return w

    def eigenfunction(self, x):
        """The eigenfunction (complex) at the points ``x``, zero at the walls."""
        xs = np.concatenate(([0.0], self.x, [self.prof.Lx]))
        ps = np.concatenate(([0.0], self.phi, [0.0]))
        return np.interp(x, xs, ps.real) + 1j * np.interp(x, xs, ps.imag)


def mode_profile(phi_spline, n_x: int = 33, n_yz: int = 16):
    r"""The (n_y, n_z) = (1, 1) Fourier coefficient :math:`\hat\phi(x)` of the potential, with
    :math:`\phi = \sum \hat\phi_{n_y n_z}(x)\, e^{2\pi\mathrm i (n_y\eta_2 + n_z\eta_3)}`, on ``n_x`` points
    :math:`\eta_1 \in [0, 1]`. Collective: call on all ranks.

    Returns
    -------
    eta1 : ndarray
    hat : ndarray (complex)
    """
    e1 = np.linspace(0.0, 1.0, n_x)
    e23 = (np.arange(n_yz) + 0.5) / n_yz
    vals = np.asarray(phi_spline(e1, e23, e23, squeeze_out=False))
    phase = np.exp(-2j * np.pi * (e23[:, None] + e23[None, :]))
    return e1, np.mean(vals * phase[None], axis=(1, 2))


def project(hat, eig_values):
    """Complex amplitude of the mode profile ``hat`` along the eigenfunction values ``eig_values`` (same points)."""
    return np.vdot(eig_values, hat) / np.vdot(eig_values, eig_values)


def fit_growth(t, amp, window):
    """Growth rate and frequency of the complex amplitude ``amp(t) ~ exp(-i omega t)`` on ``window = (t0, t1)``:
    linear fits of ln|amp| and of the unwrapped phase. Returns omega (complex)."""
    t, amp = np.asarray(t), np.asarray(amp)
    m = (t >= window[0]) & (t <= window[1])
    gamma = np.polyfit(t[m], np.log(np.abs(amp[m])), 1)[0]
    omega_r = -np.polyfit(t[m], np.unwrap(np.angle(amp[m])), 1)[0]
    return complex(omega_r, gamma)


def set_up_slab_itg(
    species,
    prof: SlabProfiles,
    eig: SlabITGEigen,
    amp: float,
    ppc: int,
    loading: str = "sobol_standard",
    seed: int = 1234,
    vth_factor: float = 1.1,
):
    """Markers, background and initial condition of the ion species of a slab-ITG run (epsilon = 1, |B0| = 1).

    The background is the guiding-center Maxwellian n(x) M_T(x); the initial condition adds the eigenmode seed
    ``amp (n/T)(x) Re[phi_eig(x) exp(i (ky y + kz z))]`` to the density. ``amp`` must be small (about 1e-5): the
    weak-gradient ITG saturates at e phi/T of order gamma/(k_x k_y), so a large seed hides the linear phase. The
    markers are sampled at ``vth_factor`` x the maximum thermal speed (finite weight variance) with the control
    variate. The callables of the Maxwellian receive the logical coordinates (x = Lx eta1 in the Cuboid).

    Parameters
    ----------
    species : ParticleSpecies
        The kinetic ions of the model.
    prof : SlabProfiles
        Profiles.
    eig : SlabITGEigen
        Reference with its root computed (``eig.phi`` set).
    amp : float
        Relative amplitude of the seed.
    ppc : int
        Markers per cell.
    loading : str
        Marker loading (quasi-random "sobol_standard": noise below the low seed).
    seed : int
        Seed of pseudo-random loading.
    vth_factor : float
        Thermal speed of the sampling distribution in units of the maximum thermal speed (at least 1/sqrt(2) for a
        finite weight variance; larger values sample the tail better).
    """
    from struphy import BoundaryParameters, LoadingParameters, WeightsParameters, maxwellians
    from struphy.initial.base import GenericPerturbation

    Lx = prof.Lx
    vs = vth_factor * float(np.sqrt(np.max(prof.T(np.linspace(0.0, Lx, 401)))))
    species.set_markers(
        loading_params=LoadingParameters(ppc=ppc, loading=loading, seed=seed, moments=(0.0, 0.0, vs, vs), B0=1.0),
        weights_params=WeightsParameters(control_variate=True),
        boundary_params=BoundaryParameters(bc=("remove", "periodic", "periodic")),
        bufsize=1.0,
    )

    def etas_of(etas):
        return etas[0] if len(etas) == 1 else etas

    def dens(*etas):
        return prof.n(Lx * etas_of(etas)[0])

    def vth(*etas):
        return np.sqrt(prof.T(Lx * etas_of(etas)[0]))

    def pert(*etas):
        e1, e2, e3 = etas_of(etas)
        x = Lx * e1
        shape = eig.eigenfunction(x)
        return amp * prof.n(x) / prof.T(x) * np.real(shape * np.exp(2j * np.pi * (e2 + e3)))

    kw = dict(vth_para=(vth, None), vth_perp=(vth, None), B0=1.0)
    species.var.add_background(maxwellians.GyroMaxwellian2D(n=(dens, None), **kw))
    species.var.add_initial_condition(maxwellians.GyroMaxwellian2D(n=(dens, GenericPerturbation(pert)), **kw))


def slab_equilibrium(prof: SlabProfiles):
    """HomogenSlab with B0 = e_z and the fluid equilibrium n(x), p = n T(x) (polarization n/|B0|^2 and the
    adiabatic electrons n/T_e of the quasi-neutrality equation; called with physical coordinates)."""
    from struphy import equils

    equil = equils.HomogenSlab(B0x=0.0, B0y=0.0, B0z=1.0)
    equil.n_xyz = lambda x, y, z: prof.n(x)
    equil.p_xyz = lambda x, y, z: prof.n(x) * prof.T(x)
    return equil


# the box of the verification tests: narrow gradient region (as in the example itg_cylindre), fast growth
TEST_PROFILES = dict(Lx=14.4, Ln=18.0, eta=5.0, kind="tanh", width=1.45)
TEST_KY, TEST_KZ = 0.68, 4.2e-3
TEST_GUESS = -2.45e-3 + 4.07e-3j


def run_slab_itg(
    model,
    dt: float,
    n_steps: int,
    profiles: dict = TEST_PROFILES,
    ky: float = TEST_KY,
    kz: float = TEST_KZ,
    guess: complex = TEST_GUESS,
    num_elements=(16, 4, 4),
    ppc: int = 100,
    amp: float = 1e-5,
    vth_factor: float = 1.1,
):
    """Slab-ITG run of a drift-kinetic model with adiabatic electrons (propagator options set by the caller):
    eigenmode seed, all propagators in the splitting order of the model at every step, and the amplitude of the
    (1, 1) mode projected on the eigenfunction of the reference after every step (collective: all ranks).

    Returns
    -------
    t : ndarray
    amp : ndarray (complex)
    omega_ref : complex
    """
    from maybempi import MPI

    from struphy import DerhamOptions, Simulation, domains, grids
    from struphy.utils.threads import limit_blas_threads

    limit_blas_threads(MPI.COMM_WORLD)

    prof = SlabProfiles(**profiles)
    eig = SlabITGEigen(prof, ky, kz)
    omega_ref = eig.root(guess)
    Ly, Lz = 2 * np.pi / ky, 2 * np.pi / kz
    set_up_slab_itg(model.kinetic_ions, prof, eig, amp, ppc, vth_factor=vth_factor)
    sim = Simulation(
        model=model,
        domain=domains.Cuboid(r1=prof.Lx, r2=Ly, r3=Lz),
        equil=slab_equilibrium(prof),
        grid=grids.TensorProductGrid(num_elements=tuple(num_elements)),
        derham_opts=DerhamOptions(degree=(3, 3, 3), bcs=(("dirichlet", "dirichlet"), None, None)),
    )
    sim.allocate()

    phi = model.em_fields.phi.spline
    e1, hat = mode_profile(phi)
    ref = eig.eigenfunction(prof.Lx * e1)
    props = model.propagators
    names = list(vars(props))  # splitting order of the model
    amps = [project(hat, ref)]
    for _ in range(n_steps):
        for name in names:
            getattr(props, name)(dt)
        amps.append(project(mode_profile(phi)[1], ref))
    return dt * np.arange(n_steps + 1), np.array(amps), omega_ref
