"Particle and FEEC variables are updated."

import logging
from dataclasses import dataclass
from typing import Literal

import cunumpy as xp
from feectools.linalg.solvers import inverse
from line_profiler import profile
from maybempi import MPI

from struphy.feec import preconditioner
from struphy.feec.mass import fused_mass_operator
from struphy.io.options import OptionsBase
from struphy.linear_algebra.solver import SolverParameters
from struphy.models.variables import FEECVariable, PICVariable
from struphy.pic.accumulation.filter import (
    AccumFilter,
    FilteredOperator,
    FilterParameters,
    ProjectedOperator,
    as_filter_params,
    resolve_filter_params,
)
from struphy.pic.accumulation.kernels.dk_maxwell import dk_maxwell
from struphy.pic.accumulation.kernels.dk_maxwell_mf import dk_maxwell_mf
from struphy.pic.accumulation.kernels.marker_operator_asym_dot import marker_operator_asym_dot
from struphy.pic.accumulation.kernels.marker_operator_rank1_dot import marker_operator_rank1_dot
from struphy.pic.accumulation.particles_to_grid import Accumulator, AccumulatorVector, MarkerOperator
from struphy.pic.pushing.kernels.push_vpar_with_efield import push_vpar_with_efield
from struphy.pic.pushing.pusher import Pusher
from struphy.propagators.base import Propagator
from struphy.propagators.utils import extracted_ones
from struphy.utils.utils import check_option

logger = logging.getLogger("struphy")


class DriftKineticMaxwellCoupling(Propagator):
    r"""PIC-FEEC discretization of the following equations:
    find :math:`\mathbf E \in H(\textnormal{curl})`, :math:`\tilde{\mathbf B} \in H(\textnormal{div})` and the
    guiding-center distributions :math:`f_s(\mathbf X, v_\parallel, \mu)` of the species :math:`s` (positions fixed in
    this step) such that

    .. math::

        & \lambda^2 \int_{\Omega} \frac{\partial \mathbf E}{\partial t} \cdot \mathbf F \,\textrm d \mathbf x
        + \chi \int_{\Omega} \frac{n_0}{|B_0|^2} \left( \frac{\partial \mathbf E_\perp}{\partial t} \cdot \mathbf F_\perp
        + \alpha_\parallel \frac{\partial E_\parallel}{\partial t} F_\parallel \right) \textrm d \mathbf x
        \\
        & \qquad = c_1 \int_{\Omega} \tilde{\mathbf B} \cdot \nabla \times \mathbf F \,\textrm d \mathbf x
        - \sum_s c_{2,s} \int_{\Omega} \iint f_s^\textnormal{vol} \left( v_\parallel
        \frac{\mathbf B^*_s}{B^*_{\parallel,s}} + \frac{\mathbf E \times \mathbf b_0}{B^*_{\parallel,s}} \right) \cdot
        \mathbf F \,\textrm d v_\parallel \textrm d \mu \,\textrm d \mathbf x
        \qquad \forall \, \mathbf F \in H(\textnormal{curl})\,,
        \\[2mm]
        & \frac{\partial \tilde{\mathbf B}}{\partial t} + \nabla\times\mathbf E = 0\,,
        \\[2mm]
        & \frac{\partial f_s}{\partial t} + c_{3,s}\, \frac{\mathbf B^*_s}{B^*_{\parallel,s}} \cdot \mathbf E\,
        \frac{\partial f_s}{\partial v_\parallel} = 0\,,

    with :math:`\mathbf E_\perp = \mathbf E - (\mathbf b_0 \cdot \mathbf E) \mathbf b_0`,
    :math:`E_\parallel = \mathbf b_0 \cdot \mathbf E` (and likewise for :math:`\mathbf F`), the phase-space
    densities :math:`f_s^\textnormal{vol} = B^*_{\parallel,s} f_s` (the marker weights) and, as in
    :class:`~struphy.propagators.push_guiding_center_parallel.PushGuidingCenterParallel`,

    .. math::

        \mathbf B^*_s &= \mathbf B_0 + \tilde{\mathbf B} + \varepsilon_s v_\parallel \nabla \times \mathbf b_0\,,
        \\[2mm]
        B^*_{\parallel,s} &= \mathbf b_0 \cdot \mathbf B^*_s\,,

    with the total magnetic field in the first term (parallel streaming along the perturbed field lines) and the
    curvature term of the equilibrium.

    **Electrostatic version** (no variable ``b``; models :class:`~struphy.models.DriftKineticAmpere`,
    :class:`~struphy.models.DriftKineticAmpereTwoSpecies`, :class:`~struphy.models.DriftKineticAmpereAdiabatic`).
    *Continuous problem:* :math:`\mathbf E = -\nabla \phi` with :math:`\phi \in H^1`, no :math:`\tilde{\mathbf B}`,
    and Ampère's law in weak gradient form, i.e. tested with :math:`\mathbf F = \nabla \psi`, :math:`\psi \in H^1`
    (with :math:`c_1 = 0`), plus with ``adiabatic_electrons=True`` (constructor argument, fixed by the model) the
    adiabatic term :math:`\frac{c_{2} c_{3}}{Z} \int \frac{n_0}{T_0} \psi\, \partial_t \phi` on the left-hand side
    (the time derivative of the adiabatic response :math:`\frac{1}{Z \varepsilon^2} \frac{n_0}{T_0} \phi` of
    quasi-neutrality, times :math:`\chi = \varepsilon^2 \kappa^2`). *Semi-discrete problem:* with
    :math:`\mathbf e = -\mathbb G \boldsymbol \phi`, :math:`\boldsymbol \phi \in \mathbb R^{N_0}`, the system below
    multiplied by :math:`\mathbb G^\top`, :math:`(\mathbb G^\top \mathbb M_E \mathbb G + \mathbb K)
    \dot{\boldsymbol \phi} = \sum_s c_{2,s} \mathbb G^\top (\mathbf j_s + \mathbb S_s \mathbf e)`, :math:`\mathbb K =
    \frac{c_2 c_3}{Z} \mathbb M^0_{\textnormal{ad},T}` (:attr:`~struphy.feec.mass.WeightedMassOperators.M0ad_withT`,
    zero without adiabatic electrons); the energy :math:`H` has the additional term :math:`\frac12
    \boldsymbol \phi^\top \mathbb K \boldsymbol \phi` and no magnetic part. *Time discretization:* the same
    Crank-Nicolson and Störmer-Verlet steps in weak gradient form, i.e. the Schur system
    :math:`\big[\mathbb G^\top (\mathbb M_E + \frac{\Delta t^2}{4} \sum_s c_{2,s} c_{3,s} \mathbb A_{\parallel,s} +
    \frac{\Delta t}{2} \sum_s c_{2,s} \mathbb S_s) \mathbb G + \mathbb K\big] \boldsymbol \phi^\textnormal{mid} =
    (\mathbb G^\top \mathbb M_E \mathbb G + \mathbb K) \boldsymbol \phi^n + \frac{\Delta t}{2} \sum_s c_{2,s}
    \mathbb G^\top \mathbf j_s(\mathbf V^n_s)` in :math:`V^0_h`, :math:`\boldsymbol \phi^{n+1} = 2 \boldsymbol
    \phi^\textnormal{mid} - \boldsymbol \phi^n`, :math:`\mathbf e^{n+1} = -\mathbb G \boldsymbol \phi^{n+1}` (and
    the kicks of ``algo="explicit"`` with :math:`\mathbb G^\top (\mathbb M_E \pm \frac{\Delta t}{4} \mathbb S)
    \mathbb G + \mathbb K`). The preconditioner (``precond="StiffnessPreconditioner"``) is the
    :class:`~struphy.feec.preconditioner.StiffnessPreconditioner` of :math:`\mathbb G^\top (\mathbb M_E + \frac{\Delta
    t^2}{4} \sum_s c_{2,s} c_{3,s} \bar n_s \mathbb M^1_\parallel) \mathbb G + \mathbb K` (Dirichlet conditions
    allowed); the filter acts on :math:`V^1_h` (particle matrices, currents) and on :math:`V^0_h`. Without
    adiabatic electrons and for :math:`\lambda = \alpha_\parallel = 0` the potentials that vary only along
    :math:`\mathbf b_0` are fixed by the particle matrices alone (the constraint of the quasi-neutral limit), as in the
    electromagnetic version.

    **Species.** The first species (variable ``ions``) is always present; the second one (variable ``electrons``,
    e.g. kinetic electrons) is optional. With one species all sums over :math:`s` have one term. Each species has its
    own markers, accumulation, pusher and coefficients :math:`c_{2,s}`, :math:`c_{3,s}`.

    The current is the guiding-center current :math:`\iint f_s^\textnormal{vol} \dot{\mathbf X}` without the
    magnetic drifts (which move the positions): parallel streaming, including the curvature drift in
    :math:`\mathbf B^*_s`, and (option ``exb_current``) the :math:`E \times B` drift. The coefficients are
    :math:`\lambda \geq 0`, :math:`\chi \geq 0` with :math:`\lambda^2 + \chi > 0`, :math:`c_1 > 0` and
    :math:`c_{2,s} c_{3,s} > 0`. The defaults are the coefficients of the species' :ref:`equation parameters
    <equation_params>`, :math:`\lambda = \varepsilon_i \lambda_i` (of the first species; :math:`\varepsilon_s
    \lambda_s = \hat v/c` is the same for all species), :math:`\chi = \sum_s (\varepsilon_s \kappa_s)^2`,
    :math:`c_1 = 1`, :math:`c_{2,s} = \kappa_s^2 \varepsilon_s`, :math:`c_{3,s} = 1/\varepsilon_s`
    (:math:`\varepsilon_s` has the sign of the charge, so :math:`c_{2,s} c_{3,s} = \kappa_s^2 > 0`), i.e. for the
    thermal velocity scale of :class:`~struphy.models.drift_kinetic_maxwell.DriftKineticMaxwell`
    :math:`\lambda = \hat v_\textrm{th}/c`, :math:`\chi = \hat v_\textrm{th}^2/\hat v_A^2`. The :math:`\chi` term is the
    (linearized, long-wavelength) polarization current of the guiding centers, which the drift-kinetic ordering
    removes from :math:`\dot{\mathbf X}`: without it, the perpendicular electrostatic field is undetermined for
    :math:`\lambda = 0` (flute modes), and with only the displacement current the shear Alfvén wave travels at the
    speed of light. With two species, the options ``c2`` and ``c3`` must be ``None``.

    The parallel polarization :math:`\alpha_\parallel \geq 0` (option ``alpha_par``, default 0) has no counterpart in
    the physical response: the parallel response of a magnetized plasma has no frequency-independent part besides the
    vacuum displacement current. It is a regularization of the quasi-neutral limit :math:`\lambda = 0`, in which
    :math:`E_\parallel` otherwise has no evolution equation (a constraint, see below). With
    :math:`\alpha_\parallel > 0` it adds a parallel oscillation, in a uniform cold plasma at
    :math:`\omega^2 \approx (P + c_1 k_\perp^2) / (\chi \alpha_\parallel)` with the parallel response
    :math:`P = \sum_s c_{2,s} c_{3,s} \bar n_s` (in physical units, for :math:`k_\perp \to 0`,
    :math:`\omega^2 = \Omega_{ce} \Omega_{ci} / \alpha_\parallel` with drift-kinetic ions and electrons), and changes
    the parallel response at frequency :math:`\omega` by the relative amount :math:`\alpha_\parallel \omega^2 \chi / P`.
    The choice :math:`\alpha_\parallel = 1` makes the polarization isotropic, :math:`\frac{n_0}{|B_0|^2} \partial_t
    \mathbf E`.

    With the FE coefficients :math:`\mathbf e \in \mathbb R^{N_1}` of :math:`\mathbf E \in V^1_h` and
    :math:`\mathbf b \in \mathbb R^{N_2}` of :math:`\tilde{\mathbf B} \in V^2_h`, and for each species :math:`N_s`
    markers :math:`p \in s` with logical positions :math:`\boldsymbol \eta_p` (fixed), parallel velocities
    :math:`v_{\parallel,p}` (:math:`\mathbf V_s`) and weights :math:`w_p`, the semi-discrete system reads

    .. math::

        \mathbb M_E \dot{\mathbf e} &= c_1\, \mathbb C^\top \mathbb M_2 \mathbf b
        - \sum_s c_{2,s} \left( \mathbf j_s(\mathbf V_s) + \mathbb S_s\, \mathbf e \right) \,,
        \\[2mm]
        \dot{\mathbf b} &= - \mathbb C \mathbf e\,,
        \\[2mm]
        \dot v_{\parallel,p} &= c_{3,s}\, \mathbf a_p \cdot \mathbf \Lambda^1_p \mathbf e\,,\qquad p \in s\,,

    with :math:`\mathbb M_E = \lambda^2\, \mathbb M_1 + \chi\, (\mathbb M_1^\perp + \alpha_\parallel\,
    \mathbb M^1_\parallel)`, where :math:`\mathbb M_1^\perp` =
    :attr:`~struphy.feec.mass.WeightedMassOperators.M1gyro` (weight :math:`\frac{n_0}{|B_0|^2}(G^{-1} - b_0
    b_0^\top)`) and :math:`\mathbb M^1_\parallel` = :attr:`~struphy.feec.mass.WeightedMassOperators.M1para_MHDeq`
    (weight :math:`\frac{n_0}{|B_0|^2} b_0 b_0^\top`). For :math:`\alpha_\parallel = 1` their sum is the single matrix
    :math:`\mathbb M^1_{n_0/|B_0|^2}` = :attr:`~struphy.feec.mass.WeightedMassOperators.M1_MHDeq`, which is used
    directly (one matrix-vector product instead of two). :math:`\mathbf a_p =
    \hat{\mathbf B}^{*2}_s / \hat B^{*3}_{\parallel,s} (\boldsymbol \eta_p)` for :math:`p \in s`,
    :math:`\mathbf \Lambda^1_p` the basis of :math:`V^1_h` at :math:`\boldsymbol \eta_p`, and

    .. math::

        \mathbf j_s(\mathbf V_s) &= \sum_{p \in s} w_p v_{\parallel,p}\, (\mathbf \Lambda^1_p)^\top \mathbf a_p\,,
        \\[2mm]
        \mathbf f^\top \mathbb S_s\, \mathbf e &= \sum_{p \in s} \frac{w_p}{\hat B^{*3}_{\parallel,s}(\boldsymbol
        \eta_p)}\, (\mathbf \Lambda^1_p \mathbf f) \cdot \big( (\mathbf \Lambda^1_p \mathbf e) \times
        \hat{\mathbf b}^1_0 (\boldsymbol \eta_p) \big)\,.

    :math:`\mathbb S_s` is antisymmetric (the :math:`E \times B` current does no work). The system conserves the energy
    (computed by :meth:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling.energy`)

    .. math::

        H &= \frac{1}{2}\, \mathbf e^\top \mathbb M_E \mathbf e + \frac{c_1}{2}\, \mathbf b^\top \mathbb M_2 \mathbf b
        \\
        & \quad + \sum_s \frac{c_{2,s}}{c_{3,s}} \sum_{p \in s} w_p \left( \frac{v_{\parallel,p}^2}{2}
        + \mu_p |B_0|(\boldsymbol \eta_p) \right)\,.

    :ref:`time_discret`: Crank-Nicolson (implicit mid-point), with :math:`\mathbf a_p` and :math:`\mathbb S_s`
    evaluated at the beginning of the step, which conserves :math:`H` exactly (up to the solver tolerance; for
    constant weights). Eliminating :math:`\mathbf b^\textnormal{mid}` and :math:`\mathbf V_s^\textnormal{mid}` gives
    the Schur system for the mid-point field

    .. math::

        & \left( \mathbb M_E + \frac{\Delta t^2}{4} \left( c_1\, \mathbb C^\top \mathbb M_2 \mathbb C
        + \sum_s c_{2,s} c_{3,s}\, \mathbb A_{\parallel,s} \right) + \frac{\Delta t}{2} \sum_s c_{2,s}\, \mathbb S_s
        \right) \mathbf e^\textnormal{mid}
        \\
        & \qquad = \mathbb M_E \mathbf e^n + \frac{\Delta t}{2} \left( c_1\, \mathbb C^\top \mathbb M_2 \mathbf b^n
        - \sum_s c_{2,s}\, \mathbf j_s(\mathbf V_s^n) \right)\,,

    where the parallel response of the markers of species :math:`s` is the symmetric positive semi-definite matrix

    .. math::

        \mathbb A_{\parallel,s} = \sum_{p \in s} w_p\, (\mathbf \Lambda^1_p)^\top \mathbf a_p \mathbf a_p^\top
        \mathbf \Lambda^1_p\,.

    :math:`\mathbb A_{\parallel,s}`, :math:`\mathbb S_s` and :math:`\mathbf j_s` are accumulated by
    :func:`~struphy.pic.accumulation.kernels.dk_maxwell.dk_maxwell_kernels.dk_maxwell` (or matrix-free), and the
    Schur system is solved with ``solver`` and ``precond`` (non-symmetric with the :math:`E \times B` current).
    Then

    .. math::

        \mathbf b^{n+1} &= \mathbf b^n - \Delta t\, \mathbb C \mathbf e^\textnormal{mid}\,,
        \\[2mm]
        v_{\parallel,p}^{n+1} &= v_{\parallel,p}^n + \Delta t\, c_{3,s}\, \mathbf a_p \cdot \mathbf \Lambda^1_p
        \mathbf e^\textnormal{mid}\,,\qquad p \in s\,,
        \\[2mm]
        \mathbf e^{n+1} &= 2 \mathbf e^\textnormal{mid} - \mathbf e^n\,,

    with the velocity update by
    :func:`~struphy.pic.pushing.kernels.push_vpar_with_efield.push_vpar_with_efield_kernels.push_vpar_with_efield`.
    This is ``algo="implicit"`` (default).

    **Control variate.** The current :math:`\mathbf j_s(\mathbf V_s^n)` on the right-hand side uses the weights
    :math:`\delta w_p` of :math:`f_s - f_{0,s}` instead of :math:`w_p`. The particle matrices
    :math:`\mathbb A_{\parallel,s}` and :math:`\mathbb S_s` always use the initial full-f weights :math:`w_{p0} =
    f_s/(N s_p)|_{t=0}` (marker column ``w0``), which are constant along the characteristics and equal :math:`w_p`
    without control variate. With the control variate the matrices then contain the response of the whole
    distribution (the background :math:`f_{0,s}` included, as without control variate), and the scheme is exact
    up to the Monte-Carlo noise of the background current
    :math:`\sum_p f_{0,s}/(N s_p)\, v_{\parallel,p} \mathbf a_p`, whose change in the step is dropped (it is
    evaluated at :math:`\mathbf V_s^n`, not at the mid-point). The energy :math:`H` (with the
    full-f weights in the kinetic part) is conserved up to this noise. This also holds in the quasi-neutral limit
    :math:`\lambda = \alpha_\parallel = 0`, since the matrices stay positive (semi-)definite.

    With ``exb_weights="control_variate"`` (option, needs ``matrix_free=True``) the :math:`E \times B` current
    matrix is split as :math:`\mathbb S_s = \mathbb S^{(0)}_s + \sum_{p \in s} \delta w_p S_p`: the background part
    is the expectation of the marker sum over the analytical background :math:`f_{0,s}`, the antisymmetric mass matrix
    :math:`\mathbf f^\top \mathbb S^{(0)}_s \mathbf e = \int m_s\, \epsilon_{ijk} F_i E_j \hat b^1_{0,k}
    \,\textrm d \boldsymbol \eta` (covariant components, no metric factor) with the moment :math:`m_s = \iint f_{0,s}
    \frac{B_0}{B^*_\parallel} \,\textrm d v_\parallel \textrm d \mu` (equilibrium :math:`B^*_\parallel`;
    :math:`n_s/|\mathbf B_0|` without curvature, else a Gauss-Hermite average over :math:`v_\parallel`), assembled
    once; the markers carry only :math:`\delta f`. This removes the Monte-Carlo noise of the background from the
    :math:`E \times B` current, e.g. from the drift-wave and ITG drive :math:`\mathbf v_E \cdot \nabla n_0` (with
    full-f weights its gradient is that of a noisy density). :math:`\mathbb S_s` stays antisymmetric, so the energy
    is conserved as before; :math:`\mathbb A_{\parallel,s}` keeps the full-f weights (positive semi-definite).

    ``algo="explicit"``: Störmer-Verlet (kick-drift-kick), with :math:`\mathbf a_p` and :math:`\mathbb S_s` evaluated
    at the beginning of the step; it needs a regular :math:`\mathbb M_E` (:math:`\lambda > 0` or
    :math:`\alpha_\parallel > 0`). With :math:`\mathbf r(\mathbf b, \mathbf V) = c_1\, \mathbb C^\top \mathbb M_2
    \mathbf b - \sum_s c_{2,s}\, \mathbf j_s(\mathbf V_s)` and :math:`\mathbb S = \sum_s c_{2,s} \mathbb S_s`,

    .. math::

        \left( \mathbb M_E + \frac{\Delta t}{4}\, \mathbb S \right) \mathbf e^{n+1/2}
        &= \left( \mathbb M_E - \frac{\Delta t}{4}\, \mathbb S \right) \mathbf e^n
        + \frac{\Delta t}{2}\, \mathbf r(\mathbf b^n, \mathbf V^n)\,,
        \\[2mm]
        \mathbf b^{n+1} &= \mathbf b^n - \Delta t\, \mathbb C \mathbf e^{n+1/2}\,,
        \\[2mm]
        v_{\parallel,p}^{n+1} &= v_{\parallel,p}^n + \Delta t\, c_{3,s}\, \mathbf a_p \cdot \mathbf \Lambda^1_p
        \mathbf e^{n+1/2}\,,\qquad p \in s\,,
        \\[2mm]
        \left( \mathbb M_E + \frac{\Delta t}{4}\, \mathbb S \right) \mathbf e^{n+1}
        &= \left( \mathbb M_E - \frac{\Delta t}{4}\, \mathbb S \right) \mathbf e^{n+1/2}
        + \frac{\Delta t}{2}\, \mathbf r(\mathbf b^{n+1}, \mathbf V^{n+1})\,,

    with :math:`\mathbf j_s(\mathbf V_s^{n+1}) = \mathbf j_s(\mathbf V_s^n) + \Delta t\, c_{3,s}\,
    \mathbb A_{\parallel,s} \mathbf e^{n+1/2}` (exact for fixed positions and :math:`\mathbf a_p`, no second
    accumulation). Each step solves two systems with :math:`\mathbb M_E` (plus the small skew part), well conditioned
    for every :math:`\Delta t` (``pcg``, or ``pbicgstab`` with the :math:`E \times B` current, preconditioned with the
    mass matrix of :math:`\mathbb M_E`), instead of the Schur system. It is second order, symplectic for the frozen
    linear system (the energy :math:`H` oscillates with amplitude :math:`O(\Delta t^2)` instead of being conserved
    exactly) and stable for :math:`\Delta t\, \omega_\textnormal{max} < 2`, with :math:`\omega_\textnormal{max}` the
    largest frequency of the discrete system: the regularization mode
    :math:`\omega^2 \approx (P + c_1 k_\perp^2) / (\chi \alpha_\parallel)` or the largest curl-curl frequency
    :math:`\sqrt{c_1 k_\textnormal{max}^2 / \chi}` of the grid. With the :math:`E \times B` current it needs
    ``matrix_free=True`` (the assembled accumulation merges :math:`\mathbb A_{\parallel,s}` and :math:`\mathbb S_s`).

    **Quasi-neutral limit** :math:`\lambda = 0` **with** :math:`\alpha_\parallel > 0`. :math:`\mathbb M_E` is regular,
    so :math:`\mathbf e` has an evolution equation in all directions; the Schur operator stays well conditioned as
    :math:`\Delta t \to 0`, and no projection of the initial state is needed.

    **Quasi-neutral limit** :math:`\lambda = 0`, :math:`\alpha_\parallel = 0`. The parallel part of :math:`\mathbf e`
    is then determined by :math:`\sum_s c_{2,s} c_{3,s} \mathbb A_{\parallel,s}` alone (positive with the full-f
    weights, also with the control variate, if there are markers everywhere), the perpendicular part by
    :math:`\chi\, \mathbb M_1^\perp` and the curl-curl operator. The perpendicular field still carries the energy
    :math:`\frac 12 \mathbf e^\top \mathbb M_E
    \mathbf e`, so the Crank-Nicolson update is kept (storing :math:`\mathbf e^\textnormal{mid}` would dissipate it).
    The parallel part of the stored :math:`\mathbf e^{n+1}` is not determined by the scheme and may oscillate from
    step to step; it does not feed back, since the steps see :math:`\mathbf e^n` only through :math:`\mathbb M_E
    \mathbf e^n` and the :math:`E \times B` push only through :math:`\mathbf E_\perp`. With ``initial_projection``
    (default), the setup replaces :math:`(\mathbf b^0, \mathbf V^0)` by the mid-point state of one step, which
    removes the undamped period-2 oscillation of the constraint residual.

    **Preconditioner.** With :math:`\mathbb A_{\parallel,s} \approx \bar n_s\, \mathbb M_1^\parallel`
    (:attr:`~struphy.feec.mass.WeightedMassOperators.M1para`), the symmetric part of the Schur operator is
    approximately :math:`\mathbb C^\top \left(\frac{\Delta t^2 c_1}{4} \mathbb M_2\right) \mathbb C + \mathbb M_E
    + \frac{\Delta t^2}{4} \sum_s c_{2,s} c_{3,s} \bar n_s\, \mathbb M_1^\parallel`, preconditioned (default) by
    :class:`~struphy.feec.preconditioner.StiffnessPreconditioner`, built for the current time step
    (:meth:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling.prepare_time_step`).
    For a large parallel response (e.g. electrons with the real mass ratio,
    :math:`\Delta t^2 c_{2,e} c_{3,e} / 4 \gg \chi`) the noisy particle matrix dominates and the Krylov iterations grow
    with :math:`\Delta t`.

    **Parallel correction** (``precond="ParallelCorrection"``). In the quasi-neutral limit (:math:`\lambda = 0`,
    :math:`\alpha_\parallel = 0`) the fields parallel to :math:`\mathbf b_0` are fixed only by the
    :math:`O(\Delta t^2)` terms, while the perpendicular block is :math:`O(\chi)`: the condition number of the Schur
    operator grows like :math:`\chi / \Delta t^2`. The stiffness preconditioner contains the parallel term, but keeps
    only the diagonal blocks of the components; for :math:`\mathbf b_0` oblique to the grid, the parallel fields live
    in the off-diagonal blocks, and the Krylov iterations grow like :math:`1/\Delta t` (and with the mesh). The
    parallel correction adds an auxiliary space (:class:`~struphy.feec.preconditioner.AuxiliarySpacePreconditioner`)
    for the fields :math:`\psi\, \mathbf b_0`, :math:`\psi \in V^0_h`,

    .. math::

        P = P_\textnormal{stiff} + \Pi\, K\, \Pi^\top\,,\qquad
        \Pi \psi = \hat \Pi^1 \big( \psi\, \hat{\mathbf b}^1_0 \big)\,,

    with :math:`K` the Kronecker approximation (:class:`~struphy.feec.preconditioner.StiffnessPreconditioner` with
    general operators and ``mid_offdiagonal=True``) of the inverse of

    .. math::

        \Pi^\top \mathbb M_E \Pi + \frac{\Delta t^2}{4} \left( c_1\, \mathbb G^\top \mathbb M_1^\perp \mathbb G
        + \sum_s c_{2,s} c_{3,s} \bar n_s\, \mathbb M_0 \right) \approx \Pi^\top S\, \Pi\,.

    The term :math:`\Pi^\top \mathbb M_E \Pi` (the perpendicular remainder of the projection of
    :math:`\psi\, \mathbf b_0`, large for high wave numbers) is essential: without it, the correction degrades like
    the original preconditioner. In a uniform slab with oblique :math:`\mathbf b_0`, the Krylov iterations are then
    independent of :math:`\Delta t` and of the mesh (about 25 for a tolerance :math:`10^{-10}`; e.g. 24 versus 4542
    iterations with the stiffness preconditioner alone at :math:`\Delta t = 10^{-3}` on a :math:`16 \times 4 \times 16`
    mesh with degrees :math:`(3, 2, 3)`). For curved mappings (or varying
    :math:`\mathbf b_0`), the weights are approximated by separable shapes; this breaks the cancellation between the
    blocks of :math:`\Pi^\top \mathbb M_E \Pi`, and the correction gains much less (e.g. a factor 2 in the
    iterations in a slightly deformed Colella mapping).

    **Inner iterations** (``parallel_inner_iters > 0``). The correction then solves the parallel problem
    :math:`\Pi^\top S_\textnormal{m} \Pi\, \mathbf w = \Pi^\top \mathbf r` approximately in every application,
    with ``pcg`` preconditioned by :math:`K` to the relative tolerance ``parallel_inner_tol``
    (:class:`~struphy.feec.preconditioner.InexactInverse`), where :math:`S_\textnormal{m} = \mathbb M_E +
    \frac{\Delta t^2}{4} ( c_1\, \mathbb C^\top \mathbb M_2 \mathbb C + \sum_s c_{2,s} c_{3,s} \bar n_s\,
    \mathbb M_1^\parallel )` is the model Schur operator (without markers, so the inner iterations are cheap).
    This reduces the outer iterations strongly also in curved mappings and tokamak geometry, where :math:`K` alone is
    not accurate (e.g. 124 instead of 1072 at :math:`\Delta t = 10^{-3}` in a torus with :math:`R_0/a = 4`,
    :math:`16 \times 32 \times 8` cells, 10 inner iterations to the relative tolerance 0.1). But :math:`K` is only
    a moderate preconditioner of the parallel problem there, and an inner iteration (with :math:`\Pi`,
    :math:`\Pi^\top` and :math:`S_\textnormal{m}`) costs about half an application of the Schur operator at 20
    markers per cell: in that example the solve is 1.7 times faster than with the stiffness preconditioner alone,
    and slower at :math:`\Delta t = 10^{-2}`. The gain grows with the number of markers per cell. The
    preconditioner changes between applications, so the outer solver must be flexible: ``solver="fcg"`` (flexible
    CG, without the :math:`E \times B` current) or ``solver="fgmres"``.
    """

    class Variables:
        """Container for variables advanced by :class:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling`.

        Attributes
        ----------
        e : FEECVariable
            Electric-field variable in ``"Hcurl"`` space.
        b : FEECVariable
            Magnetic-field perturbation in ``"Hdiv"`` space (electromagnetic version). Without it the propagator is
            electrostatic (see the class docstring) and needs ``phi``.
        phi : FEECVariable
            Electrostatic potential in ``"H1"`` space (electrostatic version: :math:`\\mathbf e = -\\mathbb G
            \\boldsymbol \\phi`).
        ions : PICVariable
            Guiding-center particle variable in ``"Particles5D"`` space.
        electrons : PICVariable
            Optional second guiding-center species in ``"Particles5D"`` space (e.g. kinetic electrons). If set, the
            currents, particle matrices and particle energies are summed over both species (see the class
            docstring).
        """

        def __init__(self):
            self._e: FEECVariable = None
            self._b: FEECVariable = None
            self._phi: FEECVariable = None
            self._ions: PICVariable = None
            self._electrons: PICVariable = None

        @property
        def e(self) -> FEECVariable:
            return self._e

        @e.setter
        def e(self, new):
            assert isinstance(new, FEECVariable)
            assert new.space == "Hcurl"
            self._e = new

        @property
        def b(self) -> FEECVariable:
            return self._b

        @b.setter
        def b(self, new):
            assert isinstance(new, FEECVariable)
            assert new.space == "Hdiv"
            self._b = new

        @property
        def phi(self) -> FEECVariable:
            return self._phi

        @phi.setter
        def phi(self, new):
            assert isinstance(new, FEECVariable)
            assert new.space == "H1"
            self._phi = new

        @property
        def ions(self) -> PICVariable:
            return self._ions

        @ions.setter
        def ions(self, new):
            assert isinstance(new, PICVariable)
            assert new.space == "Particles5D"
            self._ions = new

        @property
        def electrons(self) -> PICVariable:
            return self._electrons

        @electrons.setter
        def electrons(self, new):
            assert isinstance(new, PICVariable)
            assert new.space == "Particles5D"
            self._electrons = new

    def __init__(self, adiabatic_electrons: bool = False):
        self.variables = self.Variables()
        self.adiabatic_electrons = adiabatic_electrons

    @dataclass(repr=False)
    class Options(OptionsBase):
        r"""Configuration options for :class:`~struphy.propagators.drift_kinetic_maxwell_coupling.DriftKineticMaxwellCoupling`.

        Parameters
        ----------
        lam : float, default=None
            The displacement current has the coefficient :math:`\lambda^2` (``lam`` :math:`= \lambda \geq 0`);
            ``lam=0.0`` is the quasi-neutral limit (needs ``chi > 0``). If
            ``None``, :math:`\varepsilon \lambda_\textrm{s}` of the species (``lam`` and ``epsilon`` of
            its equation parameters).

        chi : float, default=None
            Coefficient :math:`\chi \geq 0` of the polarization current
            :math:`\frac{n_0}{|B_0|^2} \partial_t \mathbf E_\perp`. If ``None``,
            :math:`(\varepsilon \kappa_\textrm{s})^2` of the species (the polarization of the
            guiding centers themselves); a larger value mimics the polarization of a heavier species. ``lam**2 + chi``
            must be positive. The density :math:`n_0` is the one of the MHD equilibrium
            (:attr:`~struphy.feec.mass.WeightedMassOperators.M1gyro`), not of the kinetic background: choose them
            consistently.

        alpha_par : float, default=0.0
            Coefficient :math:`\alpha_\parallel \geq 0` of the parallel polarization
            :math:`\chi \alpha_\parallel \frac{n_0}{|B_0|^2} \partial_t E_\parallel`, a regularization of the
            quasi-neutral limit ``lam=0`` (see the class docstring). ``alpha_par=1`` gives the isotropic polarization
            with the single mass matrix :attr:`~struphy.feec.mass.WeightedMassOperators.M1_MHDeq`. Needs ``chi > 0``
            to have an effect.

        c1 : float, default=1.0
            Coefficient :math:`c_1 > 0` of :math:`\nabla \times \tilde{\mathbf B}` in Ampère's law.

        c2 : float, default=None
            Coefficient of the current density in Ampère's law. If ``None``, :math:`\kappa_\textrm{s}^2 \varepsilon`
            of the species (``kappa`` and ``epsilon`` of its equation parameters).

        c3 : float, default=None
            Coefficient of the parallel electric force (:math:`c_2 c_3 > 0`). If ``None``, :math:`1/\varepsilon` of
            the species. With two species, ``c2`` and ``c3`` must be ``None`` (the values of each species
            are used).

        exb_current : bool, default=True
            Include the :math:`E \times B` current (antisymmetric operator :math:`\mathbb S`). The Schur system is then
            non-symmetric and needs a general solver. Switch it off if the :math:`E \times B` current is compensated
            (e.g. by other species).

        exb_weights : {"full_f", "control_variate"}, default="full_f"
            Weights of the :math:`E \times B` current matrix :math:`\mathbb S_s`. ``"full_f"``: the initial full-f
            weights :math:`w_{p0}` (the background density enters through the markers, with its Monte-Carlo noise).
            ``"control_variate"``: :math:`\mathbb S_s = \mathbb S^{(0)}_s + \sum_p \delta w_p S_p`, the background part
            from the analytical :math:`f_{0,s}` (see the class docstring) plus the markers with the control-variate
            weights; removes the background noise of the :math:`E \times B` current, e.g. of the drift-wave and ITG drive
            :math:`\mathbf v_E \cdot \nabla n_0`. Needs ``exb_current=True``, ``matrix_free=True`` and the control
            variate for all species. The energy is conserved as before (:math:`\mathbb S` stays antisymmetric).

        solver : OptsSolver, default="pbicgstab"
            Iterative solver of the Schur system, passed to ``feectools.linalg.solvers.inverse``. The symmetric
            solvers ``"pcg"``, ``"cg"`` and ``"fcg"`` need ``exb_current=False``. The flexible solvers ``"fcg"``
            (flexible CG) and ``"fgmres"`` (flexible GMRES) accept a preconditioner that changes between
            applications, as with ``parallel_inner_iters > 0``.

        precond : OptsPrecond, default="StiffnessPreconditioner"
            Preconditioner of the Schur system (only for ``"pcg"``, ``"pbicgstab"``, ``"fcg"`` and ``"fgmres"``; set
            to ``None`` otherwise).

            - ``"StiffnessPreconditioner"``: :class:`~struphy.feec.preconditioner.StiffnessPreconditioner` with
              ``derivative="curl"`` for the stabilized curl-curl approximation of the Schur operator (see the class
              docstring), rebuilt when the time step changes.
            - ``"ParallelCorrection"``: the stiffness preconditioner plus a correction on the fields parallel to
              :math:`\mathbf b_0` (see the class docstring), for the quasi-neutral limit ``lam=0``,
              ``alpha_par=0`` at small time steps. Not for polar splines.
            - ``"MassMatrixPreconditioner"``, ``"PolarMassMatrixPreconditioner"``: preconditioner of
              :math:`\mathbb M_1` (with polar splines, ``"MassMatrixPreconditioner"`` is replaced by
              ``"PolarMassMatrixPreconditioner"``).
            - ``None``: no preconditioner.

        solver_params : SolverParameters, default=None
            Solver controls. If ``None``, defaults to ``SolverParameters()``.

        n_ref : float, default=None
            Reference density :math:`\bar n` in the stiffness preconditioner. If ``None``, the Rayleigh quotient
            :math:`\mathbf 1^\top \mathbb A_\parallel \mathbf 1 / \mathbf 1^\top \mathbb M_1^\parallel \mathbf 1` at
            the setup (a density average). With two species, one value per species (the given ``n_ref`` for both),
            entering as :math:`\sum_s c_{2,s} c_{3,s} \bar n_s` in the preconditioner.

        parallel_inner_iters : int, default=0
            Only for ``precond="ParallelCorrection"``: maximum number of inner iterations (``pcg`` preconditioned
            with the Kronecker approximation :math:`K`) for the parallel problem :math:`\Pi^\top S_\textnormal{m}
            \Pi\, \mathbf w = \Pi^\top \mathbf r` in each application of the preconditioner (see the class
            docstring). ``0`` applies :math:`K` once (no inner iteration). With inner iterations the preconditioner
            changes between applications: use ``solver="fcg"`` (without the :math:`E \times B` current) or
            ``solver="fgmres"``. For curved mappings and varying :math:`\mathbf b_0` (e.g. tokamaks), where
            :math:`K` alone is not accurate, this reduces the outer iterations strongly; each inner iteration costs
            about half to one application of the Schur operator at 10-20 markers per cell, so it pays off at small
            time steps and many markers per cell (see the class docstring).

        parallel_inner_tol : float, default=1e-2
            Relative tolerance of the inner iterations (see ``parallel_inner_iters``).

        matrix_free : bool, default=False
            Apply the particle matrices :math:`\mathbb A_\parallel` and :math:`\mathbb S` matrix-free, with their
            fillings stored per marker (:class:`~struphy.pic.accumulation.particles_to_grid.MarkerOperator`), instead
            of assembling them. Needs 7 auxiliary marker columns.

        initial_projection : bool, default=True
            Only for ``lam=0`` and ``alpha_par=0``: in the setup (first :meth:`prepare_time_step`), replace
            :math:`(\mathbf b, \mathbf V)` by the mid-point state of one step, which satisfies the constraint of the
            quasi-neutral limit exactly. Not applied to a restored (restart) state.

        algo : OptsAlgo, default="implicit"
            Time discretization (see the class docstring): ``"implicit"`` (Crank-Nicolson, Schur system, conserves
            the energy exactly, unconditionally stable) or ``"explicit"`` (Störmer-Verlet, two well-conditioned
            :math:`\mathbb M_E` solves per step, stable for :math:`\Delta t\, \omega_\textnormal{max} < 2`; needs
            ``lam > 0`` or ``alpha_par > 0``, and ``matrix_free=True`` with the :math:`E \times B` current). For
            ``"explicit"``, ``solver`` and ``precond`` are not used: the :math:`\mathbb M_E` systems are solved with
            ``pcg`` (``pbicgstab`` with the :math:`E \times B` current) and a mass-matrix preconditioner, with the
            tolerances of ``solver_params``.

        filter_params : FilterParameters, default=None
            Filter of the fields (e.g. ``use_filter="fourier_mask"`` with
            :func:`~struphy.pic.accumulation.filter.field_aligned_mask`), applied as a symmetric projector P on
            :math:`V^1_h` to the currents :math:`\mathbf j_s` and to the particle matrices (:math:`P \mathbb
            A_{\parallel,s} P`, :math:`P \mathbb S_s P`); the FEEC operators of a uniform periodic slab do not couple
            Fourier modes, so :math:`\mathbf e` and :math:`\mathbf b` stay in the range of P and the energy is
            conserved as without filter. ``None`` (default) or ``use_filter=None``: no filter. Only with
            ``algo="implicit"``: in the explicit scheme the filtered runs are less stable than the unfiltered ones
            (not supported, raises NotImplementedError).
        """

        # specific literals
        OptsSolver = Literal["pbicgstab", "bicgstab", "gmres", "pcg", "cg", "fcg", "fgmres"]
        OptsAlgo = Literal["implicit", "explicit"]
        OptsExbWeights = Literal["full_f", "control_variate"]
        OptsPrecond = Literal[
            "StiffnessPreconditioner",
            "ParallelCorrection",
            "MassMatrixPreconditioner",
            "PolarMassMatrixPreconditioner",
            None,
        ]

        lam: float = None
        chi: float = None
        alpha_par: float = 0.0
        c1: float = 1.0
        c2: float = None
        c3: float = None
        exb_current: bool = True
        exb_weights: OptsExbWeights = "full_f"
        solver: OptsSolver = "pbicgstab"
        precond: OptsPrecond = "StiffnessPreconditioner"
        solver_params: SolverParameters = None
        n_ref: float = None
        parallel_inner_iters: int = 0
        parallel_inner_tol: float = 1e-2
        matrix_free: bool = False
        initial_projection: bool = True
        algo: OptsAlgo = "implicit"
        filter_params: FilterParameters = None

        def __post_init__(self):
            # checks
            self.filter_params = as_filter_params(self.filter_params)
            check_option(self.solver, self.OptsSolver)
            check_option(self.algo, self.OptsAlgo)
            check_option(self.exb_weights, self.OptsExbWeights)
            if self.exb_weights == "control_variate":
                assert self.exb_current and self.matrix_free, (
                    'exb_weights="control_variate" needs exb_current=True and matrix_free=True.'
                )
            if self.algo == "explicit":
                if self.filter_params is not None and self.filter_params.use_filter is not None:
                    raise NotImplementedError(
                        'filter_params with algo="explicit" is not supported (the filtered explicit scheme is less '
                        'stable than the unfiltered one); use algo="implicit".'
                    )
                assert self.matrix_free or not self.exb_current, (
                    'algo="explicit" with the E x B current needs matrix_free=True (A_par and S separately).'
                )
                if self.lam is not None and self.lam == 0.0:
                    assert self.alpha_par > 0.0, (
                        'algo="explicit" needs a regular M_E: lam > 0 or alpha_par > 0 (with chi > 0).'
                    )
            check_option(self.precond, self.OptsPrecond)
            if self.lam is not None:
                assert self.lam >= 0.0, f"lam must be >= 0, got {self.lam}."
            if self.chi is not None:
                assert self.chi >= 0.0, f"chi must be >= 0, got {self.chi}."
            if self.lam is not None and self.chi is not None:
                assert self.lam**2 + self.chi > 0.0, (
                    "lam**2 + chi must be > 0: without displacement and polarization current, the perpendicular "
                    "electric field is undetermined."
                )
            assert self.alpha_par >= 0.0, f"alpha_par must be >= 0, got {self.alpha_par}."
            assert self.c1 > 0.0, f"c1 must be > 0, got {self.c1}."
            if self.c2 is not None and self.c3 is not None:
                assert self.c2 * self.c3 > 0.0, f"c2 * c3 must be > 0, got c2={self.c2}, c3={self.c3}."
            if self.n_ref is not None:
                assert self.n_ref > 0.0, f"n_ref must be > 0, got {self.n_ref}."
            assert isinstance(self.exb_current, bool)
            assert isinstance(self.matrix_free, bool)
            assert isinstance(self.initial_projection, bool)
            if self.exb_current:
                assert self.solver not in ("pcg", "cg", "fcg"), (
                    f'solver="{self.solver}" needs a symmetric system: use a general solver or exb_current=False.'
                )
            assert (
                isinstance(self.parallel_inner_iters, int)
                and not isinstance(self.parallel_inner_iters, bool)
                and self.parallel_inner_iters >= 0
            ), f"parallel_inner_iters must be an int >= 0, got {self.parallel_inner_iters}."
            assert 0.0 < self.parallel_inner_tol < 1.0, (
                f"parallel_inner_tol must be in (0, 1), got {self.parallel_inner_tol}."
            )
            if self.parallel_inner_iters > 0:
                assert self.precond == "ParallelCorrection", "parallel_inner_iters needs precond='ParallelCorrection'."
                assert self.solver in ("fcg", "fgmres"), (
                    f'parallel_inner_iters > 0 changes the preconditioner between applications: use solver="fcg" or '
                    f'"fgmres", got "{self.solver}".'
                )
            if self.solver not in ("pcg", "pbicgstab", "fcg", "fgmres") and self.precond is not None:
                logger.warning(f'solver="{self.solver}" takes no preconditioner; ignoring precond="{self.precond}".')
                self.precond = None

            # defaults
            if self.solver_params is None:
                self.solver_params = SolverParameters()

    @property
    def options(self) -> Options:
        if not hasattr(self, "_options"):
            self._options = self.Options()
        return self._options

    @options.setter
    def options(self, new):
        assert isinstance(new, self.Options)
        self._options = new
        logger.info(f"\nNew options for propagator '{self.__class__.__name__}':\n{self._options}")

    @profile
    def allocate(self):
        # species: the ions (whose equation parameters give the defaults of lam), and optionally a second species
        species_vars = [self.variables.ions]
        if self.variables.electrons is not None:
            species_vars.append(self.variables.electrons)
        self._species_vars = species_vars
        # electromagnetic (with b) or electrostatic (no b: Ampere's law in weak gradient form for phi, e = -G phi)
        self._em = self.variables.b is not None
        if not self._em:
            assert self.variables.phi is not None and self.variables.e is not None, (
                "DriftKineticMaxwellCoupling without b (electrostatic) needs the variables phi and e."
            )
            assert self.options.precond in ("StiffnessPreconditioner", None), (
                "The electrostatic DriftKineticMaxwellCoupling supports precond='StiffnessPreconditioner' or None."
            )
        if self.adiabatic_electrons:
            assert not self._em and len(species_vars) == 1, (
                "adiabatic_electrons=True needs the electrostatic version (no b) with one kinetic species."
            )
        if len(species_vars) > 1:
            assert self.options.c2 is None and self.options.c3 is None, (
                "DriftKineticMaxwellCoupling with two species: c2 and c3 are taken from the equation parameters of "
                "each species (options c2 and c3 must be None)."
            )

        # coefficients
        equation_params = self.variables.ions.species.equation_params
        epsilon = equation_params.epsilon
        self._epsilon = epsilon
        # lam^2 = (epsilon lam_s)^2, chi = sum_s (epsilon_s kappa_s)^2, c2_s = kappa_s^2 epsilon_s, c3_s = 1 / epsilon_s
        # (see the equation parameters; epsilon_s carries the sign of the charge, c2_s c3_s = kappa_s^2 > 0)
        self._lam2 = (epsilon * equation_params.lam) ** 2 if self.options.lam is None else self.options.lam**2
        if self.options.chi is None:
            self._chi = sum(
                (var.species.equation_params.epsilon * var.species.equation_params.kappa) ** 2 for var in species_vars
            )
        else:
            self._chi = self.options.chi
        self._c1 = self.options.c1
        self._c2s = []
        self._c3s = []
        for var in species_vars:
            eq_params = var.species.equation_params
            c2 = eq_params.kappa**2 * eq_params.epsilon if self.options.c2 is None else self.options.c2
            c3 = 1.0 / eq_params.epsilon if self.options.c3 is None else self.options.c3
            assert c2 * c3 > 0.0, f"c2 * c3 must be > 0, got c2={c2}, c3={c3}."
            self._c2s.append(c2)
            self._c3s.append(c3)
        # the coefficients of the first species (ions)
        self._c2 = self._c2s[0]
        self._c3 = self._c3s[0]
        self._exb = self.options.exb_current
        assert self._lam2 + self._chi > 0.0, f"lam**2 + chi must be > 0, got lam**2={self._lam2}, chi={self._chi}."
        # parallel polarization (regularization of lam = 0); without chi it has no effect
        self._alpha_par = self.options.alpha_par if self._chi > 0.0 else 0.0
        if self.options.alpha_par > 0.0 and self._chi == 0.0:
            logger.warning("DriftKineticMaxwellCoupling: alpha_par has no effect without polarization (chi=0).")
        # adiabatic electrons (electrostatic): K = (c2 c3 / Z) M0ad_withT, the adiabatic term (1/(Z eps^2)) n0/T0 of the
        # quasi-neutrality equation times chi = (eps kappa)^2
        self._c_ad = 0.0
        if self.adiabatic_electrons:
            eq_i = self.variables.ions.species.equation_params
            z_i = self.variables.ions.species.charge_number
            c2_i = eq_i.kappa**2 * eq_i.epsilon if self.options.c2 is None else self.options.c2
            c3_i = 1.0 / eq_i.epsilon if self.options.c3 is None else self.options.c3
            self._c_ad = c2_i * c3_i / z_i
        # M_E regular: e has an evolution equation in all directions (no constraint for lam = 0); electrostatic: also
        # with the adiabatic term
        self._regular = self._lam2 > 0.0 or self._alpha_par > 0.0 or self._c_ad > 0.0
        self._algo = self.options.algo
        if self._algo == "explicit":
            assert self._regular, (
                'algo="explicit" needs a regular M_E: lam > 0 or alpha_par > 0 (with chi > 0), got '
                f"lam**2={self._lam2}, chi={self._chi}, alpha_par={self.options.alpha_par}."
            )

        self._info = self.options.solver_params.info

        # magnetic field: B* (2-form) and B*_parallel with the total field B0 + b (b frozen in a step)
        self._b2_eq = self.projected_equil.tp.b2
        self._b2 = self._b2_eq.space.zeros()
        self._E2T = self.derham.extraction_ops["2"].transpose()
        self._curl_unit_b2 = self.projected_equil.tp.curl_unit_b2
        self._unit_b1 = self.projected_equil.tp.unit_b1
        self._absB0 = self.projected_equil.tp.absB0
        self._curl_unit_b_dot_b0 = self.projected_equil.tp.curl_unit_b_dot_b0

        self._E0T = self.derham.extraction_ops["0"].transpose()
        self._PB = getattr(self.basis_ops, "PB")
        self._B_dot_b = self.derham.V0.zeros()
        self._B_dot_b_pol = self._PB.codomain.zeros()
        self._update_b_star()

        args_fields = (
            self._b2[0]._data,
            self._b2[1]._data,
            self._b2[2]._data,
            self._curl_unit_b2[0]._data,
            self._curl_unit_b2[1]._data,
            self._curl_unit_b2[2]._data,
        )
        args_unit_b = (
            self._unit_b1[0]._data,
            self._unit_b1[1]._data,
            self._unit_b1[2]._data,
        )
        args_b_par = (
            self._B_dot_b._data,
            self._curl_unit_b_dot_b0._data,
        )

        # control variate of the E x B current: the S fillings with delta w (kernel flag), the background as FEEC matrix
        self._exb_cv = self.options.exb_weights == "control_variate"
        if self._exb_cv:
            # (also for options restored from metadata, set field by field without __post_init__)
            assert self.options.exb_current and self.options.matrix_free, (
                'exb_weights="control_variate" needs exb_current=True and matrix_free=True.'
            )
            for var in species_vars:
                assert var.species.weights_params.control_variate, (
                    'exb_weights="control_variate" needs the control variate (WeightsParameters) for all species.'
                )

        # accumulation of A_par and S (assembled, or matrix-free) and the vector j, per species
        assert xp.get_backend() != "cupy", "DriftKineticMaxwellCoupling has no CUDA kernels yet."
        self._matrix_free = self.options.matrix_free
        self._accums = []
        self._A_pars = []
        self._Ss = []
        self._A_lams = []
        self._args_accum_pres = []
        self._args_accum_posts = []
        for var in species_vars:
            particles = var.particles
            eps_s = var.species.equation_params.epsilon
            if self._matrix_free:
                # the vector, and the fillings of the matrices per marker (in the first free columns of the markers)
                column = particles.args_markers.first_free_idx
                assert particles.n_cols_aux >= 7, "matrix_free needs 7 free (auxiliary) marker columns."
                self._args_accum_pres.append((eps_s,))
                self._args_accum_posts.append(args_fields + args_unit_b + args_b_par + (column, int(self._exb_cv)))
                self._accums.append(
                    AccumulatorVector(
                        particles,
                        "Hcurl",
                        dk_maxwell_mf,
                        self.mass_ops,
                        self.domain.args_domain,
                    )
                )
                self._A_pars.append(
                    MarkerOperator(
                        particles,
                        "Hcurl",
                        marker_operator_rank1_dot,
                        self.mass_ops,
                        self.domain.args_domain,
                        (1, column),
                        symmetry="symm",
                    )
                )
                self._Ss.append(
                    MarkerOperator(
                        particles,
                        "Hcurl",
                        marker_operator_asym_dot,
                        self.mass_ops,
                        self.domain.args_domain,
                        (1, column + 4),
                        symmetry="asym",
                    )
                )
            else:
                # one matrix A_par + skew * S, skew = 2 / (dt * c3) (set in prepare_time_step)
                self._args_accum_pres.append((eps_s,))
                self._args_accum_posts.append(args_fields + args_unit_b + args_b_par)
                accum = Accumulator(
                    particles,
                    "Hcurl",
                    dk_maxwell,
                    self.mass_ops,
                    self.domain.args_domain,
                    add_vector=True,
                    symmetry=None,
                )
                self._accums.append(accum)
                self._A_lams.append(accum.operators[0])
        self._skews = [0.0] * len(species_vars)
        # the accumulation objects of the first species (ions)
        self._accum = self._accums[0]
        if self._matrix_free:
            self._A_par = self._A_pars[0]
            self._S = self._Ss[0]
        else:
            self._A_lam = self._A_lams[0]
            self._A_pars = self._A_lams

        # operators
        self._M1 = self.mass_ops.M1
        self._M2 = self.mass_ops.M2
        self._curl = self.derham.curl
        self._curl_curl = self._curl.T @ self._M2 @ self._curl if self._em else None
        self._grad = self.derham.grad
        # polarization chi (M1gyro + alpha_par M1para_MHDeq); for alpha_par = 1 the single matrix M1_MHDeq
        if self._alpha_par == 0.0:
            M_pol = self.mass_ops.M1gyro
        elif self._alpha_par == 1.0:
            M_pol = self.mass_ops.M1_MHDeq
        else:
            M_pol = self.mass_ops.M1_MHDeq + (self._alpha_par - 1.0) * self.mass_ops.M1para_MHDeq
        if self._lam2 > 0.0 and self._chi > 0.0:
            self._ME = self._lam2 * self._M1 + self._chi * M_pol
        elif self._lam2 > 0.0:
            self._ME = self._lam2 * self._M1
        else:
            self._ME = self._chi * M_pol
        # M_E for applying it (one fused mass matrix instead of one per term); the preconditioners read the weights of
        # the terms of self._ME
        self._ME_apply = fused_mass_operator(self._ME, name="M_E")
        # electrostatic: the adiabatic term K (V0) and the filter on V0
        self._K = self._c_ad * self.mass_ops.M0ad_withT if self._c_ad > 0.0 else None

        # reference density for the stiffness preconditioner, per species: density average of the parallel particle
        # matrix
        if self.options.n_ref is None:
            self._accumulate()
            ones = extracted_ones(self.derham, "1")
            ones_M = ones.inner(self.mass_ops.M1para.dot(ones))
            self._n_refs = []
            for A_par in self._A_pars:
                ones_A = ones.inner(A_par.dot(ones))
                if ones_A > 0.0 and ones_M > 0.0:
                    self._n_refs.append(ones_A / ones_M)
                else:
                    self._n_refs.append(1.0)
                    logger.warning(
                        "DriftKineticMaxwellCoupling: no positive density average of the markers, using n_ref=1."
                    )
        else:
            self._n_refs = [self.options.n_ref] * len(species_vars)
        self._n_ref = self._n_refs[0]

        # optional field filter P (after n_ref, a density average that needs the constant mode): P A P for the particle
        # matrices, P j for the currents (in _accumulate)
        fp = resolve_filter_params(self.options.filter_params, self.domain, self.mass_ops.eq_mhd, self.derham)
        if fp is not None and self._algo == "explicit":
            # also for options restored from metadata (set field by field, without __post_init__)
            raise NotImplementedError('filter_params with algo="explicit" is not supported; use algo="implicit".')
        self._filter = AccumFilter(fp, self.derham, "Hcurl") if fp is not None else None
        self._filter_b = AccumFilter(fp, self.derham, "Hdiv") if (fp is not None and self._em) else None
        self._filter_0 = AccumFilter(fp, self.derham, "H1") if (fp is not None and not self._em) else None
        # the initial e and b are filtered once (first prepare_time_step): the filtered steps keep them there
        self._initial_filtered = False
        if self._filter is not None:
            if self._matrix_free:
                self._A_pars = [FilteredOperator(A, self._filter) for A in self._A_pars]
                self._Ss = [FilteredOperator(S, self._filter) for S in self._Ss]
                self._A_par = self._A_pars[0]
                self._S = self._Ss[0]
            else:
                self._A_lams = [FilteredOperator(A, self._filter) for A in self._A_lams]
                self._A_pars = self._A_lams
                self._A_lam = self._A_lams[0]

        # E x B current with control variate: S_s = S0_s + sum_p delta w_p S_p (background from the analytical f0)
        self._S0s = None
        if self._exb_cv:
            self._S0s = [self._background_exb_matrix(var) for var in species_vars]
            S0s = self._S0s if self._filter is None else [FilteredOperator(S0, self._filter) for S0 in self._S0s]
            self._Ss = [S0 + S for S0, S in zip(S0s, self._Ss)]
            self._S = self._Ss[0]

        # preconditioner (the stiffness preconditioner depends on dt and is built in prepare_time_step)
        self._precond = self.options.precond
        if self._precond == "MassMatrixPreconditioner" and self.derham.polar_splines:
            self._precond = "PolarMassMatrixPreconditioner"
        if self._precond == "ParallelCorrection":
            self._setup_parallel_correction()
        if self._precond in (None, "StiffnessPreconditioner", "ParallelCorrection"):
            self._mass_pc = None
        else:
            pc_class = getattr(preconditioner, self._precond)
            self._mass_pc = pc_class(self._M1)

        # explicit scheme: preconditioner of the M_E solves (mass matrix of the polarization, or M1)
        if self._algo == "explicit":
            if self.derham.polar_splines:
                self._kick_pc = preconditioner.PolarMassMatrixPreconditioner(self._M1)
            elif self._chi > 0.0 and self._alpha_par > 0.0:
                self._kick_pc = preconditioner.MassMatrixPreconditioner(self.mass_ops.M1_MHDeq)
            else:
                self._kick_pc = preconditioner.MassMatrixPreconditioner(self._M1)

        # solver kwargs (the Schur operator and its solver are built in prepare_time_step)
        kwargs = self.options.solver_params.__dict__.copy()
        kwargs.pop("info")
        self._solver_kwargs = kwargs
        self._solver = None
        self._schur_dt = None
        self._projected = False

        # buffers in the spaces of e and b (polar with polar splines)
        e_space = self.variables.e.spline.vector.space
        self._e_mid = e_space.zeros()
        self._e_new = e_space.zeros()
        self._e_rhs = e_space.zeros()
        self._e_tmp = e_space.zeros()
        if self._em:
            b_space = self.variables.b.spline.vector.space
            self._b_new = b_space.zeros()
            self._b_tmp = b_space.zeros()
        else:
            v0 = self.variables.phi.spline.vector.space
            self._phi_mid = v0.zeros()
            self._phi_new = v0.zeros()
            self._phi_rhs = v0.zeros()
            self._phi_tmp = v0.zeros()
        if self._algo == "explicit":
            self._j_news = [e_space.zeros() for _ in species_vars]
            self._e_tmp2 = e_space.zeros()

        # the mid-point field on the tensor-product space, read by the pusher kernel: E1^T e_mid (e_mid itself
        # without polar splines)
        self._E1T = self.derham.extraction_ops["1"].transpose()
        self._e_mid_tp = self.derham.V1.zeros() if self.derham.polar_splines else self._e_mid

        # particle pushers: v^{n+1} = v^n + dt * c3_s * a_p . Lambda^1 e_mid, per species
        self._pushers = []
        for var, c3 in zip(species_vars, self._c3s):
            args_kernel = (
                (
                    self.derham.args_derham,
                    var.species.equation_params.epsilon,
                    self._e_mid_tp.blocks[0]._data,
                    self._e_mid_tp.blocks[1]._data,
                    self._e_mid_tp.blocks[2]._data,
                )
                + args_fields
                + args_b_par
                + (c3,)
            )
            self._pushers.append(
                Pusher(
                    var.particles,
                    push_vpar_with_efield,
                    args_kernel,
                    self.domain.args_domain,
                    alpha_in_kernel=1.0,
                    pushes_eta=False,
                )
            )
        self._pusher = self._pushers[0]

    def _background_exb_moment(self, var):
        r"""The moment :math:`m_s(\boldsymbol \eta) = \iint f_{0,s} \frac{B_0}{B^*_{\parallel,s}} \,\textrm d
        v_\parallel \textrm d \mu` of the analytical background of species ``var`` (a
        :class:`~struphy.kinetic_background.maxwellians.GyroMaxwellian2D`), with the equilibrium
        :math:`B^*_{\parallel,s} = |\mathbf B_0| + \varepsilon_s v_\parallel (\nabla \times \mathbf b_0) \cdot
        \mathbf b_0`: the :math:`\mu` integral is exact, :math:`m_s = n \langle 1/B^*_{\parallel,s} \rangle` with the
        Maxwellian average over :math:`v_\parallel` (Gauss-Hermite, 16 points); without curvature
        (:math:`(\nabla \times \mathbf b_0) \cdot \mathbf b_0 = 0` at the evaluation points) directly
        :math:`n/|\mathbf B_0|`, without quadrature. Returns a callable of the logical coordinates (any array
        shape)."""
        from struphy.kinetic_background.maxwellians import GyroMaxwellian2D

        f0 = var.particles.f0
        assert isinstance(f0, GyroMaxwellian2D), (
            f'exb_weights="control_variate" needs a GyroMaxwellian2D background, got {type(f0).__name__}.'
        )
        eq = self.mass_ops.eq_mhd
        eps_s = var.species.equation_params.epsilon
        nodes, gh_weights = xp.polynomial.hermite.hermgauss(16)

        def moment(*etas):
            shape = xp.shape(etas[0])
            flat = [xp.ravel(xp.asarray(e) * xp.ones(shape)) for e in etas]
            n = xp.asarray(f0.n(*flat))
            u_par = xp.asarray(f0.u(*flat)[0])
            vth_par = xp.asarray(f0.vth(*flat)[0])
            abs_b = xp.ravel(xp.asarray(eq.absB0(*etas)) * xp.ones(shape))
            curv = xp.ravel(xp.asarray(eq.curl_unit_b_dot_b0(*etas)) * xp.ones(shape))
            if xp.all(xp.abs(eps_s * curv) <= 1e-14 * abs_b):
                # no curvature (e.g. a slab): B*_par = |B0|, the moment is n / |B0| (no quadrature)
                return xp.reshape(n / abs_b, shape)
            avg = xp.zeros_like(abs_b)
            for x, w in zip(nodes, gh_weights):
                avg += w / (abs_b + eps_s * curv * (u_par + xp.sqrt(2.0) * vth_par * x))
            return xp.reshape(n * avg / xp.sqrt(xp.pi), shape)

        return moment

    def _background_exb_matrix(self, var):
        r"""Background part :math:`\mathbb S^{(0)}_s` of the :math:`E \times B` current matrix: the antisymmetric mass
        matrix on :math:`V^1_h` with the weight :math:`m_s \epsilon_{ijk} \hat b^1_{0,k}` (covariant components of
        :math:`\mathbf b_0`, no metric factor), :math:`\mathbf f^\top \mathbb S^{(0)}_s \mathbf e = \int m_s\,
        \mathbf F \cdot (\mathbf E \times \mathbf b_0) \,\textrm d \mathbf x`, the expectation of the marker sum
        :math:`\sum_p w_{p0} S_p` over the background :math:`f_{0,s}` (assembled once)."""
        m = self._background_exb_moment(var)
        eq = self.mass_ops.eq_mhd

        def entry(sign, k):
            return lambda *e: sign * m(*e) * eq.unit_b1(*e)[k]

        weights = [
            [None, entry(1.0, 2), entry(-1.0, 1)],
            [entry(-1.0, 2), None, entry(1.0, 0)],
            [entry(1.0, 1), entry(-1.0, 0), None],
        ]
        name = f"S0_exb_{var.species.__class__.__name__}"
        return self.mass_ops.create_weighted_mass("Hcurl", "Hcurl", weights=weights, name=name, assemble=True)

    def _update_b_star(self):
        """Total magnetic field B0 + b (2-form, in B*) and parallel field b0 . (B0 + b) (0-form, in B*_parallel) in the
        tensor-product spaces (electrostatic: B0 and |B0|)."""
        if not self._em:
            self._b2_eq.copy(out=self._b2)
            self._b2.update_ghost_regions()
            self._absB0.copy(out=self._B_dot_b)
            self._B_dot_b.update_ghost_regions()
            return
        b = self.variables.b.spline.vector
        b2 = self._E2T.dot(b, out=self._b2)
        b2 += self._b2_eq
        b2.update_ghost_regions()

        B_dot_b_pol = self._PB.dot(b, out=self._B_dot_b_pol)
        B_dot_b = self._E0T.dot(B_dot_b_pol, out=self._B_dot_b)
        B_dot_b += self._absB0
        B_dot_b.update_ghost_regions()

    def _accumulate(self):
        """Accumulate the particle matrices (or their fillings per marker) and the vectors j of all species at the
        current markers."""
        for accum, pre, post, skew in zip(self._accums, self._args_accum_pres, self._args_accum_posts, self._skews):
            if self._matrix_free:
                accum(*pre, *post)
            else:
                accum(*pre, skew, *post)
            if getattr(self, "_filter", None) is not None:
                self._filter(accum.vectors[0])

    def prepare_time_step(self, dt: float):
        """Schur operator, its preconditioner and solver for the time step ``dt``: built in the setup, rebuilt when dt
        changes. The particle matrices enter by reference (assembled, or matrix-free reading the fillings stored in
        the markers), so they are updated by the accumulation in every step. For ``lam=0`` (and
        ``initial_projection``), the first call also projects the state onto the constraint."""
        if not self._em:
            self._prepare_time_step_es(dt)
            return
        if getattr(self, "_filter", None) is not None and not self._initial_filtered:
            # the state in the range of the filter (else the removed modes of e would flip sign every step)
            self._filter(self.variables.e.spline.vector)
            self._filter_b(self.variables.b.spline.vector)
            self._initial_filtered = True
        if dt == self._schur_dt:
            return

        if self._algo == "explicit":
            # kick operator M_E + dt/4 sum_s c2_s S_s (with the E x B current: matrix-free S) and its right-hand-side
            # counterpart
            kwargs = dict(self._solver_kwargs)
            if self._exb:
                self._kick_op = self._ME_apply
                self._kick_rhs_op = self._ME_apply
                for c2, S in zip(self._c2s, self._Ss):
                    self._kick_op = self._kick_op + (dt * c2 / 4) * S
                    self._kick_rhs_op = self._kick_rhs_op - (dt * c2 / 4) * S
                self._solver = inverse(self._kick_op, "pbicgstab", pc=self._kick_pc, **kwargs)
            else:
                self._kick_op = self._ME_apply
                self._kick_rhs_op = self._ME_apply
                self._solver = inverse(self._ME_apply, "pcg", pc=self._kick_pc, **kwargs)
            self._skews = [0.0] * len(self._species_vars)  # A_lam = A_par (assembled, without the E x B current)
            self._schur_dt = dt
            return

        schur = self._ME_apply + (dt**2 * self._c1 / 4) * self._curl_curl
        if self._matrix_free:
            for c2, c3, A_par, S in zip(self._c2s, self._c3s, self._A_pars, self._Ss):
                schur = schur + (dt**2 * c2 * c3 / 4) * A_par
                if self._exb:
                    schur = schur + (dt * c2 / 2) * S
        else:
            # A_lam = A_par + skew S with skew = 2 / (dt c3): dt^2 c2 c3 / 4 A_lam = dt^2 c2 c3 / 4 A_par + dt c2 / 2 S
            self._skews = [2.0 / (dt * c3) if self._exb else 0.0 for c3 in self._c3s]
            for c2, c3, A_lam in zip(self._c2s, self._c3s, self._A_lams):
                schur = schur + (dt**2 * c2 * c3 / 4) * A_lam

        if self._precond in ("StiffnessPreconditioner", "ParallelCorrection"):
            stab_coeff = sum(dt**2 * c2 * c3 * n_ref / 4 for c2, c3, n_ref in zip(self._c2s, self._c3s, self._n_refs))
            stab = self._ME + stab_coeff * self.mass_ops.M1para
            pc = preconditioner.StiffnessPreconditioner(
                self.mass_ops,
                "curl",
                sigma=1.0,
                mid=(dt**2 * self._c1 / 4) * self._M2,
                stab=stab,
            )
            if self._precond == "ParallelCorrection":
                pc = self._parallel_correction(pc, dt, stab_coeff)
        else:
            pc = self._mass_pc

        kwargs = dict(self._solver_kwargs)
        if pc is not None:
            kwargs["pc"] = pc
        if self._filter is not None:
            # solve in the range of the filter (the Schur operator of the quasi-neutral limit is singular on the
            # parallel field of the removed modes, where the filtered particle matrices vanish); on the removed modes
            # the regular operator that the preconditioner approximates (same scale as the kept block)
            stab_coeff = sum(dt**2 * c2 * c3 * n_ref / 4 for c2, c3, n_ref in zip(self._c2s, self._c3s, self._n_refs))
            complement = self._ME_apply + stab_coeff * self.mass_ops.M1para + (dt**2 * self._c1 / 4) * self._curl_curl
            schur = ProjectedOperator(schur, self._filter, complement)
        self._solver = inverse(schur, self.options.solver, **kwargs)
        self._schur_dt = dt

        # lam = 0 and alpha_par = 0 (singular M_E): consistent initial state, once (in the setup, before the initial
        # data are saved)
        if not self._regular and self.options.initial_projection and not self._projected:
            self._project_onto_constraint(dt)
            self._projected = True

    def _set_e_from_phi(self, phi, out):
        """out = -G phi (with updated ghost regions; collective)."""
        out = self._grad.dot(phi, out=out)
        out *= -1.0
        out.update_ghost_regions()
        return out

    def _es_precond(self, mid):
        """Stiffness preconditioner of G^T mid G (+ K) in V0 (electrostatic version); without adiabatic term sigma only
        regularizes it (constants in the kernel, or Dirichlet walls)."""
        if self._precond is None:
            return None
        if self._K is not None:
            sigma, stab = self._c_ad, "M0ad_withT"
        else:
            sigma, stab = 1e-4, None
        return preconditioner.StiffnessPreconditioner(self.mass_ops, "grad", sigma=sigma, mid=mid, stab=stab)

    def _prepare_time_step_es(self, dt: float):
        """Electrostatic version of :meth:`prepare_time_step`: the operators of the implicit (or explicit) step in
        V0, G^T (...) G (+ K), their preconditioner and solver."""
        phi = self.variables.phi.spline.vector
        if not self._initial_filtered:
            # the state in the range of the filter, and e = -G phi
            if self._filter_0 is not None:
                self._filter_0(phi)
            self._set_e_from_phi(phi, self.variables.e.spline.vector)
            self._initial_filtered = True
        if dt == self._schur_dt:
            return
        G = self._grad
        kwargs = dict(self._solver_kwargs)

        if self._algo == "explicit":
            kick = self._ME_apply
            kick_rhs = self._ME_apply
            if self._exb:
                for c2, S in zip(self._c2s, self._Ss):
                    kick = kick + (dt * c2 / 4) * S
                    kick_rhs = kick_rhs - (dt * c2 / 4) * S
            op, rhs_op = G.T @ kick @ G, G.T @ kick_rhs @ G
            if self._K is not None:
                op, rhs_op = op + self._K, rhs_op + self._K
            self._kick_rhs_op0 = rhs_op
            pc = self._es_precond(self._ME)
            if pc is not None:
                kwargs["pc"] = pc
            self._solver = inverse(op, "pbicgstab" if self._exb else "pcg", **kwargs)
            self._skews = [0.0] * len(self._species_vars)
            self._schur_dt = dt
            return

        schur = self._ME_apply
        if self._matrix_free:
            for c2, c3, A_par, S in zip(self._c2s, self._c3s, self._A_pars, self._Ss):
                schur = schur + (dt**2 * c2 * c3 / 4) * A_par
                if self._exb:
                    schur = schur + (dt * c2 / 2) * S
        else:
            self._skews = [2.0 / (dt * c3) if self._exb else 0.0 for c3 in self._c3s]
            for c2, c3, A_lam in zip(self._c2s, self._c3s, self._A_lams):
                schur = schur + (dt**2 * c2 * c3 / 4) * A_lam
        op = G.T @ schur @ G
        if self._K is not None:
            op = op + self._K
        stab_coeff = sum(dt**2 * c2 * c3 * n_ref / 4 for c2, c3, n_ref in zip(self._c2s, self._c3s, self._n_refs))
        pc = self._es_precond(self._ME + stab_coeff * self.mass_ops.M1para)
        if pc is not None:
            kwargs["pc"] = pc
        if self._filter_0 is not None:
            # solve in the range of the filter, with the regular FEEC analog on the removed modes
            complement = G.T @ (self._ME_apply + stab_coeff * self.mass_ops.M1para) @ G
            if self._K is not None:
                complement = complement + self._K
            op = ProjectedOperator(op, self._filter_0, complement)
        self._solver = inverse(op, self.options.solver, **kwargs)
        self._schur_dt = dt

        # lam = alpha_par = 0 without adiabatic term: consistent initial velocities (as in the electromagnetic version)
        if not self._regular and self.options.initial_projection and not self._projected:
            self._project_onto_constraint(dt)
            self._projected = True

    def _setup_parallel_correction(self):
        """The map Pi: psi -> Pi^1(psi b0) from V0 to V1 of the parallel correction and the Kronecker approximations of
        Pi and of the gradient (they do not depend on dt)."""
        from struphy.feec.kronecker_block import basis_projection_operator, derivative_operator

        if self.derham.polar_splines:
            raise NotImplementedError('precond="ParallelCorrection" is not implemented for polar splines.')
        eq = self.mass_ops.eq_mhd
        self._Pi_par = self.basis_ops.create_basis_op(
            [[eq.unit_b1_1], [eq.unit_b1_2], [eq.unit_b1_3]], "H1", "Hcurl", assemble=True, name="Pi_psi_b0"
        )
        self._Pi_par_T = self._Pi_par.T
        self._kron_Pi_par = basis_projection_operator(self._Pi_par, self.derham)
        self._kron_grad = derivative_operator(self.derham, "grad")

    def _parallel_correction(self, P0, dt: float, stab_coeff: float):
        r"""The parallel correction P0 + Pi K Pi^T of the preconditioner P0, with K the Kronecker approximation of the
        inverse of Pi^T S Pi ~ dt^2/4 (c1 G^T M1perp G + sum_s c2_s c3_s n_s M0) + Pi^T M_E Pi (see the class
        docstring)."""
        K = preconditioner.StiffnessPreconditioner(
            self.mass_ops,
            [self._kron_grad, self._kron_Pi_par],
            sigma=stab_coeff,
            mid=[(dt**2 * self._c1 / 4) * self.mass_ops.M1perp, self._ME],
            mid_offdiagonal=True,
        )
        if self.options.parallel_inner_iters > 0:
            # inner pcg on the parallel Galerkin operator of the (marker-free) model Schur operator, preconditioned
            # with K, to a relative tolerance
            # the mass matrices of S_m fused into one (M_E + stab_coeff M1para), plus the curl-curl operator
            S_mass = fused_mass_operator(self._ME_apply + stab_coeff * self.mass_ops.M1para, name="M_E_par")
            S_model = S_mass + (dt**2 * self._c1 / 4) * self._curl_curl
            G = self._Pi_par_T @ S_model @ self._Pi_par
            K = preconditioner.InexactInverse(
                G, pc=K, rtol=self.options.parallel_inner_tol, maxiter=self.options.parallel_inner_iters
            )
        return preconditioner.AuxiliarySpacePreconditioner(P0, [(self._Pi_par, self._Pi_par_T, K)])

    def energies(self) -> tuple[float, float, float]:
        r"""The three parts :math:`\frac{1}{2} \mathbf e^\top \mathbb M_E \mathbf e` (displacement and polarization),
        :math:`\frac{c_1}{2} \mathbf b^\top \mathbb M_2 \mathbf b` and
        :math:`\sum_s \frac{c_{2,s}}{c_{3,s}} \sum_{p \in s} w_{p0} (v_{\parallel,p}^2/2 + \mu_p
        |B_0|(\boldsymbol \eta_p))` (initial full-f weights, also with the control variate) of the energy
        :meth:`energy` (summed over all MPI ranks; a collective operation)."""
        e = self.variables.e.spline.vector
        b = self.variables.b.spline.vector if self._em else None

        energy_f = 0.0
        for var, c2, c3 in zip(self._species_vars, self._c2s, self._c3s):
            energy_f += c2 / c3 * self._kinetic_sum(var.particles)

        energy_e = 0.5 * e.inner(self._ME_apply.dot(e, out=self._e_tmp))
        if not self._em:
            # electrostatic: no magnetic energy; the adiabatic energy (1/2) phi^T K phi in the field part
            if self._K is not None:
                phi = self.variables.phi.spline.vector
                energy_e += 0.5 * phi.inner(self._K.dot(phi, out=self._phi_tmp))
            return energy_e, 0.0, energy_f
        energy_b = self._c1 / 2 * b.inner(self._M2.dot(b, out=self._b_tmp))
        return energy_e, energy_b, energy_f

    def _kinetic_sum(self, particles) -> float:
        """:math:`\\sum_p w_{p0} (v_{\\parallel,p}^2/2 + \\mu_p |B_0|)` of one species with the initial full-f weights
        (marker column ``w0``, equal to the simulation weights without control variate), summed over all MPI ranks and
        clones (a collective operation)."""
        particles.save_magnetic_background_energy()
        valid = particles.valid_mks
        markers = particles.markers
        w0_idx = particles.index["w0"]
        kinetic = xp.array(
            [
                xp.sum(
                    markers[w0_idx, valid]
                    * (0.5 * markers[3, valid] ** 2 + markers[particles.first_diagnostics_idx, valid])
                )
            ]
        )
        if self.derham.comm is not None:
            self.derham.comm.Allreduce(MPI.IN_PLACE, kinetic, op=MPI.SUM)
        if particles.clone_config is not None:
            particles.clone_config.inter_comm.Allreduce(MPI.IN_PLACE, kinetic, op=MPI.SUM)
        return float(kinetic[0])

    def energy(self) -> float:
        r"""The energy :math:`H = \frac{1}{2} \mathbf e^\top \mathbb M_E \mathbf e + \frac{c_1}{2} \mathbf b^\top
        \mathbb M_2 \mathbf b + \sum_s \frac{c_{2,s}}{c_{3,s}} \sum_{p \in s} w_{p0} (v_{\parallel,p}^2/2
        + \mu_p |B_0|(\boldsymbol \eta_p))` with the initial full-f weights, conserved by the propagator (with the
        control variate up to the noise of the background current; summed over all MPI ranks; a collective
        operation)."""
        return sum(self.energies())

    def _subtract_currents(self, rhs, js):
        """rhs -= sum_s c2_s j_s (with the buffer _e_tmp2 for the scaled currents)."""
        for c2, j in zip(self._c2s, js):
            cj = j.copy(out=self._e_tmp2)
            cj *= c2
            rhs -= cj
        return rhs

    def _mid_point_field(self, dt: float):
        """Accumulate at the current markers and solve the Schur system for the mid-point field (into ``_e_mid``,
        with updated ghost regions, which the pusher kernels read)."""
        en = self.variables.e.spline.vector
        bn = self.variables.b.spline.vector if self._em else None

        # B*_parallel with b^n, then A_par, S (or their fillings per marker) and j of all species
        self._update_b_star()
        self._accumulate()

        # rhs = M_E e^n + dt/2 (c1 C^T M2 b^n - sum_s c2_s j_s)
        if self._em:
            rhs = self._curl.T.dot(self._M2.dot(bn, out=self._b_tmp), out=self._e_rhs)
            rhs *= self._c1
        else:
            rhs = self._e_rhs
            rhs *= 0.0
        for c2, accum in zip(self._c2s, self._accums):
            accum.vectors[0].copy(out=self._e_tmp)
            self._e_tmp *= c2
            rhs -= self._e_tmp
        rhs *= dt / 2
        rhs += self._ME_apply.dot(en, out=self._e_tmp)
        if self._filter is not None:
            self._filter(rhs)

        if not self._em:
            # weak gradient form: G^T S G phi_mid (+ K phi_mid) = -G^T rhs (+ K phi^n), e_mid = -G phi_mid
            phin = self.variables.phi.spline.vector
            rhs0 = self._grad.T.dot(rhs, out=self._phi_rhs)
            rhs0 *= -1.0
            if self._K is not None:
                rhs0 += self._K.dot(phin, out=self._phi_tmp)
            if self._filter_0 is not None:
                self._filter_0(rhs0)
            phi_mid = self._solver.dot(rhs0, out=self._phi_mid)
            if self._filter_0 is not None:
                self._filter_0(phi_mid)
            phi_mid.update_ghost_regions()
            e_mid = self._set_e_from_phi(phi_mid, self._e_mid)
            if self._e_mid_tp is not e_mid:
                self._E1T.dot(e_mid, out=self._e_mid_tp)
                self._e_mid_tp.update_ghost_regions()
            return e_mid, self._solver._info

        e_mid = self._solver.dot(rhs, out=self._e_mid)
        if self._filter is not None:
            self._filter(e_mid)
        e_mid.update_ghost_regions()
        if self._e_mid_tp is not e_mid:
            self._E1T.dot(e_mid, out=self._e_mid_tp)
            self._e_mid_tp.update_ghost_regions()
        return e_mid, self._solver._info

    def _project_onto_constraint(self, dt: float):
        """For lam = 0: replace (b, V) (electrostatic version: V) by the mid-point state of one step, which satisfies
        the constraint of the quasi-neutral limit exactly. The electric field (and the potential) is kept."""
        e_mid, _ = self._mid_point_field(dt)

        # b_mid = b^n - dt/2 C e_mid, v_mid = v^n + dt/2 c3_s a_p . Lambda^1 e_mid
        if self._em:
            bn = self.variables.b.spline.vector
            b_new = self._curl.dot(e_mid, out=self._b_new)
            b_new *= -dt / 2
            b_new += bn
        for pusher in self._pushers:
            pusher(dt / 2)
        # control variate: weights of the projected velocities (else the next step sees a stale current)
        self._update_weights()
        if self._em:
            self.update_feec_variables(b=b_new)
        logger.info("DriftKineticMaxwellCoupling: projected the initial state onto the constraint (lam = 0).")

    def _kick(self, dt: float, e_in, b, js, out):
        """Half kick of the explicit scheme:
        (M_E + dt/4 sum_s c2_s S_s) out = (M_E - dt/4 sum_s c2_s S_s) e_in + dt/2 (c1 C^T M2 b - sum_s c2_s j_s)."""
        rhs = self._curl.T.dot(self._M2.dot(b, out=self._b_tmp), out=self._e_rhs)
        rhs *= self._c1
        rhs = self._subtract_currents(rhs, js)
        rhs *= dt / 2
        rhs += self._kick_rhs_op.dot(e_in, out=self._e_tmp)
        out = self._solver.dot(rhs, out=out)
        out.update_ghost_regions()
        return out, dict(self._solver._info)

    def _explicit_step(self, dt: float):
        """Stormer-Verlet step (algo="explicit"), with a_p and S frozen at the beginning of the step."""
        en = self.variables.e.spline.vector
        bn = self.variables.b.spline.vector

        # B*_parallel with b^n, then A_par (and S, matrix-free) and j(V^n) of all species
        self._update_b_star()
        self._accumulate()
        js = [accum.vectors[0] for accum in self._accums]

        # half kick: e^{n+1/2} (into e_mid, read by the pusher kernels)
        e_half, info_1 = self._kick(dt, en, bn, js, out=self._e_mid)
        if self._e_mid_tp is not e_half:
            self._E1T.dot(e_half, out=self._e_mid_tp)
            self._e_mid_tp.update_ghost_regions()

        # drift of b: b^{n+1} = b^n - dt C e^{n+1/2}
        b_new = self._curl.dot(e_half, out=self._b_new)
        b_new *= -dt
        b_new += bn

        # j_s(V^{n+1}) = j_s(V^n) + dt c3_s A_par,s e^{n+1/2} (fixed positions and a_p): the currents after the
        # velocity drift, without pushing yet
        j_news = []
        for c3, A_par, j, j_new in zip(self._c3s, self._A_pars, js, self._j_news):
            j_new = A_par.dot(e_half, out=j_new)
            j_new *= dt * c3
            j_new += j
            j_news.append(j_new)

        # half kick: e^{n+1} (before the push: the pushers overwrite the auxiliary marker columns that hold the
        # matrix-free fillings of A_par and S)
        e_new, info_2 = self._kick(dt, e_half, b_new, j_news, out=self._e_new)

        # drift of the velocities: v^{n+1} = v^n + dt c3_s a_p . Lambda^1 e^{n+1/2} (e^{n+1/2} is still in e_mid)
        for pusher in self._pushers:
            pusher(dt)
        info = dict(info_2)
        info["niter"] = info_1["niter"] + info_2["niter"]
        info["success"] = info_1["success"] and info_2["success"]
        return e_new, b_new, info

    def _kick_es(self, dt: float, phi_in, js, out):
        """Half kick of the explicit scheme in weak gradient form (electrostatic):
        (G^T (M_E + dt/4 S) G + K) out = (G^T (M_E - dt/4 S) G + K) phi_in + dt/2 G^T sum_s c2_s j_s."""
        cj = self._e_rhs
        cj *= 0.0
        for c2, j in zip(self._c2s, js):
            cj.mul_iadd(c2, j)
        rhs0 = self._grad.T.dot(cj, out=self._phi_rhs)
        rhs0 *= dt / 2
        rhs0 += self._kick_rhs_op0.dot(phi_in, out=self._phi_tmp)
        out = self._solver.dot(rhs0, out=out)
        out.update_ghost_regions()
        return out, dict(self._solver._info)

    def _explicit_step_es(self, dt: float):
        """Stormer-Verlet step in weak gradient form (electrostatic, algo="explicit")."""
        phin = self.variables.phi.spline.vector
        self._update_b_star()
        self._accumulate()
        js = [accum.vectors[0] for accum in self._accums]

        phi_half, info_1 = self._kick_es(dt, phin, js, out=self._phi_mid)
        e_half = self._set_e_from_phi(phi_half, self._e_mid)
        if self._e_mid_tp is not e_half:
            self._E1T.dot(e_half, out=self._e_mid_tp)
            self._e_mid_tp.update_ghost_regions()

        j_news = []
        for c3, A_par, j, j_new in zip(self._c3s, self._A_pars, js, self._j_news):
            j_new = A_par.dot(e_half, out=j_new)
            j_new *= dt * c3
            j_new += j
            j_news.append(j_new)

        phi_new, info_2 = self._kick_es(dt, phi_half, j_news, out=self._phi_new)
        for pusher in self._pushers:
            pusher(dt)
        info = dict(info_2)
        info["niter"] = info_1["niter"] + info_2["niter"]
        info["success"] = info_1["success"] and info_2["success"]
        return phi_new, info

    def _call_es(self, dt):
        """Electrostatic step: phi^{n+1}, e^{n+1} = -G phi^{n+1} and the parallel velocities (collective)."""
        if self._algo == "explicit":
            phi_new, info = self._explicit_step_es(dt)
        else:
            phin = self.variables.phi.spline.vector
            _, info = self._mid_point_field(dt)
            phi_new = self._phi_mid.copy(out=self._phi_new)
            phi_new *= 2.0
            phi_new -= phin
            for pusher in self._pushers:
                pusher(dt)
        self._update_weights()
        e_new = self._set_e_from_phi(phi_new, self._e_new)
        diffs = self.update_feec_variables(e=e_new, phi=phi_new)
        if self._info and MPI.COMM_WORLD.Get_rank() == 0:
            logger.info(f"Status     for DriftKineticMaxwellCoupling: {info['success']}")
            logger.info(f"Iterations for DriftKineticMaxwellCoupling: {info['niter']}")
            logger.info(f"Maxdiff phi for DriftKineticMaxwellCoupling: {diffs['phi']}")
            logger.info("")

    def _update_weights(self):
        """Control variate: update the weights of all species that have one."""
        for var in self._species_vars:
            if var.species.weights_params.control_variate:
                var.particles.update_weights()

    @profile
    def __call__(self, dt):
        # Schur operator (or the kick solver) for the current time step (no-op unless dt changed since the setup)
        self.prepare_time_step(dt)
        if not self._em:
            self._call_es(dt)
            return

        en = self.variables.e.spline.vector
        bn = self.variables.b.spline.vector

        if self._algo == "explicit":
            e_new, b_new, info = self._explicit_step(dt)
            self._update_weights()
            diffs = self.update_feec_variables(e=e_new, b=b_new)
            if self._info and MPI.COMM_WORLD.Get_rank() == 0:
                logger.info(f"Status     for DriftKineticMaxwellCoupling: {info['success']}")
                logger.info(f"Iterations for DriftKineticMaxwellCoupling: {info['niter']}")
                logger.info(f"Maxdiff e  for DriftKineticMaxwellCoupling: {diffs['e']}")
                logger.info(f"Maxdiff b  for DriftKineticMaxwellCoupling: {diffs['b']}")
                logger.info("")
            return

        # mid-point field
        e_mid, info = self._mid_point_field(dt)

        # new b coeffs: b^{n+1} = b^n - dt C e_mid
        b_new = self._curl.dot(e_mid, out=self._b_new)
        b_new *= -dt
        b_new += bn

        # new e coeffs: Crank-Nicolson (M_E = lam^2 M1 + chi M_pol is nonzero, so e carries energy also for lam = 0)
        e_new = e_mid.copy(out=self._e_new)
        e_new *= 2.0
        e_new -= en

        # update parallel velocities with e_mid
        for pusher in self._pushers:
            pusher(dt)

        # update weights
        self._update_weights()

        # write new coeffs into self.variables
        diffs = self.update_feec_variables(e=e_new, b=b_new)

        if self._info and MPI.COMM_WORLD.Get_rank() == 0:
            logger.info(f"Status     for DriftKineticMaxwellCoupling: {info['success']}")
            logger.info(f"Iterations for DriftKineticMaxwellCoupling: {info['niter']}")
            logger.info(f"Maxdiff e  for DriftKineticMaxwellCoupling: {diffs['e']}")
            logger.info(f"Maxdiff b  for DriftKineticMaxwellCoupling: {diffs['b']}")
            logger.info("")
