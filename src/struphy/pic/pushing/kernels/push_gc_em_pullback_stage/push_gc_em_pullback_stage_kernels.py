"Pusher kernel for gyro-center (5D) dynamics with the potentials phi and A_par in mixed variables."

from numpy import empty, shape
from pyccel.decorators import stack_array

import struphy.geometry.evaluation_kernels as evaluation_kernels
import struphy.kernel_arguments.pusher_args_kernels as pusher_args_kernels  # do not remove; needed to identify dependencies
import struphy.linear_algebra.linalg_kernels as linalg_kernels
import struphy.pic.pushing.pusher_utilities_kernels as pusher_utilities_kernels
from struphy.bsplines.evaluation_kernels_3d import (
    eval_0form_spline_mpi,
    eval_1form_spline_mpi,
    eval_2form_spline_mpi,
    get_spans,
)
from struphy.kernel_arguments.pusher_args_kernels import DerhamArguments, DomainArguments, MarkerArguments


@stack_array("dfm", "unit_b1", "e_star", "tmp", "b_star", "exb", "k")
def push_gc_em_pullback_stage(
    dt: float,
    stage: int,
    args_markers: "MarkerArguments",
    args_domain: "DomainArguments",
    args_derham: "DerhamArguments",
    epsilon: float,
    b2_1: "float[:,:,:]",
    b2_2: "float[:,:,:]",
    b2_3: "float[:,:,:]",
    curl_unit_b2_1: "float[:,:,:]",
    curl_unit_b2_2: "float[:,:,:]",
    curl_unit_b2_3: "float[:,:,:]",
    unit_b1_1: "float[:,:,:]",
    unit_b1_2: "float[:,:,:]",
    unit_b1_3: "float[:,:,:]",
    grad_b_1: "float[:,:,:]",
    grad_b_2: "float[:,:,:]",
    grad_b_3: "float[:,:,:]",
    abs_b0: "float[:,:,:]",
    curl_unit_b_dot_b0: "float[:,:,:]",
    grad_phi_1: "float[:,:,:]",
    grad_phi_2: "float[:,:,:]",
    grad_phi_3: "float[:,:,:]",
    grad_a_s_1: "float[:,:,:]",
    grad_a_s_2: "float[:,:,:]",
    grad_a_s_3: "float[:,:,:]",
    a_h: "float[:,:,:]",
    grad_a_h_1: "float[:,:,:]",
    grad_a_h_2: "float[:,:,:]",
    grad_a_h_3: "float[:,:,:]",
    dt_a_s: "float[:,:,:]",
    a: "float[:]",
    b: "float[:]",
    c: "float[:]",
):
    r"""Single stage of an s-stage explicit Runge-Kutta scheme for the guiding-center equations of motion in the
    mixed variables :math:`(\boldsymbol \eta, p_\parallel)`, :math:`p_\parallel = v_\parallel + A^h_\parallel / \varepsilon`,

    .. math::

        \left\{
            \begin{aligned}
                \frac{\textnormal d \boldsymbol \eta_p}{\textnormal d t} &= \frac{1}{\sqrt g\, \hat B^*_\parallel}
                \left[ \left( p_{\parallel,p} - \frac{\hat A^h_\parallel}{\varepsilon} \right) \hat{\mathbf B}^{*2}
                + \hat{\mathbf E}^{*1} \times \hat{\mathbf b}^1_0 \right] (\boldsymbol \eta_p) \,,
                \\
                \frac{\textnormal d p_{\parallel,p}}{\textnormal d t} &= \frac{1}{\varepsilon} \left[
                \frac{\hat{\mathbf B}^{*2} \cdot \hat{\mathbf E}^{*1}}{\sqrt g\, \hat B^*_\parallel}
                - \partial_t \hat A^s_\parallel \right] (\boldsymbol \eta_p) \,,
            \end{aligned}
        \right.

    where

    .. math::

        \hat{\mathbf E}^{*1} = - \hat \nabla \hat \phi - \varepsilon \mu_p \hat \nabla \hat B
        + p_{\parallel,p} \hat \nabla \hat A^h_\parallel \,,\qquad
        \hat{\mathbf B}^{*2} = \hat{\mathbf B}^2 + \varepsilon p_{\parallel,p} \hat \nabla \times \hat{\mathbf b}^1_0
        + \hat \nabla \hat A^s_\parallel \times \hat{\mathbf b}^1_0 \,,\qquad
        \hat B^*_\parallel = \hat B + \varepsilon p_{\parallel,p} \widehat{\left[(\nabla \times \mathbf b_0)
        \cdot \mathbf b_0\right]}\,,

    for each marker :math:`p` in markers array. The cross product of two 1-forms is the 2-form of the cross product
    of the vector fields, and :math:`\hat{\mathbf b}^1_0 \cdot (\hat \nabla \hat A^s_\parallel \times
    \hat{\mathbf b}^1_0) = 0`: the magnetic perturbation does not change :math:`\hat B^*_\parallel`. The gradients are
    passed as 1-form (V1) coefficients, :math:`\partial_t \hat A^s_\parallel` as 0-form (V0) coefficients.
    """

    # allocate metric coeffs
    dfm = empty((3, 3), dtype=float)

    # containers for fields
    unit_b1 = empty(3, dtype=float)
    e_star = empty(3, dtype=float)
    tmp = empty(3, dtype=float)
    b_star = empty(3, dtype=float)
    exb = empty(3, dtype=float)

    # intermediate k-vector
    k = empty(3, dtype=float)

    # get marker arguments
    markers = args_markers.markers
    n_markers = args_markers.n_markers
    mu_idx = args_markers.mu_idx
    first_pusher_idx = args_markers.first_pusher_idx
    first_free_idx = args_markers.first_free_idx

    # get number of stages
    n_stages = shape(b)[0]

    if stage == n_stages - 1:
        last = 1.0
    else:
        last = 0.0

    for ip in range(n_markers):
        # check if marker is a hole
        if markers[first_pusher_idx, ip] == -1.0:
            continue

        eta1 = markers[0, ip]
        eta2 = markers[1, ip]
        eta3 = markers[2, ip]
        u = markers[3, ip]
        mu = markers[mu_idx, ip]

        # evaluate Jacobian, result in dfm
        evaluation_kernels.df(
            eta1,
            eta2,
            eta3,
            args_domain,
            dfm,
        )

        det_df = linalg_kernels.det(dfm)

        # spline evaluation
        span1, span2, span3 = get_spans(eta1, eta2, eta3, args_derham)

        # unit vector b0 (1-form)
        eval_1form_spline_mpi(span1, span2, span3, args_derham, unit_b1_1, unit_b1_2, unit_b1_3, unit_b1)

        # E* = - grad phi - epsilon mu grad B + p_par grad A^h (1-form)
        eval_1form_spline_mpi(span1, span2, span3, args_derham, grad_b_1, grad_b_2, grad_b_3, e_star)
        e_star *= -epsilon * mu

        eval_1form_spline_mpi(span1, span2, span3, args_derham, grad_phi_1, grad_phi_2, grad_phi_3, tmp)
        e_star -= tmp

        eval_1form_spline_mpi(span1, span2, span3, args_derham, grad_a_h_1, grad_a_h_2, grad_a_h_3, tmp)
        e_star += u * tmp

        # B* = B0 + epsilon p_par curl b0 + grad A^s x b0 (2-form)
        eval_2form_spline_mpi(span1, span2, span3, args_derham, curl_unit_b2_1, curl_unit_b2_2, curl_unit_b2_3, b_star)
        b_star *= epsilon * u

        eval_2form_spline_mpi(span1, span2, span3, args_derham, b2_1, b2_2, b2_3, tmp)
        b_star += tmp

        eval_1form_spline_mpi(span1, span2, span3, args_derham, grad_a_s_1, grad_a_s_2, grad_a_s_3, tmp)
        linalg_kernels.cross(tmp, unit_b1, exb)
        b_star += exb

        # sqrt(g) B*_parallel
        b_star_parallel = eval_0form_spline_mpi(span1, span2, span3, args_derham, curl_unit_b_dot_b0)
        b_star_parallel *= epsilon * u
        b_star_parallel += eval_0form_spline_mpi(span1, span2, span3, args_derham, abs_b0)
        b_star_parallel *= det_df

        # physical parallel velocity v = p_par - A^h / epsilon
        v = u - eval_0form_spline_mpi(span1, span2, span3, args_derham, a_h) / epsilon

        # k for eta: (v B* + E* x b0) / (sqrt(g) B*_par)
        linalg_kernels.cross(e_star, unit_b1, exb)
        k[:] = (v * b_star + exb) / b_star_parallel

        # k for p_par: (B* . E* / (sqrt(g) B*_par) - d_t A^s) / epsilon
        k_u = linalg_kernels.scalar_dot(b_star, e_star) / b_star_parallel
        k_u -= eval_0form_spline_mpi(span1, span2, span3, args_derham, dt_a_s)
        k_u /= epsilon

        # accumulation for last stage and update of positions (regular at a pole)
        pusher_utilities_kernels.update_position_stage(ip, k, dt, a[stage], b[stage], last, args_markers)

        # same for p_par
        markers[first_free_idx + 3, ip] += dt * b[stage] * k_u
        markers[3, ip] = (
            markers[first_pusher_idx + 3, ip] + dt * a[stage] * k_u + last * markers[first_free_idx + 3, ip]
        )

        # apply kinetic boundary conditions
        pusher_utilities_kernels.apply_kinetic_bc_marker(ip, args_markers, args_domain, False)
