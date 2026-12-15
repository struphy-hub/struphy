"Accumulation kernel of the implicit parallel coupling of drift-kinetic species with phi and A_par."

from numpy import empty, floor
from pyccel.decorators import stack_array

import struphy.bsplines.bsplines_kernels as bsplines_kernels
import struphy.geometry.evaluation_kernels as evaluation_kernels
import struphy.kernel_arguments.pusher_args_kernels as pusher_args_kernels  # do not remove; needed to identify dependencies
import struphy.linear_algebra.linalg_kernels as linalg_kernels
from struphy.bsplines.evaluation_kernels_3d import eval_0form_spline_mpi, eval_2form_spline_mpi, get_spans
from struphy.kernel_arguments.pusher_args_kernels import DerhamArguments, DomainArguments, MarkerArguments


@stack_array("dfm", "b2", "b_star")
def dk_parallel_implicit(
    args_markers: "MarkerArguments",
    args_derham: "DerhamArguments",
    args_domain: "DomainArguments",
    vec_phi: "float[:,:,:]",
    vec_b: "float[:,:,:]",
    mode: "int",
    x_phi: "float[:,:,:]",
    x_b: "float[:,:,:]",
    half_dt: float,
    epsilon: float,
    mass: float,
    column: "int",
    b2_1: "float[:,:,:]",
    b2_2: "float[:,:,:]",
    b2_3: "float[:,:,:]",
    curl_unit_b2_1: "float[:,:,:]",
    curl_unit_b2_2: "float[:,:,:]",
    curl_unit_b2_3: "float[:,:,:]",
    abs_b0: "float[:,:,:]",
    curl_unit_b_dot_b0: "float[:,:,:]",
):
    r"""Accumulation kernel of
    :class:`~struphy.propagators.drift_kinetic_parallel_implicit.DriftKineticParallelImplicit`, evaluated at the
    mid-point :math:`\bar{\boldsymbol \eta}_p = (\boldsymbol \eta^n_p + \boldsymbol \eta^*_p)/2` of the initial
    position (buffer columns of the pusher) and the predicted position (positions, with the periodic shifts).

    With the parallel direction :math:`\mathbf c_p = \hat{\mathbf B}^{*2} / (\sqrt g\, \hat B^*_\parallel)` (logical
    components, at the mid-point and the initial velocity), the derivative :math:`g_{p,i} = \mathbf c_p \cdot
    \hat\nabla \Lambda^0_i(\bar{\boldsymbol \eta}_p)` and :math:`L_{p,i} = \Lambda^0_i(\bar{\boldsymbol \eta}_p)`,
    it accumulates into the two V0 vectors

    .. math::

        \textnormal{vec\_phi}_i = \sum_p f_p\, \frac{\Delta t}{2}\, g_{p,i}\,,\qquad
        \textnormal{vec\_b}_i = \sum_p f_p\, L_{p,i}\,,

    with

    - ``mode=0`` (right-hand side): :math:`f_p = \frac{m_s}{\varepsilon_s} w_p v^n_{\parallel,p}` with the
      simulation weights (:math:`w_p`, or :math:`\delta w_p` with the control variate); also stores
      :math:`\mathbf c_p` in the columns ``column`` to ``column + 2`` and :math:`\bar{\boldsymbol \eta}_p` in
      ``column + 3`` to ``column + 5``;
    - ``mode=1`` (matrix-vector product): :math:`f_p = \frac{m_s}{\varepsilon_s^2} w_{p0}\, s_p` with
      :math:`s_p = \frac{\Delta t}{2} \mathbf g_p \cdot \mathbf x_\phi + \mathbf L_p \cdot \mathbf x_b` and the
      initial full-f weights :math:`w_{p0}`, i.e. the marker part :math:`H^\top D H \mathbf x` of the operator of the
      implicit step, read from the stored columns.
    """

    markers = args_markers.markers
    weight_idx = args_markers.weight_idx
    first_pusher_idx = args_markers.first_pusher_idx
    first_shift_idx = args_markers.first_shift_idx

    dfm = empty((3, 3), dtype=float)
    b2 = empty(3, dtype=float)
    b_star = empty(3, dtype=float)

    pn1 = args_derham.pn[0]
    pn2 = args_derham.pn[1]
    pn3 = args_derham.pn[2]
    n1 = empty(pn1 + 1, dtype=float)
    n2 = empty(pn2 + 1, dtype=float)
    n3 = empty(pn3 + 1, dtype=float)
    d1 = empty(pn1 + 1, dtype=float)
    d2 = empty(pn2 + 1, dtype=float)
    d3 = empty(pn3 + 1, dtype=float)
    starts = args_derham.starts

    for ip in range(args_markers.n_markers):
        # only do something if particle is a "true" particle (i.e. not a hole)
        if markers[0, ip] == -1.0:
            continue

        if mode == 0:
            # mid-point of the initial and the predicted (unwrapped) position
            eta1 = 0.5 * (markers[first_pusher_idx, ip] + markers[0, ip] + markers[first_shift_idx, ip])
            eta2 = 0.5 * (markers[first_pusher_idx + 1, ip] + markers[1, ip] + markers[first_shift_idx + 1, ip])
            eta3 = 0.5 * (markers[first_pusher_idx + 2, ip] + markers[2, ip] + markers[first_shift_idx + 2, ip])
            eta1 = eta1 - floor(eta1)
            eta2 = eta2 - floor(eta2)
            eta3 = eta3 - floor(eta3)
            v = markers[first_pusher_idx + 3, ip]

            span1, span2, span3 = get_spans(eta1, eta2, eta3, args_derham)

            # c = B* / (sqrt(g) B*_par) with B* = B0 + b + epsilon v curl b0 (2-form) at the initial velocity
            evaluation_kernels.df(eta1, eta2, eta3, args_domain, dfm)
            det_df = linalg_kernels.det(dfm)
            eval_2form_spline_mpi(span1, span2, span3, args_derham, b2_1, b2_2, b2_3, b2)
            eval_2form_spline_mpi(
                span1, span2, span3, args_derham, curl_unit_b2_1, curl_unit_b2_2, curl_unit_b2_3, b_star
            )
            b_star *= epsilon * v
            b_star += b2
            b_star_parallel = eval_0form_spline_mpi(span1, span2, span3, args_derham, curl_unit_b_dot_b0)
            b_star_parallel *= epsilon * v
            b_star_parallel += eval_0form_spline_mpi(span1, span2, span3, args_derham, abs_b0)
            b_star_parallel *= det_df

            c1 = b_star[0] / b_star_parallel
            c2 = b_star[1] / b_star_parallel
            c3 = b_star[2] / b_star_parallel

            markers[column, ip] = c1
            markers[column + 1, ip] = c2
            markers[column + 2, ip] = c3
            markers[column + 3, ip] = eta1
            markers[column + 4, ip] = eta2
            markers[column + 5, ip] = eta3
        else:
            c1 = markers[column, ip]
            c2 = markers[column + 1, ip]
            c3 = markers[column + 2, ip]
            eta1 = markers[column + 3, ip]
            eta2 = markers[column + 4, ip]
            eta3 = markers[column + 5, ip]

            span1 = bsplines_kernels.find_span(args_derham.tn1, pn1, eta1)
            span2 = bsplines_kernels.find_span(args_derham.tn2, pn2, eta2)
            span3 = bsplines_kernels.find_span(args_derham.tn3, pn3, eta3)

        # B-splines and their derivatives at the mid-point
        bsplines_kernels.b_der_splines_slim(args_derham.tn1, pn1, eta1, int(span1), n1, d1)
        bsplines_kernels.b_der_splines_slim(args_derham.tn2, pn2, eta2, int(span2), n2, d2)
        bsplines_kernels.b_der_splines_slim(args_derham.tn3, pn3, eta3, int(span3), n3, d3)

        if mode == 0:
            filling = mass / epsilon * markers[weight_idx, ip] * markers[first_pusher_idx + 3, ip]
        else:
            # s = dt/2 c . grad x_phi + x_b at the mid-point
            s = 0.0
            for il1 in range(pn1 + 1):
                i1 = span1 + il1 - starts[0]
                for il2 in range(pn2 + 1):
                    i2 = span2 + il2 - starts[1]
                    for il3 in range(pn3 + 1):
                        i3 = span3 + il3 - starts[2]
                        lam = n1[il1] * n2[il2] * n3[il3]
                        g = (
                            c1 * d1[il1] * n2[il2] * n3[il3]
                            + c2 * n1[il1] * d2[il2] * n3[il3]
                            + c3 * n1[il1] * n2[il2] * d3[il3]
                        )
                        s += half_dt * g * x_phi[i1, i2, i3] + lam * x_b[i1, i2, i3]
            # initial full-f weight w_p0 (constant along the characteristics)
            filling = mass / epsilon**2 * markers[args_markers.w0_idx, ip] * s

        for il1 in range(pn1 + 1):
            i1 = span1 + il1 - starts[0]
            for il2 in range(pn2 + 1):
                i2 = span2 + il2 - starts[1]
                for il3 in range(pn3 + 1):
                    i3 = span3 + il3 - starts[2]
                    lam = n1[il1] * n2[il2] * n3[il3]
                    g = (
                        c1 * d1[il1] * n2[il2] * n3[il3]
                        + c2 * n1[il1] * d2[il2] * n3[il3]
                        + c3 * n1[il1] * n2[il2] * d3[il3]
                    )
                    vec_phi[i1, i2, i3] += filling * half_dt * g
                    vec_b[i1, i2, i3] += filling * lam
