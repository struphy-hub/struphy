"Pusher kernel of the implicit parallel coupling of drift-kinetic species with phi and A_par."

from numpy import empty
from pyccel.decorators import stack_array

import struphy.bsplines.bsplines_kernels as bsplines_kernels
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


@stack_array("dfm", "b2", "b_star", "grad_b")
def push_gc_parallel_implicit(
    dt: float,
    stage: int,
    args_markers: "MarkerArguments",
    args_domain: "DomainArguments",
    args_derham: "DerhamArguments",
    epsilon: float,
    column: "int",
    b2_1: "float[:,:,:]",
    b2_2: "float[:,:,:]",
    b2_3: "float[:,:,:]",
    curl_unit_b2_1: "float[:,:,:]",
    curl_unit_b2_2: "float[:,:,:]",
    curl_unit_b2_3: "float[:,:,:]",
    abs_b0: "float[:,:,:]",
    curl_unit_b_dot_b0: "float[:,:,:]",
    grad_b_1: "float[:,:,:]",
    grad_b_2: "float[:,:,:]",
    grad_b_3: "float[:,:,:]",
    x_phi: "float[:,:,:]",
    x_b: "float[:,:,:]",
):
    r"""Pusher of :class:`~struphy.propagators.drift_kinetic_parallel_implicit.DriftKineticParallelImplicit`
    (two stages, the field solve in between).

    - ``stage=0`` (predictor): :math:`\boldsymbol \eta^*_p = \boldsymbol \eta^n_p + \Delta t\, v^n_{\parallel,p}
      \mathbf c_p(\boldsymbol \eta^n_p)`, with :math:`\mathbf c = \hat{\mathbf B}^{*2} / (\sqrt g\, \hat B^*_\parallel)`
      and :math:`\hat{\mathbf B}^{*2} = \hat{\mathbf B}^2 + \varepsilon v_\parallel \hat\nabla \times
      \hat{\mathbf b}^1_0` (total magnetic field 2-form :math:`\hat{\mathbf B}^2` in ``b2``).
    - ``stage=1`` (update): with the mid-point :math:`\bar{\boldsymbol \eta}_p` and :math:`\mathbf c_p` stored by the
      accumulation kernel :func:`~struphy.pic.accumulation.kernels.dk_parallel_implicit.dk_parallel_implicit_kernels.dk_parallel_implicit`
      in the columns ``column`` to ``column + 5``, and the solution :math:`(\bar{\boldsymbol \phi}, \mathbf b)` of the
      implicit step (``x_phi``, ``x_b``),

      .. math::

          \bar v_{\parallel,p} = v^n_{\parallel,p} - \frac{1}{\varepsilon} \left[ \frac{\Delta t}{2}
          \mathbf c_p \cdot \hat\nabla \bar\phi_h + b_h \right](\bar{\boldsymbol \eta}_p)
          - \frac{\Delta t}{2} \mu_p\, \mathbf c_p \cdot \hat\nabla \hat B(\bar{\boldsymbol \eta}_p)\,,\qquad
          v^{n+1}_{\parallel,p} = 2 \bar v_{\parallel,p} - v^n_{\parallel,p}\,,\qquad
          \boldsymbol \eta^{n+1}_p = \boldsymbol \eta^n_p + \Delta t\, \bar v_{\parallel,p}\, \mathbf c_p\,.
    """

    dfm = empty((3, 3), dtype=float)
    b2 = empty(3, dtype=float)
    b_star = empty(3, dtype=float)
    grad_b = empty(3, dtype=float)

    markers = args_markers.markers
    mu_idx = args_markers.mu_idx
    first_pusher_idx = args_markers.first_pusher_idx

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
        # check if marker is a hole
        if markers[first_pusher_idx, ip] == -1.0:
            continue

        v0 = markers[first_pusher_idx + 3, ip]

        if stage == 0:
            eta1 = markers[0, ip]
            eta2 = markers[1, ip]
            eta3 = markers[2, ip]

            span1, span2, span3 = get_spans(eta1, eta2, eta3, args_derham)

            evaluation_kernels.df(eta1, eta2, eta3, args_domain, dfm)
            det_df = linalg_kernels.det(dfm)
            eval_2form_spline_mpi(span1, span2, span3, args_derham, b2_1, b2_2, b2_3, b2)
            eval_2form_spline_mpi(
                span1, span2, span3, args_derham, curl_unit_b2_1, curl_unit_b2_2, curl_unit_b2_3, b_star
            )
            b_star *= epsilon * v0
            b_star += b2
            b_star_parallel = eval_0form_spline_mpi(span1, span2, span3, args_derham, curl_unit_b_dot_b0)
            b_star_parallel *= epsilon * v0
            b_star_parallel += eval_0form_spline_mpi(span1, span2, span3, args_derham, abs_b0)
            b_star_parallel *= det_df

            markers[0, ip] = eta1 + dt * v0 * b_star[0] / b_star_parallel
            markers[1, ip] = eta2 + dt * v0 * b_star[1] / b_star_parallel
            markers[2, ip] = eta3 + dt * v0 * b_star[2] / b_star_parallel
        else:
            c1 = markers[column, ip]
            c2 = markers[column + 1, ip]
            c3 = markers[column + 2, ip]
            eta1 = markers[column + 3, ip]
            eta2 = markers[column + 4, ip]
            eta3 = markers[column + 5, ip]

            span1, span2, span3 = get_spans(eta1, eta2, eta3, args_derham)

            # mirror force mu c . grad B at the mid-point
            eval_1form_spline_mpi(span1, span2, span3, args_derham, grad_b_1, grad_b_2, grad_b_3, grad_b)
            mirror = markers[mu_idx, ip] * (c1 * grad_b[0] + c2 * grad_b[1] + c3 * grad_b[2])

            # s = dt/2 c . grad phi_bar + b at the mid-point
            bsplines_kernels.b_der_splines_slim(args_derham.tn1, pn1, eta1, int(span1), n1, d1)
            bsplines_kernels.b_der_splines_slim(args_derham.tn2, pn2, eta2, int(span2), n2, d2)
            bsplines_kernels.b_der_splines_slim(args_derham.tn3, pn3, eta3, int(span3), n3, d3)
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
                        s += 0.5 * dt * g * x_phi[i1, i2, i3] + lam * x_b[i1, i2, i3]

            v_bar = v0 - s / epsilon - 0.5 * dt * mirror
            markers[3, ip] = 2.0 * v_bar - v0
            markers[0, ip] = markers[first_pusher_idx, ip] + dt * v_bar * c1
            markers[1, ip] = markers[first_pusher_idx + 1, ip] + dt * v_bar * c2
            markers[2, ip] = markers[first_pusher_idx + 2, ip] + dt * v_bar * c3

        # apply kinetic boundary conditions
        pusher_utilities_kernels.apply_kinetic_bc_marker(ip, args_markers, args_domain, False)
