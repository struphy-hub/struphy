"Shift of the parallel velocity coordinate of gyro-center (5D) markers (pullback, parallel kicks)."

from numpy import empty
from pyccel.decorators import stack_array

import struphy.geometry.evaluation_kernels as evaluation_kernels
import struphy.kernel_arguments.pusher_args_kernels as pusher_args_kernels  # do not remove; needed to identify dependencies
import struphy.linear_algebra.linalg_kernels as linalg_kernels
from struphy.bsplines.evaluation_kernels_3d import (
    eval_0form_spline_mpi,
    eval_1form_spline_mpi,
    eval_2form_spline_mpi,
    get_spans,
)
from struphy.kernel_arguments.pusher_args_kernels import DerhamArguments, DomainArguments, MarkerArguments


@stack_array("dfm", "grad", "unit_b2")
def push_gc_pullback(
    dt: float,
    stage: int,
    args_markers: "MarkerArguments",
    args_domain: "DomainArguments",
    args_derham: "DerhamArguments",
    epsilon: float,
    c: "float[:,:,:]",
    grad_1: "float[:,:,:]",
    grad_2: "float[:,:,:]",
    grad_3: "float[:,:,:]",
    unit_b2_1: "float[:,:,:]",
    unit_b2_2: "float[:,:,:]",
    unit_b2_3: "float[:,:,:]",
):
    r"""Shift of the parallel velocity coordinate by a potential :math:`c \in V^0_h` and (for ``dt != 0``) the
    parallel component of a 1-form :math:`\mathbf g \in V^1_h`:

    .. math::

        u_{\parallel,p} \leftarrow u_{\parallel,p} - \frac{1}{\varepsilon} \left[ c(\boldsymbol \eta_p)
        + \Delta t\, \frac{\hat{\mathbf b}^2_0 \cdot \hat{\mathbf g}^1}{\sqrt g}(\boldsymbol \eta_p) \right]\,,

    for each marker :math:`p` in markers array, with
    :math:`\hat{\mathbf b}^2_0 \cdot \hat{\mathbf g}^1 / \sqrt g = \mathbf b_0 \cdot \mathbf g`. With
    :math:`c = A^h_\parallel` and ``dt = 0`` it is the pullback of the mixed variable
    :math:`u_\parallel = v_\parallel + A^h_\parallel/\varepsilon`; with :math:`\mathbf g = \nabla \phi` it is a kick by
    the pointwise parallel electric field over a time step. ``stage`` is not used.
    """

    dfm = empty((3, 3), dtype=float)
    grad = empty(3, dtype=float)
    unit_b2 = empty(3, dtype=float)

    markers = args_markers.markers
    n_markers = args_markers.n_markers
    first_pusher_idx = args_markers.first_pusher_idx

    for ip in range(n_markers):
        # check if marker is a hole
        if markers[first_pusher_idx, ip] == -1.0:
            continue

        eta1 = markers[0, ip]
        eta2 = markers[1, ip]
        eta3 = markers[2, ip]

        span1, span2, span3 = get_spans(eta1, eta2, eta3, args_derham)

        shift = eval_0form_spline_mpi(span1, span2, span3, args_derham, c)

        if dt != 0.0:
            evaluation_kernels.df(eta1, eta2, eta3, args_domain, dfm)
            det_df = linalg_kernels.det(dfm)
            eval_1form_spline_mpi(span1, span2, span3, args_derham, grad_1, grad_2, grad_3, grad)
            eval_2form_spline_mpi(span1, span2, span3, args_derham, unit_b2_1, unit_b2_2, unit_b2_3, unit_b2)
            shift += dt * linalg_kernels.scalar_dot(unit_b2, grad) / det_df

        markers[3, ip] -= shift / epsilon
