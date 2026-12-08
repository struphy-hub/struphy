"Pullback of the parallel velocity of gyro-center (5D) markers in mixed variables."

import struphy.kernel_arguments.pusher_args_kernels as pusher_args_kernels  # do not remove; needed to identify dependencies
from struphy.bsplines.evaluation_kernels_3d import eval_0form_spline_mpi, get_spans
from struphy.kernel_arguments.pusher_args_kernels import DerhamArguments, DomainArguments, MarkerArguments


def push_gc_pullback(
    dt: float,
    stage: int,
    args_markers: "MarkerArguments",
    args_domain: "DomainArguments",
    args_derham: "DerhamArguments",
    epsilon: float,
    a_h: "float[:,:,:]",
):
    r"""Pullback of the mixed parallel velocity :math:`u_\parallel = v_\parallel + A^h_\parallel / \varepsilon` to
    the new splitting :math:`A^s_\parallel \leftarrow A^s_\parallel + A^h_\parallel`, :math:`A^h_\parallel
    \leftarrow 0` at fixed physical velocity :math:`v_\parallel`:

    .. math::

        u_{\parallel,p} \leftarrow u_{\parallel,p} - \frac{\hat A^h_\parallel(\boldsymbol \eta_p)}{\varepsilon}\,,

    for each marker :math:`p` in markers array (``dt`` and ``stage`` are not used).
    """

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

        markers[3, ip] -= eval_0form_spline_mpi(span1, span2, span3, args_derham, a_h) / epsilon
