"""Integrals over all tiles of a sorting box."""

from numpy import shape


def tile_int_kernel(
    fun: "float[:,:,:]",
    x_wts: "float[:]",
    y_wts: "float[:]",
    z_wts: "float[:]",
    out: "float[:,:,:]",
):
    """Compute integrals over all tiles in a single sorting box.

    Parameters
    ----------
    fun: xp.ndarray
        The integrand evaluated at the quadrature points (meshgrid).

    x_wts, y_wts, z_wts: xp.ndarray
        Quadrature weights for tile integral.

    out: xp.ndarray
        The result holding all tile integrals in one sorting box."""

    _shp = shape(out)
    nq_x = shape(x_wts)[0]
    nq_y = shape(y_wts)[0]
    nq_z = shape(z_wts)[0]
    for i in range(_shp[0]):
        for j in range(_shp[1]):
            for k in range(_shp[2]):
                out[i, j, k] = 0.0
                for iq in range(nq_x):
                    for jq in range(nq_y):
                        for kq in range(nq_z):
                            out[i, j, k] += (
                                fun[i * nq_x + iq, j * nq_y + jq, k * nq_z + kq] * x_wts[iq] * y_wts[jq] * z_wts[kq]
                            )
