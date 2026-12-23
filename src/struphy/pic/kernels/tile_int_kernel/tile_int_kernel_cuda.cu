#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Integrals over all tiles in a single sorting box, as in tile_int_kernel_kernels.tile_int_kernel.
 *
 * One thread per tile (i, j, k), n_threads = out.size (see __init__.py), k varying fastest; each thread sums over the
 * quadrature points of its tile in the pyccel order and writes one entry of out.
 *
 * @param fun Integrand at the quadrature points (meshgrid), shape (n_tiles * n_quad) in each direction.
 * @param x_wts, y_wts, z_wts Quadrature weights of the tile integral in each direction.
 * @param out Output, all tile integrals in one sorting box.
 */
extern "C" __global__ void tile_int_kernel(Array3D<double> fun, Array1D<double> x_wts, Array1D<double> y_wts,
                                           Array1D<double> z_wts, Array3D<double> out) {
    CUNUMPY_THREAD_1D(thread, out.size());

    const long long nq_x = x_wts.shape[0];
    const long long nq_y = y_wts.shape[0];
    const long long nq_z = z_wts.shape[0];

    // CUDA-only: split the thread index into the pyccel loop variables, k fastest
    const long long k = thread % out.shape[2];
    const long long j = (thread / out.shape[2]) % out.shape[1];
    const long long i = thread / (out.shape[1] * out.shape[2]);

    // CUDA-only: accumulated locally, pyccel adds to out[i, j, k]
    double out_ijk = 0.0;
    for (long long iq = 0; iq < nq_x; ++iq) {
        for (long long jq = 0; jq < nq_y; ++jq) {
            for (long long kq = 0; kq < nq_z; ++kq) {
                out_ijk += fun(i * nq_x + iq, j * nq_y + jq, k * nq_z + kq) * x_wts(iq) * y_wts(jq) * z_wts(kq);
            }
        }
    }
    out(i, j, k) = out_ijk;
}
