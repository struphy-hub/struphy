#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Convert the 2d banded matrix arr into the StencilMatrix format, as in band_to_stencil_1d_kernels.band_to_stencil_1d.
 *
 * One thread per entry (i, j) of out (n_threads = out.size, see __init__.py), the last axis varying fastest; each
 * thread copies one entry of arr, at the column wrapped around periodically.
 *
 * @param arr Banded matrix of shape (n, m) with 2 * p + 1 < m bands centered around the diagonal, any strides.
 * @param out Output of shape (n, 2 * p + 1), the StencilMatrix format; every entry is written.
 */
extern "C" __global__ void band_to_stencil_1d(Array2D<double> arr, Array2D<double> out) {
    CUNUMPY_THREAD_1D(thread, out.size());

    const long long p = out.shape[1] / 2;

    // CUDA-only: split the thread index into the pyccel loop variables
    const long long j = thread % out.shape[1];
    const long long i = thread / out.shape[1];

    // numpy.mod: the result has the sign of the divisor
    const long long jj = ((i - p + j) % arr.shape[1] + arr.shape[1]) % arr.shape[1];
    out(i, j) = arr(i, jj);
}
