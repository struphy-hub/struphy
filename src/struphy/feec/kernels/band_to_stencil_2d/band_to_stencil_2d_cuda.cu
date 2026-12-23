#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Convert the 4d banded matrix arr into the StencilMatrix format, as in band_to_stencil_2d_kernels.band_to_stencil_2d.
 *
 * One thread per entry (i1, i2, j1, j2) of out (n_threads = out.size, see __init__.py), the last axis varying fastest;
 * each thread copies one entry of arr, at the columns wrapped around periodically.
 *
 * @param arr Banded matrix of shape (n1, n2, m1, m2), any strides.
 * @param out Output of shape (n1, n2, 2 * p1 + 1, 2 * p2 + 1), the StencilMatrix format; every entry is written.
 */
extern "C" __global__ void band_to_stencil_2d(Array4D<double> arr, Array4D<double> out) {
    CUNUMPY_THREAD_1D(thread, out.size());

    const long long p1 = out.shape[2] / 2;
    const long long p2 = out.shape[3] / 2;

    // CUDA-only: split the thread index into the pyccel loop variables, j2 fastest
    long long rest = thread;
    const long long j2 = rest % out.shape[3]; rest /= out.shape[3];
    const long long j1 = rest % out.shape[2]; rest /= out.shape[2];
    const long long i2 = rest % out.shape[1]; rest /= out.shape[1];
    const long long i1 = rest;

    // numpy.mod: the result has the sign of the divisor
    const long long jj1 = ((i1 - p1 + j1) % arr.shape[2] + arr.shape[2]) % arr.shape[2];
    const long long jj2 = ((i2 - p2 + j2) % arr.shape[3] + arr.shape[3]) % arr.shape[3];
    out(i1, i2, j1, j2) = arr(i1, i2, jj1, jj2);
}
