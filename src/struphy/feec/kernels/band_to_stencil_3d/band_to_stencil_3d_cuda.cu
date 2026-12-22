#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Convert the 6d banded matrix arr into the StencilMatrix format, as in band_to_stencil_3d_kernels.band_to_stencil_3d.
 *
 * One thread per entry (i1, i2, i3, j1, j2, j3) of out (n_threads = out.size, see __init__.py), the last axis varying
 * fastest; each thread copies one entry of arr, at the columns wrapped around periodically.
 *
 * @param arr Banded matrix of shape (n1, n2, n3, m1, m2, m3), any strides.
 * @param out Output of shape (n1, n2, n3, 2 * p1 + 1, 2 * p2 + 1, 2 * p3 + 1), the StencilMatrix format; every entry is
 *        written.
 */
extern "C" __global__ void band_to_stencil_3d(Array6D<double> arr, Array6D<double> out) {
    CUNUMPY_THREAD_1D(thread, out.size());

    const long long p1 = out.shape[3] / 2;
    const long long p2 = out.shape[4] / 2;
    const long long p3 = out.shape[5] / 2;

    // CUDA-only: split the thread index into the pyccel loop variables, j3 fastest
    long long rest = thread;
    const long long j3 = rest % out.shape[5]; rest /= out.shape[5];
    const long long j2 = rest % out.shape[4]; rest /= out.shape[4];
    const long long j1 = rest % out.shape[3]; rest /= out.shape[3];
    const long long i3 = rest % out.shape[2]; rest /= out.shape[2];
    const long long i2 = rest % out.shape[1]; rest /= out.shape[1];
    const long long i1 = rest;

    // numpy.mod: the result has the sign of the divisor
    const long long jj1 = ((i1 - p1 + j1) % arr.shape[3] + arr.shape[3]) % arr.shape[3];
    const long long jj2 = ((i2 - p2 + j2) % arr.shape[4] + arr.shape[4]) % arr.shape[4];
    const long long jj3 = ((i3 - p3 + j3) % arr.shape[5] + arr.shape[5]) % arr.shape[5];
    out(i1, i2, i3, j1, j2, j3) = arr(i1, i2, i3, jj1, jj2, jj3);
}
