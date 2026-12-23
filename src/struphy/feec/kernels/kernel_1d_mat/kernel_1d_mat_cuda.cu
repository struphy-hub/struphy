// CUDA version of kernel_1d_mat (kernel_1d_mat_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "cunumpy/index.cuh"

/**
 * Integral of Lambda_i * mat_fun * Lambda_j over the local elements, added to the stencil matrix data, as in
 * kernel_1d_mat_kernels.kernel_1d_mat.
 *
 * One thread per (element, codomain basis function il1, domain basis function jl1): n_threads = ne1 * (pi1 + 1) *
 * (pj1 + 1) (see __init__.py), the element index varying slowest and jl1 fastest. Each thread computes the quadrature
 * sum of its pair and adds it to its entry of `data` with an atomic addition: neighbouring elements contribute to the
 * same entries, so only the summation order over elements differs from pyccel (round-off).
 *
 * @param spans1 Knot span index of each local element.
 * @param pi1 Degree of the codomain basis functions.
 * @param pj1 Degree of the domain basis functions.
 * @param starts1 Global start index of the rows on this process.
 * @param pads1 Padding (ghost region) of `data`.
 * @param w1 Quadrature weights [element, quadrature point].
 * @param bi1 Codomain basis functions [element, local basis function, derivative, quadrature point].
 * @param bj1 Domain basis functions, same layout.
 * @param mat_fun Weight function at the quadrature points (flattened).
 * @param data StencilMatrix data (rows with ghost regions, diagonals); the results are added (not set).
 */
extern "C" __global__ void kernel_1d_mat(Array1D<long long> spans1, int pi1, int pj1, int starts1, int pads1,
                                         Array2D<double> w1, Array4D<double> bi1, Array4D<double> bj1,
                                         Array1D<double> mat_fun, Array2D<double> data)
{
    // number of elements
    const long long ne1 = spans1.size();

    const long long ni1 = pi1 + 1;
    const long long nj1 = pj1 + 1;

    CUNUMPY_THREAD_1D(thread, ne1 * ni1 * nj1);

    // CUDA-only: split the thread index into the pyccel loop variables (iel1, il1, jl1), jl1 fastest
    long long rest = thread;
    const long long jl1 = rest % nj1; rest /= nj1;
    const long long il1 = rest % ni1; rest /= ni1;
    const long long iel1 = rest;

    // number of quadrature points in each element
    const long long nq1 = w1.shape[1];

    // global spline indices
    const long long i_global1 = spans1(iel1) - pi1 + il1;

    // local spline indices (- starts --> can be negative, will therefore be written to ghost regions)
    const long long i_local1 = i_global1 - starts1;

    double value = 0.0;

    for (long long q1 = 0; q1 < nq1; ++q1) {
        value += w1(iel1, q1) * bi1(iel1, il1, 0, q1) * bj1(iel1, jl1, 0, q1) * mat_fun(iel1 * nq1 + q1);
    }

    cunumpy_atomic_add(&data(pads1 + i_local1, pads1 + jl1 - il1), value);
}
