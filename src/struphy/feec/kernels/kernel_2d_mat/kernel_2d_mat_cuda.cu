// CUDA version of kernel_2d_mat (kernel_2d_mat_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "cunumpy/index.cuh"

/**
 * Integral of Lambda_i * mat_fun * Lambda_j over the local elements, added to the stencil matrix data, as in
 * kernel_2d_mat_kernels.kernel_2d_mat.
 *
 * One thread per (element, codomain basis function (il1, il2), domain basis function (jl1, jl2)): n_threads = ne1 *
 * ne2 * (pi1 + 1) * (pi2 + 1) * (pj1 + 1) * (pj2 + 1) (see __init__.py), the element index varying slowest and jl2
 * fastest. Each thread computes the quadrature sum of its pair and adds it to its entry of `data` with an atomic
 * addition: neighbouring elements contribute to the same entries, so only the summation order over elements differs
 * from pyccel (round-off).
 *
 * @param spans1, spans2 Knot span index of each local element, per direction.
 * @param pi1, pi2 Degrees of the codomain basis functions.
 * @param pj1, pj2 Degrees of the domain basis functions.
 * @param starts1, starts2 Global start index of the rows on this process.
 * @param pads1, pads2 Paddings (ghost regions) of `data`.
 * @param w1, w2 Quadrature weights [element, quadrature point].
 * @param bi1, bi2 Codomain basis functions [element, local basis function, derivative, quadrature point].
 * @param bj1, bj2 Domain basis functions, same layout.
 * @param mat_fun Weight function at the quadrature points [flattened point 1, flattened point 2].
 * @param data StencilMatrix data (rows with ghost regions..., diagonals...); the results are added (not set).
 */
extern "C" __global__ void kernel_2d_mat(Array1D<long long> spans1, Array1D<long long> spans2, int pi1, int pi2,
                                         int pj1, int pj2, int starts1, int starts2, int pads1, int pads2,
                                         Array2D<double> w1, Array2D<double> w2, Array4D<double> bi1,
                                         Array4D<double> bi2, Array4D<double> bj1, Array4D<double> bj2,
                                         Array2D<double> mat_fun, Array4D<double> data)
{
    const long long ne1 = spans1.size();
    const long long ne2 = spans2.size();

    const long long ni1 = pi1 + 1, ni2 = pi2 + 1;
    const long long nj1 = pj1 + 1, nj2 = pj2 + 1;

    CUNUMPY_THREAD_1D(thread, ne1 * ne2 * ni1 * ni2 * nj1 * nj2);

    // CUDA-only: split the thread index into the pyccel loop variables (iel1, iel2, il1, il2, jl1, jl2), jl2 fastest
    long long rest = thread;
    const long long jl2 = rest % nj2; rest /= nj2;
    const long long jl1 = rest % nj1; rest /= nj1;
    const long long il2 = rest % ni2; rest /= ni2;
    const long long il1 = rest % ni1; rest /= ni1;
    const long long iel2 = rest % ne2; rest /= ne2;
    const long long iel1 = rest;

    const long long nq1 = w1.shape[1];
    const long long nq2 = w2.shape[1];

    // global spline indices
    const long long i_global1 = spans1(iel1) - pi1 + il1;
    const long long i_global2 = spans2(iel2) - pi2 + il2;

    // local spline indices (- starts --> can be negative, will therefore be written to ghost regions)
    const long long i_local1 = i_global1 - starts1;
    const long long i_local2 = i_global2 - starts2;

    double value = 0.0;

    for (long long q1 = 0; q1 < nq1; ++q1) {
        for (long long q2 = 0; q2 < nq2; ++q2) {
            const double wvol = w1(iel1, q1) * w2(iel2, q2) * mat_fun(iel1 * nq1 + q1, iel2 * nq2 + q2);
            const double bi = bi1(iel1, il1, 0, q1) * bi2(iel2, il2, 0, q2);
            const double bj = bj1(iel1, jl1, 0, q1) * bj2(iel2, jl2, 0, q2);

            value += wvol * bi * bj;
        }
    }

    cunumpy_atomic_add(&data(pads1 + i_local1, pads2 + i_local2, pads1 + jl1 - il1, pads2 + jl2 - il2), value);
}
