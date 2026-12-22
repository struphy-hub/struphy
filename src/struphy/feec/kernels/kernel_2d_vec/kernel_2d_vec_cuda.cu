// CUDA version of kernel_2d_vec (kernel_2d_vec_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "cunumpy/index.cuh"

/**
 * Integral of Lambda_i * mat_fun over the local elements, added to the stencil vector data, as in
 * kernel_2d_vec_kernels.kernel_2d_vec.
 *
 * One thread per (element, basis function (il1, il2)): n_threads = ne1 * ne2 * (pi1 + 1) * (pi2 + 1) (see
 * __init__.py), the element index varying slowest and il2 fastest. Each thread computes the quadrature sum of its
 * basis function and adds it to `data` with an atomic addition: neighbouring elements contribute to the same entries,
 * so only the summation order over elements differs from pyccel (round-off).
 *
 * @param spans1, spans2 Knot span index of each local element, per direction.
 * @param pi1, pi2 Degrees of the basis functions.
 * @param starts1, starts2 Global start index on this process.
 * @param pads1, pads2 Paddings (ghost regions) of `data`.
 * @param w1, w2 Quadrature weights [element, quadrature point].
 * @param bi1, bi2 Basis functions [element, local basis function, derivative, quadrature point].
 * @param mat_fun Weight function at the quadrature points [flattened point 1, flattened point 2].
 * @param data StencilVector data (with ghost regions); the results are added (not set).
 */
extern "C" __global__ void kernel_2d_vec(Array1D<long long> spans1, Array1D<long long> spans2, int pi1, int pi2,
                                         int starts1, int starts2, int pads1, int pads2, Array2D<double> w1,
                                         Array2D<double> w2, Array4D<double> bi1, Array4D<double> bi2,
                                         Array2D<double> mat_fun, Array2D<double> data)
{
    const long long ne1 = spans1.size();
    const long long ne2 = spans2.size();

    const long long ni1 = pi1 + 1, ni2 = pi2 + 1;

    CUNUMPY_THREAD_1D(thread, ne1 * ne2 * ni1 * ni2);

    // CUDA-only: split the thread index into the pyccel loop variables (iel1, iel2, il1, il2), il2 fastest
    long long rest = thread;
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

            value += wvol * bi1(iel1, il1, 0, q1) * bi2(iel2, il2, 0, q2);
        }
    }

    cunumpy_atomic_add(&data(pads1 + i_local1, pads2 + i_local2), value);
}
