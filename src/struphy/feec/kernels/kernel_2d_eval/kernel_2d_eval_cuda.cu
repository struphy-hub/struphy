// CUDA version of kernel_2d_eval (kernel_2d_eval_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Values of a spline function at the local quadrature points, as in kernel_2d_eval_kernels.kernel_2d_eval.
 *
 * One thread per entry of `values` (see __init__.py), i.e. per quadrature point, the last index fastest: it sums the
 * contributions of the basis functions in the order of pyccel and writes its own entry, so there are no concurrent
 * writes. Entries beyond the quadrature points (ne1 * nq1, ne2 * nq2) are set to zero, as in pyccel.
 *
 * @param spans1, spans2 Knot span index of each local element, per direction.
 * @param pi1, pi2 Degrees of the basis functions.
 * @param starts1, starts2 Global start index on this process.
 * @param pads1, pads2 Paddings (ghost regions) of `coeffs_data`.
 * @param bi1, bi2 Basis functions [element, local basis function, derivative, quadrature point].
 * @param coeffs_data StencilVector data with the spline coefficients (with ghost regions).
 * @param values Output, the function values [flattened point 1, flattened point 2]; overwritten.
 */
extern "C" __global__ void kernel_2d_eval(Array1D<long long> spans1, Array1D<long long> spans2, int pi1, int pi2,
                                          int starts1, int starts2, int pads1, int pads2, Array4D<double> bi1,
                                          Array4D<double> bi2, Array2D<double> coeffs_data, Array2D<double> values)
{
    CUNUMPY_THREAD_1D(thread, values.shape[0] * values.shape[1]);

    // CUDA-only: flattened quadrature point (indices into values) of this thread
    const long long pt2 = thread % values.shape[1];
    const long long pt1 = thread / values.shape[1];

    const long long ne1 = spans1.size();
    const long long ne2 = spans2.size();

    const long long nq1 = bi1.shape[3];
    const long long nq2 = bi2.shape[3];

    // CUDA-only: sum of this entry of `values`
    double value = 0.0;

    if (pt1 < ne1 * nq1 && pt2 < ne2 * nq2) {
        const long long iel1 = pt1 / nq1, q1 = pt1 % nq1;
        const long long iel2 = pt2 / nq2, q2 = pt2 % nq2;

        for (long long il1 = 0; il1 < pi1 + 1; ++il1) {
            for (long long il2 = 0; il2 < pi2 + 1; ++il2) {
                // global spline indices
                const long long i_global1 = spans1(iel1) - pi1 + il1;
                const long long i_global2 = spans2(iel2) - pi2 + il2;

                // local spline indices (- starts --> can be negative, will therefore be read from ghost regions)
                const long long i_local1 = i_global1 - starts1;
                const long long i_local2 = i_global2 - starts2;

                value += coeffs_data(pads1 + i_local1, pads2 + i_local2) * bi1(iel1, il1, 0, q1) *
                         bi2(iel2, il2, 0, q2);
            }
        }
    }

    values(pt1, pt2) = value;
}
