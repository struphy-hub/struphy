// CUDA version of kernel_1d_eval (kernel_1d_eval_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Values of a spline function at the local quadrature points, as in kernel_1d_eval_kernels.kernel_1d_eval.
 *
 * One thread per entry of `values` (see __init__.py), i.e. per quadrature point: it sums the contributions of the
 * basis functions in the order of pyccel and writes its own entry, so there are no concurrent writes. Entries beyond
 * the ne1 * nq1 quadrature points are set to zero, as in pyccel.
 *
 * @param spans1 Knot span index of each local element.
 * @param pi1 Degree of the basis functions.
 * @param starts1 Global start index on this process.
 * @param pads1 Padding (ghost region) of `coeffs_data`.
 * @param bi1 Basis functions [element, local basis function, derivative, quadrature point].
 * @param coeffs_data StencilVector data with the spline coefficients (with ghost regions).
 * @param values Output, the function values at the quadrature points (flattened); overwritten.
 */
extern "C" __global__ void kernel_1d_eval(Array1D<long long> spans1, int pi1, int starts1, int pads1,
                                          Array4D<double> bi1, Array1D<double> coeffs_data, Array1D<double> values)
{
    // CUDA-only: flattened quadrature point (index into values) of this thread
    CUNUMPY_THREAD_1D(pt1, values.shape[0]);

    const long long ne1 = spans1.size();

    const long long nq1 = bi1.shape[3];

    // CUDA-only: sum of this entry of `values`
    double value = 0.0;

    if (pt1 < ne1 * nq1) {
        const long long iel1 = pt1 / nq1;
        const long long q1 = pt1 % nq1;

        for (long long il1 = 0; il1 < pi1 + 1; ++il1) {
            // global spline indices
            const long long i_global1 = spans1(iel1) - pi1 + il1;

            // local spline indices (- starts --> can be negative, will therefore be read from ghost regions)
            const long long i_local1 = i_global1 - starts1;

            value += coeffs_data(pads1 + i_local1) * bi1(iel1, il1, 0, q1);
        }
    }

    values(pt1) = value;
}
