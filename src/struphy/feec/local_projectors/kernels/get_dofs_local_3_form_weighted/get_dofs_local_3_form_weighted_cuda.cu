// CUDA version of get_dofs_local_3_form_weighted (get_dofs_local_3_form_weighted_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/kernel_arguments/local_projectors_args.cuh"

/**
 * Degrees of freedom of a 3-form times a basis function for the local projectors, as in
 * get_dofs_local_3_form_weighted_kernels.get_dofs_local_3_form_weighted: Gauss-Legendre quadrature of
 * faux * basis0 * basis1 * basis2 in all three directions.
 *
 * One thread per entry (i, j, k) of f_eval (see __init__.py), which computes the quadrature sum of its entry in the
 * order of the pyccel kernel. Entries with arezero0(i), arezero1(j) or arezero2(k) == 0 are left unchanged.
 *
 * @param args_solve Properties of the local projector: degrees, quadrature weights and index translations are used.
 * @param faux Values of the 3-form at the quadrature points (degree[d] consecutive points per interval in direction d).
 * @param basis0, basis1, basis2 Values of the basis function in directions 1, 2, 3 at the quadrature points.
 * @param arezero0, arezero1, arezero2 For each interval in directions 1, 2, 3: 0 if the basis function is zero at all
 *   its quadrature points, else 1.
 * @param f_eval Degrees of freedom [interval per direction]; the results are added (not set).
 */
extern "C" __global__ void get_dofs_local_3_form_weighted(LocalProjectorsArgs args_solve, Array3D<double> faux,
                                                          Array1D<double> basis0, Array1D<double> basis1,
                                                          Array1D<double> basis2, Array1D<long long> arezero0,
                                                          Array1D<long long> arezero1, Array1D<long long> arezero2,
                                                          Array3D<double> f_eval)
{
    CUNUMPY_THREAD_1D(thread, f_eval.size());

    // CUDA-only: split the thread index into the pyccel loop variables (i, j, k), k fastest
    const long long k = thread % f_eval.shape[2];
    const long long j = (thread / f_eval.shape[2]) % f_eval.shape[1];
    const long long i = thread / (f_eval.shape[2] * f_eval.shape[1]);

    if (arezero0(i) == 0 || arezero1(j) == 0 || arezero2(k) == 0) return;

    const long long in_start_1 = i * args_solve.degree[0];
    const long long in_start_2 = j * args_solve.degree[1];
    const long long in_start_3 = k * args_solve.degree[2];

    double value = f_eval(i, j, k);  // CUDA-only: the entry of this thread

    for (long long ii = 0; ii < args_solve.degree[0]; ++ii) {
        for (long long jj = 0; jj < args_solve.degree[1]; ++jj) {
            for (long long kk = 0; kk < args_solve.degree[2]; ++kk) {
                value += faux(in_start_1 + ii, in_start_2 + jj, in_start_3 + kk) *
                         basis0(in_start_1 + ii) * basis1(in_start_2 + jj) *
                         basis2(in_start_3 + kk) *
                         args_solve.wts0(args_solve.inv_index_translation0[i], ii) *
                         args_solve.wts1(args_solve.inv_index_translation1[j], jj) *
                         args_solve.wts2(args_solve.inv_index_translation2[k], kk);
            }
        }
    }

    f_eval(i, j, k) = value;
}
