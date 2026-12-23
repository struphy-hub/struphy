// CUDA version of get_dofs_local_2_form_ec_component (get_dofs_local_2_form_ec_component_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/kernel_arguments/local_projectors_args.cuh"

/**
 * Degrees of freedom of the c-th component of a 2-form for the local projectors, as in
 * get_dofs_local_2_form_ec_component_kernels.get_dofs_local_2_form_ec_component: Gauss-Legendre quadrature of fc in
 * the two directions a < b different from c.
 *
 * One thread per entry (i, j, k) of f_eval_aux (see __init__.py), which computes the quadrature sum of its entry in
 * the order of the pyccel kernel.
 *
 * @param args_solve Properties of the local projector: degrees, quadrature weights and index translations are used.
 * @param fc Values of the c-th component at the interpolation points in direction c and the quadrature points in the
 *   directions a and b (degree[a], degree[b] consecutive points per interval).
 * @param f_eval_aux Degrees of freedom [interval or point per direction]; the results are added (not set).
 * @param c Component of the 2-form: 0, 1 or 2.
 */
extern "C" __global__ void get_dofs_local_2_form_ec_component(LocalProjectorsArgs args_solve, Array3D<double> fc,
                                                              Array3D<double> f_eval_aux, int c)
{
    CUNUMPY_THREAD_1D(thread, f_eval_aux.size());

    // CUDA-only: split the thread index into the pyccel loop variables (i, j, k), k fastest
    const long long k = thread % f_eval_aux.shape[2];
    const long long j = (thread / f_eval_aux.shape[2]) % f_eval_aux.shape[1];
    const long long i = thread / (f_eval_aux.shape[2] * f_eval_aux.shape[1]);

    double value = f_eval_aux(i, j, k);  // CUDA-only: the entry of this thread

    if (c == 0) {
        const long long in_start_a = j * args_solve.degree[1];
        const long long in_start_b = k * args_solve.degree[2];
        for (long long jj = 0; jj < args_solve.degree[1]; ++jj) {
            for (long long kk = 0; kk < args_solve.degree[2]; ++kk) {
                value += fc(i, in_start_a + jj, in_start_b + kk) *
                         args_solve.wts1(args_solve.inv_index_translation1[j], jj) *
                         args_solve.wts2(args_solve.inv_index_translation2[k], kk);
            }
        }
    } else if (c == 1) {
        const long long in_start_a = i * args_solve.degree[0];
        const long long in_start_b = k * args_solve.degree[2];
        for (long long jj = 0; jj < args_solve.degree[0]; ++jj) {
            for (long long kk = 0; kk < args_solve.degree[2]; ++kk) {
                value += fc(in_start_a + jj, j, in_start_b + kk) *
                         args_solve.wts0(args_solve.inv_index_translation0[i], jj) *
                         args_solve.wts2(args_solve.inv_index_translation2[k], kk);
            }
        }
    } else if (c == 2) {
        const long long in_start_a = i * args_solve.degree[0];
        const long long in_start_b = j * args_solve.degree[1];
        for (long long jj = 0; jj < args_solve.degree[0]; ++jj) {
            for (long long kk = 0; kk < args_solve.degree[1]; ++kk) {
                value += fc(in_start_a + jj, in_start_b + kk, k) *
                         args_solve.wts0(args_solve.inv_index_translation0[i], jj) *
                         args_solve.wts1(args_solve.inv_index_translation1[j], kk);
            }
        }
    }

    f_eval_aux(i, j, k) = value;
}
