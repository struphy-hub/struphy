// CUDA version of get_dofs_local_2_form_ec_component_weighted (get_dofs_local_2_form_ec_component_weighted_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/kernel_arguments/local_projectors_args.cuh"

/**
 * Degrees of freedom of the c-th component of a 2-form times a basis function for the local projectors, as in
 * get_dofs_local_2_form_ec_component_weighted_kernels.get_dofs_local_2_form_ec_component_weighted: Gauss-Legendre
 * quadrature of fc * basis0 * basis1 * basis2 in the two directions a < b different from c.
 *
 * One thread per entry (i, j, k) of f_eval_aux (see __init__.py), which computes the quadrature sum of its entry in
 * the order of the pyccel kernel. Entries where the basis function vanishes (absolute value below 1e-16 at the
 * interpolation point, or arezero_a == 0 or arezero_b == 0 for an interval) are left unchanged.
 *
 * @param args_solve Properties of the local projector: degrees, quadrature weights and index translations are used.
 * @param fc Values of the c-th component at the interpolation points in direction c and the quadrature points in the
 *   directions a and b (degree[a], degree[b] consecutive points per interval).
 * @param basis0, basis1, basis2 Values of the basis function in directions 1, 2, 3 at the points of fc.
 * @param arezero_a For each interval in direction a: 0 if the basis function is zero at all its quadrature points,
 *   else 1.
 * @param arezero_b The same for direction b.
 * @param f_eval_aux Degrees of freedom [interval or point per direction]; the results are added (not set).
 * @param c Component of the 2-form: 0, 1 or 2.
 */
extern "C" __global__ void get_dofs_local_2_form_ec_component_weighted(
    LocalProjectorsArgs args_solve, Array3D<double> fc, Array1D<double> basis0, Array1D<double> basis1,
    Array1D<double> basis2, Array1D<long long> arezero_a, Array1D<long long> arezero_b, Array3D<double> f_eval_aux,
    int c)
{
    CUNUMPY_THREAD_1D(thread, f_eval_aux.size());

    // CUDA-only: split the thread index into the pyccel loop variables (i, j, k), k fastest
    const long long k = thread % f_eval_aux.shape[2];
    const long long j = (thread / f_eval_aux.shape[2]) % f_eval_aux.shape[1];
    const long long i = thread / (f_eval_aux.shape[2] * f_eval_aux.shape[1]);

    const bool computei = c == 0 ? fabs(basis0(i)) >= 1e-16 : arezero_a(i) != 0;
    if (!computei) return;
    const bool computej = c == 1 ? fabs(basis1(j)) >= 1e-16 : (c == 0 ? arezero_a(j) != 0 : arezero_b(j) != 0);
    if (!computej) return;
    const bool computek = c == 2 ? fabs(basis2(k)) >= 1e-16 : arezero_b(k) != 0;
    if (!computek) return;

    double value = f_eval_aux(i, j, k);  // CUDA-only: the entry of this thread

    if (c == 0) {
        const long long in_start_a = j * args_solve.degree[1];
        const long long in_start_b = k * args_solve.degree[2];
        for (long long jj = 0; jj < args_solve.degree[1]; ++jj) {
            for (long long kk = 0; kk < args_solve.degree[2]; ++kk) {
                value += fc(i, in_start_a + jj, in_start_b + kk) * basis0(i) * basis1(in_start_a + jj) *
                         basis2(in_start_b + kk) *
                         args_solve.wts1(args_solve.inv_index_translation1[j], jj) *
                         args_solve.wts2(args_solve.inv_index_translation2[k], kk);
            }
        }
    } else if (c == 1) {
        const long long in_start_a = i * args_solve.degree[0];
        const long long in_start_b = k * args_solve.degree[2];
        for (long long jj = 0; jj < args_solve.degree[0]; ++jj) {
            for (long long kk = 0; kk < args_solve.degree[2]; ++kk) {
                value += fc(in_start_a + jj, j, in_start_b + kk) * basis0(in_start_a + jj) * basis1(j) *
                         basis2(in_start_b + kk) *
                         args_solve.wts0(args_solve.inv_index_translation0[i], jj) *
                         args_solve.wts2(args_solve.inv_index_translation2[k], kk);
            }
        }
    } else if (c == 2) {
        const long long in_start_a = i * args_solve.degree[0];
        const long long in_start_b = j * args_solve.degree[1];
        for (long long jj = 0; jj < args_solve.degree[0]; ++jj) {
            for (long long kk = 0; kk < args_solve.degree[1]; ++kk) {
                value += fc(in_start_a + jj, in_start_b + kk, k) * basis0(in_start_a + jj) * basis1(in_start_b + kk) *
                         basis2(k) *
                         args_solve.wts0(args_solve.inv_index_translation0[i], jj) *
                         args_solve.wts1(args_solve.inv_index_translation1[j], kk);
            }
        }
    }

    f_eval_aux(i, j, k) = value;
}
