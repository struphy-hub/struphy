// CUDA version of get_dofs_local_1_form_ec_component_weighted (get_dofs_local_1_form_ec_component_weighted_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/kernel_arguments/local_projectors_args.cuh"

/**
 * Degrees of freedom of the c-th component of a 1-form times a basis function for the local projectors, as in
 * get_dofs_local_1_form_ec_component_weighted_kernels.get_dofs_local_1_form_ec_component_weighted: Gauss-Legendre
 * quadrature of fc * basis0 * basis1 * basis2 in direction c.
 *
 * One thread per entry (i, j, k) of f_eval_aux (see __init__.py), which computes the quadrature sum of its entry in
 * the order of the pyccel kernel. Entries where the basis function vanishes (absolute value below 1e-16 at an
 * interpolation point, or arezeroc == 0 for an interval) are left unchanged.
 *
 * @param args_solve Properties of the local projector: degrees, quadrature weights and index translations are used.
 * @param fc Values of the c-th component at the quadrature points in direction c (degree[c] consecutive points per
 *   interval) and the interpolation points in the other directions.
 * @param basis0, basis1, basis2 Values of the basis function in directions 1, 2, 3 at the points of fc.
 * @param arezeroc For each interval in direction c: 0 if the basis function is zero at all its quadrature points,
 *   else 1.
 * @param f_eval_aux Degrees of freedom [interval or point per direction]; the results are added (not set).
 * @param c Component of the 1-form: 0, 1 or 2.
 */
extern "C" __global__ void get_dofs_local_1_form_ec_component_weighted(
    LocalProjectorsArgs args_solve, Array3D<double> fc, Array1D<double> basis0, Array1D<double> basis1,
    Array1D<double> basis2, Array1D<long long> arezeroc, Array3D<double> f_eval_aux, int c)
{
    CUNUMPY_THREAD_1D(thread, f_eval_aux.size());

    // CUDA-only: split the thread index into the pyccel loop variables (i, j, k), k fastest
    const long long k = thread % f_eval_aux.shape[2];
    const long long j = (thread / f_eval_aux.shape[2]) % f_eval_aux.shape[1];
    const long long i = thread / (f_eval_aux.shape[2] * f_eval_aux.shape[1]);

    const long long p = args_solve.degree[c];

    const bool computei = c == 0 ? arezeroc(i) != 0 : fabs(basis0(i)) >= 1e-16;
    if (!computei) return;
    const bool computej = c == 1 ? arezeroc(j) != 0 : fabs(basis1(j)) >= 1e-16;
    if (!computej) return;
    const bool computek = c == 2 ? arezeroc(k) != 0 : fabs(basis2(k)) >= 1e-16;
    if (!computek) return;

    double value = f_eval_aux(i, j, k);  // CUDA-only: the entry of this thread

    if (c == 0) {
        const long long in_start = i * p;
        for (long long ii = 0; ii < p; ++ii) {
            value += fc(in_start + ii, j, k) * basis0(in_start + ii) * basis1(j) * basis2(k) *
                     args_solve.wts0(args_solve.inv_index_translation0[i], ii);
        }
    } else if (c == 1) {
        const long long in_start = j * p;
        for (long long ii = 0; ii < p; ++ii) {
            value += fc(i, in_start + ii, k) * basis0(i) * basis1(in_start + ii) * basis2(k) *
                     args_solve.wts1(args_solve.inv_index_translation1[j], ii);
        }
    } else if (c == 2) {
        const long long in_start = k * p;
        for (long long ii = 0; ii < p; ++ii) {
            value += fc(i, j, in_start + ii) * basis0(i) * basis1(j) * basis2(in_start + ii) *
                     args_solve.wts2(args_solve.inv_index_translation2[k], ii);
        }
    }

    f_eval_aux(i, j, k) = value;
}
