// CUDA version of get_dofs_local_1_form_ec_component (get_dofs_local_1_form_ec_component_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/kernel_arguments/local_projectors_args.cuh"

/**
 * Degrees of freedom of the c-th component of a 1-form for the local projectors, as in
 * get_dofs_local_1_form_ec_component_kernels.get_dofs_local_1_form_ec_component: Gauss-Legendre quadrature of f3 in
 * direction c.
 *
 * One thread per entry (i, j, k) of f_eval_aux (see __init__.py), which computes the quadrature sum of its entry in
 * the order of the pyccel kernel.
 *
 * @param args_solve Properties of the local projector: degrees, quadrature weights and index translations are used.
 * @param f3 Values of the c-th component at the quadrature points in direction c (degree[c] consecutive points per
 *   interval) and the interpolation points in the other directions.
 * @param f_eval_aux Degrees of freedom [interval or point per direction]; the results are added (not set).
 * @param c Component of the 1-form: 0, 1 or 2.
 */
extern "C" __global__ void get_dofs_local_1_form_ec_component(LocalProjectorsArgs args_solve, Array3D<double> f3,
                                                              Array3D<double> f_eval_aux, int c)
{
    CUNUMPY_THREAD_1D(thread, f_eval_aux.size());

    // CUDA-only: split the thread index into the pyccel loop variables (i, j, k), k fastest
    const long long k = thread % f_eval_aux.shape[2];
    const long long j = (thread / f_eval_aux.shape[2]) % f_eval_aux.shape[1];
    const long long i = thread / (f_eval_aux.shape[2] * f_eval_aux.shape[1]);

    const long long p = args_solve.degree[c];
    const Array2D<double>& wts = c == 0 ? args_solve.wts0 : (c == 1 ? args_solve.wts1 : args_solve.wts2);
    const long long* inv_index_translation =
        c == 0 ? args_solve.inv_index_translation0
               : (c == 1 ? args_solve.inv_index_translation1 : args_solve.inv_index_translation2);

    double value = f_eval_aux(i, j, k);  // CUDA-only: the entry of this thread

    if (c == 0) {
        const long long in_start = i * p;
        for (long long ii = 0; ii < p; ++ii) {
            value += f3(in_start + ii, j, k) * wts(inv_index_translation[i], ii);
        }
    } else if (c == 1) {
        const long long in_start = j * p;
        for (long long ii = 0; ii < p; ++ii) {
            value += f3(i, in_start + ii, k) * wts(inv_index_translation[j], ii);
        }
    } else if (c == 2) {
        const long long in_start = k * p;
        for (long long ii = 0; ii < p; ++ii) {
            value += f3(i, j, in_start + ii) * wts(inv_index_translation[k], ii);
        }
    }

    f_eval_aux(i, j, k) = value;
}
