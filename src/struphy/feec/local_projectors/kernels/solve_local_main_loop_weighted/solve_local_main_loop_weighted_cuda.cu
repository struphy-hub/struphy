// CUDA version of solve_local_main_loop_weighted (solve_local_main_loop_weighted_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/kernel_arguments/local_projectors_args.cuh"
#include "struphy/feec/local_projectors_kernels.cuh"

using namespace struphy_cuda;

/**
 * FE coefficients of the local projectors for a function times a basis function, from the degrees of freedom, as in
 * solve_local_main_loop_weighted_kernels.solve_local_main_loop_weighted.
 *
 * One thread per entry of out, i.e. per local coefficient (counteri0, counteri1, counteri2) (see __init__.py), which
 * computes the sums of the pyccel kernel in the same order. Coefficients outside of the row regions of the basis
 * function are left unchanged.
 *
 * @param args_solve Properties of the local projector: weights, index ranges and index translations.
 * @param rhs Degrees of freedom at the local points or intervals of this process.
 * @param rows0, rows1, rows2 First local row of each region with non-zero coefficients, per direction.
 * @param rowe0, rowe1, rowe2 Last local row (inclusive) of each region, per direction.
 * @param out FE coefficients owned by this process [ends + 1 - starts], without ghost regions.
 * @param basis0, basis1, basis2 Values of the basis function at the local points, per direction; only used for
 *   space_key 0 and 4 (H1 and H1vec), where rhs does not contain them yet.
 */
extern "C" __global__ void solve_local_main_loop_weighted(LocalProjectorsArgs args_solve, Array3D<double> rhs,
                                                          Array1D<long long> rows0, Array1D<long long> rows1,
                                                          Array1D<long long> rows2, Array1D<long long> rowe0,
                                                          Array1D<long long> rowe1, Array1D<long long> rowe2,
                                                          Array3D<double> out, Array1D<double> basis0,
                                                          Array1D<double> basis1, Array1D<double> basis2)
{
    CUNUMPY_THREAD_1D(thread, out.size());

    // CUDA-only: split the thread index into the pyccel counters, counteri2 fastest
    const long long counteri2 = thread % out.shape[2];
    const long long counteri1 = (thread / out.shape[2]) % out.shape[1];
    const long long counteri0 = thread / (out.shape[2] * out.shape[1]);

    const long long i0 = args_solve.starts[0] + counteri0;
    const long long i1 = args_solve.starts[1] + counteri1;
    const long long i2 = args_solve.starts[2] + counteri2;
    if (i0 > args_solve.ends[0] || i1 > args_solve.ends[1] || i2 > args_solve.ends[2]) return;

    // rows with a non-zero FE coefficient, based on the current basis function (compute0, compute1, compute2)
    if (!local_projectors_kernels::is_in_row_regions(counteri0, rows0, rowe0)) return;
    if (!local_projectors_kernels::is_in_row_regions(counteri1, rows1, rowe1)) return;
    if (!local_projectors_kernels::is_in_row_regions(counteri2, rows2, rowe2)) return;

    // the rhs must be multiplied by the basis functions only for the H1 and H1vec spaces
    const bool Need_basis = args_solve.space_key == 0 || args_solve.space_key == 4;

    long long lenj[3];  // lenj1, lenj2, lenj3 of the pyccel kernel
    local_projectors_kernels::get_local_problem_size(args_solve.periodic, args_solve.degree, args_solve.IoH, lenj);

    long long startj1, endj1, startj2, endj2, startj3, endj3;
    local_projectors_kernels::select_quasi_points(i0, args_solve.degree[0], args_solve.B_nbasis[0],
                                                  args_solve.periodic[0], startj1, endj1);
    local_projectors_kernels::select_quasi_points(i1, args_solve.degree[1], args_solve.B_nbasis[1],
                                                  args_solve.periodic[1], startj2, endj2);
    local_projectors_kernels::select_quasi_points(i2, args_solve.degree[2], args_solve.B_nbasis[2],
                                                  args_solve.periodic[2], startj3, endj3);

    // Weights wij that are zero (the padding of the clamped case) are skipped: their points may not be on this process.
    double L123 = 0.0;
    for (long long j1 = 0; j1 < lenj[0]; ++j1) {
        if (args_solve.wij0(i0, j1) == 0.0) continue;
        // position 1 to evaluate rhs, looping around in the periodic case
        const long long pos1 = startj1 + j1 < args_solve.original_size[0]
                                   ? args_solve.index_translation1[startj1 + j1]
                                   : args_solve.index_translation1[startj1 + j1 + args_solve.shift[0]];
        double auxL2 = 0.0;
        for (long long j2 = 0; j2 < lenj[1]; ++j2) {
            if (args_solve.wij1(i1, j2) == 0.0) continue;
            // position 2 to evaluate rhs
            const long long pos2 = startj2 + j2 < args_solve.original_size[1]
                                       ? args_solve.index_translation2[startj2 + j2]
                                       : args_solve.index_translation2[startj2 + j2 + args_solve.shift[1]];
            double auxL3 = 0.0;
            for (long long j3 = 0; j3 < lenj[2]; ++j3) {
                if (args_solve.wij2(i2, j3) == 0.0) continue;
                // position 3 to evaluate rhs
                const long long pos3 = startj3 + j3 < args_solve.original_size[2]
                                           ? args_solve.index_translation3[startj3 + j3]
                                           : args_solve.index_translation3[startj3 + j3 + args_solve.shift[2]];
                if (Need_basis) {
                    auxL3 += args_solve.wij2(i2, j3) * rhs(pos1, pos2, pos3) * basis2(pos3);
                } else {
                    auxL3 += args_solve.wij2(i2, j3) * rhs(pos1, pos2, pos3);
                }
            }
            if (Need_basis) {
                auxL2 += args_solve.wij1(i1, j2) * auxL3 * basis1(pos2);
            } else {
                auxL2 += args_solve.wij1(i1, j2) * auxL3;
            }
        }
        if (Need_basis) {
            L123 += args_solve.wij0(i0, j1) * auxL2 * basis0(pos1);
        } else {
            L123 += args_solve.wij0(i0, j1) * auxL2;
        }
    }

    out(counteri0, counteri1, counteri2) = L123;
}
