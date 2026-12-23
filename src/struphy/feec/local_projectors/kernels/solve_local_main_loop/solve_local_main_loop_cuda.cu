// CUDA version of solve_local_main_loop (solve_local_main_loop_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/kernel_arguments/local_projectors_args.cuh"
#include "struphy/feec/local_projectors_kernels.cuh"

using namespace struphy_cuda;

/**
 * FE coefficients of the local projectors from the degrees of freedom, as in
 * solve_local_main_loop_kernels.solve_local_main_loop.
 *
 * One thread per entry of out, ghost regions included (the launch size is out.size, see __init__.py, so that no index
 * range has to be read back from the device). A thread computes the coefficient (i0, i1, i2) of its entry with the
 * sums of the pyccel kernel, in the same order; threads of entries in the ghost regions return.
 *
 * @param args_solve Properties of the local projector: weights, index ranges and index translations.
 * @param rhs Degrees of freedom at the local points or intervals of this process.
 * @param out FE coefficients (the _data of a StencilVector); only the entries owned by this process are written.
 */
extern "C" __global__ void solve_local_main_loop(LocalProjectorsArgs args_solve, Array3D<double> rhs,
                                                 Array3D<double> out)
{
    CUNUMPY_THREAD_1D(thread, out.size());

    // CUDA-only: entry of out of this thread minus the pads = the pyccel counters of the local coefficients
    const long long counteri2 = thread % out.shape[2] - args_solve.pds[2];
    const long long counteri1 = (thread / out.shape[2]) % out.shape[1] - args_solve.pds[1];
    const long long counteri0 = thread / (out.shape[2] * out.shape[1]) - args_solve.pds[0];

    const long long i0 = args_solve.starts[0] + counteri0;
    const long long i1 = args_solve.starts[1] + counteri1;
    const long long i2 = args_solve.starts[2] + counteri2;

    // ghost regions
    if (counteri0 < 0 || i0 > args_solve.ends[0]) return;
    if (counteri1 < 0 || i1 > args_solve.ends[1]) return;
    if (counteri2 < 0 || i2 > args_solve.ends[2]) return;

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
                auxL3 += args_solve.wij2(i2, j3) * rhs(pos1, pos2, pos3);
            }
            auxL2 += args_solve.wij1(i1, j2) * auxL3;
        }
        L123 += args_solve.wij0(i0, j1) * auxL2;
    }

    out(args_solve.pds[0] + counteri0, args_solve.pds[1] + counteri1, args_solve.pds[2] + counteri2) = L123;
}
