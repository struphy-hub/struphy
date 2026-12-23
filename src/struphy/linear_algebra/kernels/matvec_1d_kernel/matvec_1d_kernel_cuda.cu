#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Stencil matrix-vector product out = mat @ x on the owned rows, as in matvec_1d_kernel_kernels.matvec_1d_kernel.
 *
 * One thread per entry of out (n_threads = out.size, see __init__.py). A thread outside the owned rows returns without
 * writing, so the padding of out is left as it is, as in pyccel. The diagonals are summed in the pyccel order.
 *
 * @param mat Matrix data, shape (rows of out with padding, 2 * p_in + 1 diagonals).
 * @param x Data of the domain vector, ghost regions included.
 * @param out Data of the codomain vector; the owned rows are written.
 * @param s_in, p_in Start index and padding of the domain.
 * @param add 1 if the last owned row has all 2 * p_in + 1 diagonals, 0 if it has one less.
 * @param s_out, e_out, p_out Start index, end index (inclusive) and padding of the codomain.
 */
extern "C" __global__ void matvec_1d_kernel(Array2D<double> mat, Array1D<double> x, Array1D<double> out, int s_in,
                                            int p_in, int add, int s_out, int e_out, int p_out) {
    CUNUMPY_THREAD_1D(thread, out.size());

    const long long i1_loc = thread - p_out;  // local row index
    const long long i1 = s_out + i1_loc;      // global row index
    if (i1 < s_out || i1 > e_out) return;

    // CUDA-only: number of diagonals of this row; last row treated separately
    const int n_d1 = (i1 == e_out) ? 2 * p_in + add : 2 * p_in + 1;

    double val = 0.0;
    for (int d1 = 0; d1 < n_d1; ++d1) val += mat(p_out + i1_loc, d1) * x(i1 + d1 - s_in);

    out(p_out + i1_loc) = val;
}
