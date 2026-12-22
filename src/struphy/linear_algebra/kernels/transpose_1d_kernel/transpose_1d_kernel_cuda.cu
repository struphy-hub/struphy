#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Transpose of a stencil matrix, matT = mat.T on the owned rows of matT, as in
 * transpose_1d_kernel_kernels.transpose_1d_kernel.
 *
 * One thread per entry (row, d1) of matT (n_threads = matT.size, see __init__.py), the last axis varying fastest; each
 * thread copies one entry. A thread outside the owned rows of matT, or at a diagonal the pyccel kernel does not write
 * (d1 >= 2 * p_in + add in the last owned row), returns without writing.
 *
 * @param mat Matrix data, ghost regions included.
 * @param matT Data of the transposed matrix; the owned rows are written.
 * @param s_in, p_in Start index and padding of the domain of matT (codomain of mat).
 * @param add 1 if the last owned row has all 2 * p_in + 1 diagonals, 0 if it has one less.
 * @param s_out, e_out, p_out Start index, end index (inclusive) and padding of the codomain of matT (domain of mat).
 */
extern "C" __global__ void transpose_1d_kernel(Array2D<double> mat, Array2D<double> matT, int s_in, int p_in, int add,
                                               int s_out, int e_out, int p_out) {
    CUNUMPY_THREAD_1D(thread, matT.size());

    const long long d1 = thread % matT.shape[1];
    const long long i1_loc = thread / matT.shape[1] - p_out;  // local row index of matT
    const long long i1 = s_out + i1_loc;  // global row index of matT = global column index of mat
    if (i1 < s_out || i1 > e_out) return;

    // last row treated separately
    if (d1 >= 2 * p_in + (i1 == e_out ? add : 1)) return;

    const long long j1 = i1 - p_in + d1;   // global column index of matT
    const long long j1_loc = j1 - s_in;    // local column index of matT = local row index of mat

    matT(p_out + i1_loc, d1) = mat(p_in + j1_loc, p_out + i1 - j1);
}
