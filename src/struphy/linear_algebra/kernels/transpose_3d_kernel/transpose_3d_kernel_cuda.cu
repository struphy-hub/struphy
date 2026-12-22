#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Transpose of a stencil matrix, matT = mat.T on the owned rows of matT, as in
 * transpose_3d_kernel_kernels.transpose_3d_kernel.
 *
 * One thread per entry (rows..., d1, d2, d3) of matT (n_threads = matT.size, see __init__.py), the last axis varying
 * fastest; each thread copies one entry. A thread outside the owned rows of matT, or at a diagonal the pyccel kernel
 * does not write (in the last owned row of direction k, the diagonals from 2 * p_in[k] + add[k] on), returns without
 * writing. This covers the eight loop nests of the pyccel kernel.
 *
 * All index arguments have one entry per direction:
 *
 * @param mat Matrix data, ghost regions included, shape (rows..., diagonals...).
 * @param matT Data of the transposed matrix; the owned rows are written.
 * @param s_in, p_in Start indices and paddings of the domain of matT (codomain of mat).
 * @param add 1 if the last owned row has all 2 * p_in + 1 diagonals, 0 if it has one less.
 * @param s_out, e_out, p_out Start indices, end indices (inclusive) and paddings of the codomain of matT (domain of
 *        mat).
 */
extern "C" __global__ void transpose_3d_kernel(Array6D<double> mat, Array6D<double> matT, const long long* s_in,
                                               const long long* p_in, const long long* add, const long long* s_out,
                                               const long long* e_out, const long long* p_out) {
    CUNUMPY_THREAD_1D(thread, matT.size());

    // CUDA-only: split the thread index into the entry of matT, d3 fastest
    long long rest = thread;
    const long long d3 = rest % matT.shape[5]; rest /= matT.shape[5];
    const long long d2 = rest % matT.shape[4]; rest /= matT.shape[4];
    const long long d1 = rest % matT.shape[3]; rest /= matT.shape[3];

    // local row indices of matT
    const long long i3_loc = rest % matT.shape[2] - p_out[2]; rest /= matT.shape[2];
    const long long i2_loc = rest % matT.shape[1] - p_out[1]; rest /= matT.shape[1];
    const long long i1_loc = rest - p_out[0];

    // global row indices of matT = global column indices of mat
    const long long i1 = s_out[0] + i1_loc;
    const long long i2 = s_out[1] + i2_loc;
    const long long i3 = s_out[2] + i3_loc;
    if (i1 < s_out[0] || i1 > e_out[0]) return;
    if (i2 < s_out[1] || i2 > e_out[1]) return;
    if (i3 < s_out[2] || i3 > e_out[2]) return;

    // last row of each direction treated separately
    if (d1 >= 2 * p_in[0] + (i1 == e_out[0] ? add[0] : 1)) return;
    if (d2 >= 2 * p_in[1] + (i2 == e_out[1] ? add[1] : 1)) return;
    if (d3 >= 2 * p_in[2] + (i3 == e_out[2] ? add[2] : 1)) return;

    // global column indices of matT
    const long long j1 = i1 - p_in[0] + d1;
    const long long j2 = i2 - p_in[1] + d2;
    const long long j3 = i3 - p_in[2] + d3;

    // local column indices of matT = local row indices of mat
    const long long j1_loc = j1 - s_in[0];
    const long long j2_loc = j2 - s_in[1];
    const long long j3_loc = j3 - s_in[2];

    matT(p_out[0] + i1_loc, p_out[1] + i2_loc, p_out[2] + i3_loc, d1, d2, d3) =
        mat(p_in[0] + j1_loc, p_in[1] + j2_loc, p_in[2] + j3_loc, p_out[0] + i1 - j1, p_out[1] + i2 - j2,
            p_out[2] + i3 - j3);
}
