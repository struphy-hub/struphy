#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Stencil matrix-vector product out = mat @ x on the owned rows, as in matvec_3d_kernel_kernels.matvec_3d_kernel.
 *
 * One thread per entry of out (n_threads = out.size, see __init__.py), the last axis varying fastest. A thread outside
 * the owned rows returns without writing, so the padding of out is left as it is, as in pyccel. The eight loop nests of
 * the pyccel kernel (interior rows and last row, per direction) differ only in the number of diagonals, computed here
 * per row. The diagonals are summed in the pyccel order.
 *
 * All index arguments have one entry per direction:
 *
 * @param mat Matrix data, shape (rows of out with padding..., 2 * p_in + 1 diagonals...).
 * @param x Data of the domain vector, ghost regions included.
 * @param out Data of the codomain vector; the owned rows are written.
 * @param s_in, p_in Start indices and paddings of the domain.
 * @param add 1 if the last owned row has all 2 * p_in + 1 diagonals, 0 if it has one less.
 * @param s_out, e_out, p_out Start indices, end indices (inclusive) and paddings of the codomain.
 */
extern "C" __global__ void matvec_3d_kernel(Array6D<double> mat, Array3D<double> x, Array3D<double> out,
                                            const long long* s_in, const long long* p_in, const long long* add,
                                            const long long* s_out, const long long* e_out, const long long* p_out) {
    CUNUMPY_THREAD_1D(thread, out.size());

    // local row indices
    const long long i1_loc = thread / (out.shape[1] * out.shape[2]) - p_out[0];
    const long long i2_loc = (thread / out.shape[2]) % out.shape[1] - p_out[1];
    const long long i3_loc = thread % out.shape[2] - p_out[2];

    // global row indices
    const long long i1 = s_out[0] + i1_loc;
    const long long i2 = s_out[1] + i2_loc;
    const long long i3 = s_out[2] + i3_loc;
    if (i1 < s_out[0] || i1 > e_out[0]) return;
    if (i2 < s_out[1] || i2 > e_out[1]) return;
    if (i3 < s_out[2] || i3 > e_out[2]) return;

    // CUDA-only: number of diagonals of this row per direction; last row treated separately
    const long long n_d1 = 2 * p_in[0] + (i1 == e_out[0] ? add[0] : 1);
    const long long n_d2 = 2 * p_in[1] + (i2 == e_out[1] ? add[1] : 1);
    const long long n_d3 = 2 * p_in[2] + (i3 == e_out[2] ? add[2] : 1);

    double val = 0.0;
    for (long long d1 = 0; d1 < n_d1; ++d1) {
        for (long long d2 = 0; d2 < n_d2; ++d2) {
            for (long long d3 = 0; d3 < n_d3; ++d3) {
                val += mat(p_out[0] + i1_loc, p_out[1] + i2_loc, p_out[2] + i3_loc, d1, d2, d3) *
                       x(i1 + d1 - s_in[0], i2 + d2 - s_in[1], i3 + d3 - s_in[2]);
            }
        }
    }

    out(p_out[0] + i1_loc, p_out[1] + i2_loc, p_out[2] + i3_loc) = val;
}
