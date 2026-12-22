// CUDA version of assemble_dofs_for_weighted_basisfuns_3d
// (assemble_dofs_for_weighted_basisfuns_3d_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/feec/kernels/assemble_dofs_for_weighted_basisfuns.cuh"

using namespace struphy_cuda;

/**
 * Matrix A_(i,j) = DOFS_i(fun * Lambda^in_j) of a basis projection operator, written to the data of a StencilMatrix, as
 * in assemble_dofs_for_weighted_basisfuns_3d_kernels.assemble_dofs_for_weighted_basisfuns_3d.
 *
 * One thread per entry of `mat` (see __init__.py), the last index fastest. The pyccel kernel sets mat to zero and adds
 * the contributions of all intervals; here a thread collects the contributions to its own entry, in the order of
 * pyccel, and overwrites it. So there are no concurrent writes, and the zeroing and the assembly fit into one launch.
 * A thread first finds the intervals of its DOF (per direction one, or two if the histopolation cell is split), then
 * keeps the basis functions whose column index is its own. Entries without contributions are set to zero.
 *
 * @param mat Output, _data of the StencilMatrix (rows with ghost regions..., diagonals...); overwritten.
 * @param starts_in, ends_in Start and end indices of the input space on this process (not used, as in pyccel).
 * @param pads_in Paddings of the input space.
 * @param starts_out Start indices of the output space on this process.
 * @param ends_out End indices of the output space on this process (not used, as in pyccel).
 * @param pads_out Paddings of the output space.
 * @param fun_q Function at the points (nq * interval + point) of each direction.
 * @param wts1, wts2, wts3 Quadrature weights [interval, point].
 * @param span1, span2, span3 Knot span index of the input space at each point [interval, point].
 * @param basis1, basis2, basis3 Non-zero basis functions of the input space [interval, point, basis function].
 * @param sub1, sub2, sub3 Sub-interval index (0 or 1) of each interval.
 * @param dim1_in, dim2_in, dim3_in Dimension of the input space, per direction.
 * @param dim1_out, dim2_out, dim3_out Dimension of the output space, per direction.
 * @param p1_out, p2_out, p3_out Spline degree of the output space, per direction.
 */
extern "C" __global__ void assemble_dofs_for_weighted_basisfuns_3d(
    Array6D<double> mat, Array1D<long long> starts_in, Array1D<long long> ends_in, Array1D<long long> pads_in,
    Array1D<long long> starts_out, Array1D<long long> ends_out, Array1D<long long> pads_out, Array3D<double> fun_q,
    Array2D<double> wts1, Array2D<double> wts2, Array2D<double> wts3, Array2D<long long> span1,
    Array2D<long long> span2, Array2D<long long> span3, Array3D<double> basis1, Array3D<double> basis2,
    Array3D<double> basis3, Array1D<long long> sub1, Array1D<long long> sub2, Array1D<long long> sub3, int dim1_in,
    int dim2_in, int dim3_in, int dim1_out, int dim2_out, int dim3_out, int p1_out, int p2_out, int p3_out)
{
    CUNUMPY_THREAD_1D(thread, mat.shape[0] * mat.shape[1] * mat.shape[2] * mat.shape[3] * mat.shape[4] * mat.shape[5]);

    // CUDA-only: the entry mat(row1, row2, row3, col1_mat, col2_mat, col3_mat) of this thread
    long long rest = thread;
    const long long col3_mat = rest % mat.shape[5]; rest /= mat.shape[5];
    const long long col2_mat = rest % mat.shape[4]; rest /= mat.shape[4];
    const long long col1_mat = rest % mat.shape[3]; rest /= mat.shape[3];
    const long long row3 = rest % mat.shape[2]; rest /= mat.shape[2];
    const long long row2 = rest % mat.shape[1]; rest /= mat.shape[1];
    const long long row1 = rest;

    // paddings for distributed stencil matrix of input space
    const long long pi1 = pads_in(0);
    const long long pi2 = pads_in(1);
    const long long pi3 = pads_in(2);

    // start indices and paddings for distributed stencil matrix of output space
    const long long so1 = starts_out(0);
    const long long so2 = starts_out(1);
    const long long so3 = starts_out(2);
    const long long po1 = pads_out(0);
    const long long po2 = pads_out(1);
    const long long po3 = pads_out(2);

    // spline degrees of input space
    const long long p1 = basis1.shape[2] - 1;
    const long long p2 = basis2.shape[2] - 1;
    const long long p3 = basis3.shape[2] - 1;

    // number of quadrature points
    const long long nq1 = span1.shape[1];
    const long long nq2 = span2.shape[1];
    const long long nq3 = span3.shape[1];

    // find column index for _data
    const long long cut1 = dim1_out <= dim1_in ? p1 : p1_out;
    const long long cut2 = dim2_out <= dim2_in ? p2 : p2_out;
    const long long cut3 = dim3_out <= dim3_in ? p3 : p3_out;

    // local DOF index (row index: padding + local index)
    const long long i = row1 - po1;
    const long long j = row2 - po2;
    const long long k = row3 - po3;

    // CUDA-only: the intervals (either element or sub-interval thereof) of this DOF
    long long ii_begin, ii_end;
    long long jj_begin, jj_end;
    long long kk_begin, kk_end;
    if (!assemble_dofs_for_weighted_basisfuns::find_intervals(sub1, i, ii_begin, ii_end) ||
        !assemble_dofs_for_weighted_basisfuns::find_intervals(sub2, j, jj_begin, jj_end) ||
        !assemble_dofs_for_weighted_basisfuns::find_intervals(sub3, k, kk_begin, kk_end)) {
        mat(row1, row2, row3, col1_mat, col2_mat, col3_mat) = 0.0;
        return;
    }

    // CUDA-only: sum of the contributions to this entry
    double entry = 0.0;

    for (long long ii = ii_begin; ii < ii_end; ++ii) {
        for (long long jj = jj_begin; jj < jj_end; ++jj) {
            for (long long kk = kk_begin; kk < kk_end; ++kk) {
                // quadrature point index in interval
                for (long long iq = 0; iq < nq1; ++iq) {
                    for (long long jq = 0; jq < nq2; ++jq) {
                        for (long long kq = 0; kq < nq3; ++kq) {
                            const double funval = fun_q(nq1 * ii + iq, nq2 * jj + jq, nq3 * kk + kq) *
                                                  wts1(ii, iq) * wts2(jj, jq) * wts3(kk, kq);

                            // basis function of input space
                            for (long long b1 = 0; b1 < p1 + 1; ++b1) {
                                const long long m = span1(ii, iq) - p1 + b1;  // global index
                                const long long col1 = assemble_dofs_for_weighted_basisfuns::column_index(
                                    m, i + so1, cut1, dim1_in, pi1);
                                if (col1 != col1_mat) continue;
                                const double val1 = funval * basis1(ii, iq, b1);

                                for (long long b2 = 0; b2 < p2 + 1; ++b2) {
                                    const long long n = span2(jj, jq) - p2 + b2;  // global index
                                    const long long col2 = assemble_dofs_for_weighted_basisfuns::column_index(
                                        n, j + so2, cut2, dim2_in, pi2);
                                    if (col2 != col2_mat) continue;
                                    const double val2 = val1 * basis2(jj, jq, b2);

                                    for (long long b3 = 0; b3 < p3 + 1; ++b3) {
                                        const long long o = span3(kk, kq) - p3 + b3;  // global index
                                        const long long col3 = assemble_dofs_for_weighted_basisfuns::column_index(
                                            o, k + so3, cut3, dim3_in, pi3);
                                        if (col3 != col3_mat) continue;
                                        const double value = val2 * basis3(kk, kq, b3);

                                        entry += value;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    mat(row1, row2, row3, col1_mat, col2_mat, col3_mat) = entry;
}
