// CUDA version of assemble_basis_projection_operator_local (assemble_basis_projection_operator_local_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/feec/local_projectors_kernels.cuh"

using namespace struphy_cuda;

/**
 * Store the FE coefficients of one projected basis function in its column of the StencilMatrix, as in
 * assemble_basis_projection_operator_local_kernels.assemble_basis_projection_operator_local.
 *
 * One thread per local row (count0, count1, count2), i.e. per entry of coeff (see __init__.py). Each thread writes at
 * most one matrix entry, of its own row, so there are no races. Rows outside of the row regions of the basis function
 * and rows whose diagonal does not fit the stencil are skipped.
 *
 * @param starts, ends First and last (inclusive) global row on this process [3].
 * @param pds Paddings (ghost regions) of mat [3].
 * @param periodic Periodic (true) or clamped (false) splines in each direction [3].
 * @param p Degrees of the B-splines [3].
 * @param col Global column index in each direction [3].
 * @param VNbasis Number of basis functions of the input space [3].
 * @param mat StencilMatrix data (rows with ghost regions..., diagonals...); the entries of column col are set.
 * @param coeff FE coefficients of the rows of this process [ends + 1 - starts].
 * @param rows0, rows1, rows2 First local row of each region with non-zero coefficients, per direction.
 * @param rowe0, rowe1, rowe2 Last local row (inclusive) of each region, per direction.
 */
extern "C" __global__ void assemble_basis_projection_operator_local(
    const long long* starts, const long long* ends, const long long* pds, const bool* periodic, const long long* p,
    const long long* col, const long long* VNbasis, Array6D<double> mat, Array3D<double> coeff,
    Array1D<long long> rows0, Array1D<long long> rows1, Array1D<long long> rows2, Array1D<long long> rowe0,
    Array1D<long long> rowe1, Array1D<long long> rowe2)
{
    CUNUMPY_THREAD_1D(thread, coeff.size());

    // CUDA-only: split the thread index into the pyccel counters, count2 fastest
    const long long count2 = thread % coeff.shape[2];
    const long long count1 = (thread / coeff.shape[2]) % coeff.shape[1];
    const long long count0 = thread / (coeff.shape[2] * coeff.shape[1]);

    const long long row0 = starts[0] + count0;
    const long long row1 = starts[1] + count1;
    const long long row2 = starts[2] + count2;
    if (row0 > ends[0] || row1 > ends[1] || row2 > ends[2]) return;

    // rows with a non-zero FE coefficient, based on the current basis function (compute0, compute1, compute2)
    if (!local_projectors_kernels::is_in_row_regions(count0, rows0, rowe0)) return;
    if (!local_projectors_kernels::is_in_row_regions(count1, rows1, rowe1)) return;
    if (!local_projectors_kernels::is_in_row_regions(count2, rows2, rowe2)) return;

    const long long relativecol0 = local_projectors_kernels::find_relative_col(col[0], row0, VNbasis[0], periodic[0]);
    if (relativecol0 < -p[0] || relativecol0 > p[0]) return;
    const long long relativecol1 = local_projectors_kernels::find_relative_col(col[1], row1, VNbasis[1], periodic[1]);
    if (relativecol1 < -p[1] || relativecol1 > p[1]) return;
    const long long relativecol2 = local_projectors_kernels::find_relative_col(col[2], row2, VNbasis[2], periodic[2]);
    if (relativecol2 < -p[2] || relativecol2 > p[2]) return;

    mat(count0 + pds[0], count1 + pds[1], count2 + pds[2], relativecol0 + p[0], relativecol1 + p[1],
        relativecol2 + p[2]) = coeff(count0, count1, count2);
}
