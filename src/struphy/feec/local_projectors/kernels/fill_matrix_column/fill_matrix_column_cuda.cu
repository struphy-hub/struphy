// CUDA version of fill_matrix_column (fill_matrix_column_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Fill column col of a dense matrix with the FE coefficients of this process, as in
 * fill_matrix_column_kernels.fill_matrix_column.
 *
 * One thread per entry of coeff, ghost regions included (the launch size is coeff.size, see __init__.py, so that no
 * index range has to be read back from the device); threads of entries in the ghost regions return. Each thread writes
 * the matrix entry of its own row.
 *
 * @param starts, ends First and last (inclusive) global index of the coefficients on this process [3].
 * @param pds Paddings (ghost regions) of coeff [3].
 * @param col Column to fill.
 * @param VNbasis Number of basis functions of the output space [3].
 * @param mat Dense matrix [flattened global row, column]; the entries of the local rows in column col are set.
 * @param coeff FE coefficients (the _data of a StencilVector).
 */
extern "C" __global__ void fill_matrix_column(const long long* starts, const long long* ends, const long long* pds,
                                              int col, const long long* VNbasis, Array2D<double> mat,
                                              Array3D<double> coeff)
{
    CUNUMPY_THREAD_1D(thread, coeff.size());

    // CUDA-only: entry of coeff of this thread minus the pads = the pyccel counters of the local rows
    const long long count2 = thread % coeff.shape[2] - pds[2];
    const long long count1 = (thread / coeff.shape[2]) % coeff.shape[1] - pds[1];
    const long long count0 = thread / (coeff.shape[2] * coeff.shape[1]) - pds[0];

    const long long row0 = starts[0] + count0;
    const long long row1 = starts[1] + count1;
    const long long row2 = starts[2] + count2;

    // ghost regions
    if (count0 < 0 || row0 > ends[0]) return;
    if (count1 < 0 || row1 > ends[1]) return;
    if (count2 < 0 || row2 > ends[2]) return;

    const long long row = row2 + row1 * VNbasis[2] + row0 * VNbasis[2] * VNbasis[1];
    mat(row, col) = coeff(pds[0] + count0, pds[1] + count1, pds[2] + count2);
}
