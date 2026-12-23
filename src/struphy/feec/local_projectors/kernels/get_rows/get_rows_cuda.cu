// CUDA version of get_rows (get_rows_kernels.py),
// with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/feec/local_projectors_kernels.cuh"

using namespace struphy_cuda;

/**
 * Mark the rows of this process in which a column of a BasisProjectionOperatorLocal can be non-zero, as in
 * get_rows_kernels.get_rows.
 *
 * One thread per row, i.e. per entry of aux, the only array argument (the default launch size). A thread evaluates the
 * sparsity pattern of its row and writes only its own entry.
 *
 * @param col Index of the B- or D-spline (the column).
 * @param starts, ends First and last (inclusive) global row on this process.
 * @param p Degree of the B-splines.
 * @param Nbasis Number of basis functions (columns) in this direction.
 * @param periodic Periodic (true) or clamped (false) boundary conditions.
 * @param IoH Interpolation (false) or histopolation (true).
 * @param BoD B-splines (false) or D-splines (true).
 * @param aux One entry per row (ends + 1 - starts), passed as zeros; set to 1 if the row can be non-zero.
 */
extern "C" __global__ void get_rows(int col, int starts, int ends, int p, int Nbasis, bool periodic, bool IoH, bool BoD,
                                    Array1D<long long> aux)
{
    CUNUMPY_THREAD_1D(count, aux.size());
    const long long row = starts + count;
    if (row > ends) return;

    bool non_zero = false;  // CUDA-only: whether aux is set to 1 for this row

    // Periodic boundary conditions
    if (periodic) {
        // Histopolation
        if (IoH) {
            // D-splines
            if (BoD) {
                non_zero = local_projectors_kernels::get_rows_periodic(row, -p + 1, p, Nbasis, col);
            }
            // B-splines
            else {
                non_zero = local_projectors_kernels::get_rows_periodic(row, -p + 1, p + 1, Nbasis, col);
            }
        }
        // Interpolation
        else {
            // D-splines
            if (BoD) {
                // Special case p = 1
                if (p == 1) {
                    non_zero = local_projectors_kernels::get_rows_periodic(row, -1, 1, Nbasis, col);
                } else {
                    non_zero = local_projectors_kernels::get_rows_periodic(row, -p + 1, p - 1, Nbasis, col);
                }
            }
            // B-splines
            else {
                non_zero = local_projectors_kernels::get_rows_periodic(row, -p + 1, p, Nbasis, col);
            }
        }
    }
    // Clamped boundary conditions
    else {
        // Histopolation
        if (IoH) {
            // D-splines
            if (BoD) {
                if (row >= 0 && row <= (p - 2) && col >= 0 && col <= row + p - 1) {
                    non_zero = true;
                } else if (row >= (p - 1) && row < (Nbasis + 1 - p) && col >= (row - p + 1) && col <= (row + p - 1)) {
                    non_zero = true;
                } else if (row >= (Nbasis + 1 - p) && row <= (Nbasis - 1) && col >= (row - p + 1) &&
                           col <= (Nbasis - 1)) {
                    non_zero = true;
                }
            }
            // B-splines
            else {
                if (row >= 0 && row <= (p - 2) && col >= 0 && col <= (row + p)) {
                    non_zero = true;
                } else if (row >= (p - 1) && row < (Nbasis - p) && col >= (row - p + 1) && col <= (row + p)) {
                    non_zero = true;
                } else if (row >= (Nbasis - p) && row <= (Nbasis - 2) && col >= (row - p + 1) && col <= (Nbasis - 1)) {
                    non_zero = true;
                }
            }
        }
        // Interpolation
        else {
            // D-splines
            if (BoD) {
                if (row == 0 && col <= (p - 1)) {
                    non_zero = true;
                } else if (row > 0 && row < (p - 1) && col <= (row + p - 2)) {
                    non_zero = true;
                } else if (row >= (p - 1) && row <= (Nbasis + 1 - p) && col >= (row - p + 1) && col <= (row + p - 2)) {
                    non_zero = true;
                } else if (row > (Nbasis + 1 - p) && row < Nbasis && col >= (row - p + 1) && col <= (Nbasis - 1)) {
                    non_zero = true;
                } else if (row == Nbasis && col >= (Nbasis - p) && col <= (Nbasis - 1)) {
                    non_zero = true;
                }
            }
            // B-splines
            else {
                if (row == 0 && col <= p) {
                    non_zero = true;
                } else if (row > 0 && row < (p - 1) && col <= (row + p - 1)) {
                    non_zero = true;
                } else if (row >= (p - 1) && row <= (Nbasis - p) && col >= (row - p + 1) && col <= (row + p - 1)) {
                    non_zero = true;
                } else if (row > (Nbasis - p) && row < (Nbasis - 1) && col >= (row - p + 1) && col <= (Nbasis - 1)) {
                    non_zero = true;
                } else if (row == (Nbasis - 1) && col >= (Nbasis - p - 1) && col <= (Nbasis - 1)) {
                    non_zero = true;
                }
            }
        }
    }

    if (non_zero) aux(count) = 1;
}
