// Device versions of the helpers in local_projectors_kernels.py, for the kernels in feec/local_projectors/kernels.
#pragma once
#include "cunumpy/array_view.cuh"

namespace struphy_cuda::local_projectors_kernels {

/**
 * Compute by how much the indices must be shifted to loop over the evaluation points, as in
 * local_projectors_kernels.compute_shifts.
 *
 * @param IoH Interpolation (false) or histopolation (true) in each direction [3].
 * @param p Degrees of the B-splines (not the D-splines) in each direction [3].
 * @param B_nbasis Number of B-splines in each direction [3].
 * @param shift Output: shift of the quasi-point indices in each direction [3].
 */
__device__ inline void compute_shifts(const bool* IoH, const long long* p, const long long* B_nbasis,
                                      long long* shift)
{
    for (int i = 0; i < 3; ++i) {
        // Histopolation
        if (IoH[i]) {
            if (p[i] == 1 && B_nbasis[i] != 1) {
                shift[i] = -2 * B_nbasis[i] + 1;
            } else {
                shift[i] = -2 * B_nbasis[i];
            }
        }
        // Interpolation
        else {
            shift[i] = -2 * B_nbasis[i];
        }
    }
}

/**
 * Number of interpolation or histopolation weights of one FE coefficient, as in
 * local_projectors_kernels.get_local_problem_size.
 *
 * @param periodic Periodic (true) or clamped (false) splines in each direction [3].
 * @param p Degrees of the B-splines in each direction [3].
 * @param IoH Interpolation (false) or histopolation (true) in each direction [3].
 * @param lenj Output: number of weights in each direction [3] (pyccel returns the three entries).
 */
__device__ inline void get_local_problem_size(const bool* periodic, const long long* p, const bool* IoH,
                                              long long* lenj)
{
    for (int h = 0; h < 3; ++h) {
        // Interpolation
        if (!IoH[h]) {
            lenj[h] = 2 * p[h] - 1;
        }
        // Histopolation
        else {
            if (periodic[h]) {
                lenj[h] = 2 * p[h];
            } else {
                lenj[h] = 4 * p[h] - 4;
            }
        }
    }
}

/**
 * Start and end indices of the quasi-interpolation points of the i-th FE coefficient, as in
 * local_projectors_kernels.select_quasi_points.
 *
 * All divisions by two are exact (products of two consecutive integers), so the integer arithmetic gives the values
 * of the floating-point expressions of the pyccel function.
 *
 * @param i Index of the FE coefficient.
 * @param p Degree of the B-splines.
 * @param Nbasis Number of B-splines.
 * @param periodic Periodic (true) or clamped (false) boundary conditions.
 * @param start Output: first point (inclusive); 0 for clamped splines of degree 1, which are not implemented.
 * @param end Output: last point (exclusive).
 */
__device__ inline void select_quasi_points(long long i, long long p, long long Nbasis, bool periodic,
                                           long long& start, long long& end)
{
    start = 0;
    end = 0;

    if (periodic) {
        start = 2 * i;
        end = 2 * p - 1 + 2 * i;
        return;
    }

    // Special case p = 1
    if (p == 1) return;

    // Case p > 1
    if (i <= 1) {
        start = (p + 1) * i;
        end = (p + 1) * (i + 1);
    } else if (1 < i && i <= (p - 2)) {
        start = i * p + ((i - 1) * i) / 2 + 1;
        end = start + p + i;
    } else if ((p - 1) <= i && i <= (Nbasis - p)) {
        start = p * p + ((p - 3) * (p - 2)) / 2 - 1;
        start += 2 * (i - p + 1);
        end = start + 2 * p - 1;
    } else if ((Nbasis - p) < i && i < (Nbasis - 1)) {
        start = (p - 2) * p + ((p - 3) * (p - 2)) / 2 + 2 * Nbasis;
        start += 2 * (i + p - Nbasis - 1) * (p - 1) - ((i - Nbasis + p - 2) * (i - Nbasis + p - 1)) / 2;
        end = start + Nbasis + p - i - 1;
    } else if (i == (Nbasis - 1)) {
        // the start of the points of coefficient Nbasis - 2
        i = Nbasis - 2;
        if (i <= 1) {
            start = (p + 1) * i;
        } else if (1 < i && i <= (p - 2)) {
            start = i * p + ((i - 1) * i) / 2 + 1;
        } else if ((p - 1) <= i && i <= (Nbasis - p)) {
            start = p * p + ((p - 3) * (p - 2)) / 2 - 1;
            start += 2 * (i - p + 1);
        } else if ((Nbasis - p) < i && i < (Nbasis - 1)) {
            start = (p - 2) * p + ((p - 3) * (p - 2)) / 2 + 2 * Nbasis;
            start += 2 * (i + p - Nbasis - 1) * (p - 1) - ((i - Nbasis + p - 2) * (i - Nbasis + p - 1)) / 2;
        }

        start += p + 1;
        end = start + p + 1;
    }
}

/**
 * Column of a StencilMatrix relative to its row, as in local_projectors_kernels.find_relative_col.
 *
 * @param col Global column index.
 * @param row Global row index.
 * @param Nbasis Number of B- or D-splines in this direction.
 * @param periodic True for periodic boundary conditions: the shorter way around the domain is taken.
 * @return relativecol, the position of col relative to row.
 */
__device__ inline long long find_relative_col(long long col, long long row, long long Nbasis, bool periodic)
{
    long long relativecol;
    if (!periodic) {
        relativecol = col - row;
    }
    // In the periodic case we must account for the possible looping of the basis functions
    else {
        if (col <= row) {
            if (llabs(col - row) <= llabs(col + Nbasis - row)) {
                relativecol = col - row;
            } else {
                relativecol = col + Nbasis - row;
            }
        } else {
            if (llabs(col - row) <= llabs(col - Nbasis - row)) {
                relativecol = col - row;
            } else {
                relativecol = col - Nbasis - row;
            }
        }
    }
    return relativecol;
}

/**
 * Whether column col can be non-zero in one row with periodic boundary conditions: the loop body of
 * local_projectors_kernels.get_rows_periodic, which sets aux[row - starts] = 1 for the rows where this holds.
 *
 * @param row Global row index.
 * @param modl The left-most non-zero column of the row is row + modl.
 * @param modr The columns up to row + modr - 1 are non-zero.
 * @param Nbasis Number of basis functions in this direction.
 * @param col Index of the B- or D-spline.
 * @return True if col is one of these columns (modulo Nbasis).
 */
__device__ inline bool get_rows_periodic(long long row, long long modl, long long modr, long long Nbasis,
                                         long long col)
{
    for (long long modifier = modl; modifier < modr; ++modifier) {
        // Python's % of a possibly negative number
        if (col == ((row + modifier) % Nbasis + Nbasis) % Nbasis) return true;
    }
    return false;
}

/**
 * Whether a local row lies in one of the regions of non-zero rows of a basis function: the loops over rows0, rows1 and
 * rows2 that set compute0, compute1 and compute2 in the pyccel kernels solve_local_main_loop_weighted and
 * assemble_basis_projection_operator_local (CUDA-only helper).
 *
 * @param counter Local row index (0 is the first row of this process).
 * @param rows First row of each region.
 * @param rowe Last row (inclusive) of each region, same length as rows.
 * @return True if rows(i) <= counter <= rowe(i) for some region i.
 */
__device__ inline bool is_in_row_regions(long long counter, const Array1D<long long>& rows,
                                         const Array1D<long long>& rowe)
{
    for (long long i = 0; i < rows.size(); ++i) {
        if (counter >= rows(i) && counter <= rowe(i)) return true;
    }
    return false;
}

}  // namespace struphy_cuda::local_projectors_kernels
