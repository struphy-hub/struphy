#pragma once
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/kernel_arguments/pusher_args.cuh"
#include "struphy/pic/sph_radial_kernels.cuh"
/** Device versions of the single-point SPH evaluations in struphy.pic.sph_eval_kernels. */
namespace struphy_cuda::sph_eval_kernels {
/**
 * Signed one-dimensional distance x - y, as in sph_eval_kernels.distance.
 *
 * @param x, y Two coordinates on the domain.
 * @param periodic Whether to fold the distance into [-1/2, 1/2], the shortest path across the periodic boundary.
 * @return d, the distance.
 */
__device__ inline double distance(double x, double y, bool periodic) {
    double d = x - y;
    if (periodic) {
        if (d > 0.5) {
            while (d > 0.5) d -= 1.0;
        } else if (d < -0.5) {
            while (d < -0.5) d += 1.0;
        }
    }
    return d;
}

/**
 * Map a logical coordinate of a mirrored ghost particle back into the unit interval, as in sph_eval_kernels.fold.
 *
 * @param eta Logical coordinate, in (-1, 2).
 * @return -eta if eta < 0, 2 - eta if eta > 1, else eta.
 */
__device__ inline double fold(double eta) {
    if (eta < 0.0) return -eta;
    if (eta > 1.0) return 2.0 - eta;
    return eta;
}

/**
 * Clamp a logical coordinate to the unit interval, as in sph_eval_kernels.clamp.
 *
 * @param eta Logical coordinate.
 * @return eta restricted to [0, 1].
 */
__device__ inline double clamp(double eta) {
    if (eta < 0.0) return 0.0;
    if (eta > 1.0) return 1.0;
    return eta;
}

/**
 * Store the physical position of one marker (or ghost particle), as one iteration of the loop in
 * sph_eval_kernels.physical_positions. A mirrored ghost particle outside of the unit cube gets the first-order
 * extrapolation F(eta_f) + DF(eta_w) (eta - eta_f) from the folded position eta_f and the wall position eta_w.
 *
 * @param p Marker of the thread; pyccel loops over all markers.
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); rows x_idx to x_idx + 2 are written.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param holes Hole mask; holes are skipped.
 * @param x_idx First of the three marker rows for the physical position.
 */
__device__ inline void physical_positions(long long p, const MarkerArgs& args_markers, const DomainArgs& args_domain,
                                          const Array1D<bool>& holes, int x_idx) {
    const Array2D<double>& markers = args_markers.markers;
    double eta[3], eta_f[3], eta_w[3], x_f[3], dfm[9];

    if (holes(p)) return;
    bool mirrored = false;
    for (int i = 0; i < 3; ++i) {
        eta[i] = markers(i, p);
        eta_f[i] = fold(eta[i]);
        eta_w[i] = clamp(eta[i]);
        if (eta[i] < 0.0 || eta[i] > 1.0) mirrored = true;
    }

    evaluation_kernels::f(eta_f[0], eta_f[1], eta_f[2], args_domain, x_f);
    if (mirrored) {
        evaluation_kernels::df(eta_w[0], eta_w[1], eta_w[2], args_domain, dfm);
        for (int i = 0; i < 3; ++i) {
            markers(x_idx + i, p) = x_f[i];
            for (int k = 0; k < 3; ++k) markers(x_idx + i, p) += dfm[3 * i + k] * (eta[k] - eta_f[k]);
        }
    } else {
        for (int i = 0; i < 3; ++i) markers(x_idx + i, p) = x_f[i];
    }
}

/**
 * Physical distance vector from marker p to the point x, with periodic images and projected onto the resolved
 * directions, as in sph_eval_kernels.distance_vector.
 *
 * @param markers Marker array (n_cols x n_markers), physical positions at x_idx.
 * @param p Marker.
 * @param x1, x2, x3 Physical position of the evaluation point.
 * @param eta1, eta2, eta3 Logical position of the evaluation point (to count periodic images).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param period Period vectors (3 x 3), row i for logical direction i (zero if not periodic).
 * @param proj Projection onto the directions resolved by the kernel (3 x 3).
 * @param x_idx First of the three marker rows with the physical position.
 * @param r_out Output: the distance vector (length 3).
 * @return The length of r_out.
 *
 * rint rounds half to even, as Python's round.
 */
__device__ inline double distance_vector(const Array2D<double>& markers, long long p, double x1, double x2, double x3,
                                         double eta1, double eta2, double eta3, bool periodic1, bool periodic2,
                                         bool periodic3, const Array2D<double>& period, const Array2D<double>& proj,
                                         int x_idx, double* r_out) {
    double dx[3] = {x1 - markers(x_idx, p), x2 - markers(x_idx + 1, p), x3 - markers(x_idx + 2, p)};

    if (periodic1) {
        double k = rint(eta1 - markers(0, p));
        for (int c = 0; c < 3; ++c) dx[c] -= k * period(0, c);
    }
    if (periodic2) {
        double k = rint(eta2 - markers(1, p));
        for (int c = 0; c < 3; ++c) dx[c] -= k * period(1, c);
    }
    if (periodic3) {
        double k = rint(eta3 - markers(2, p));
        for (int c = 0; c < 3; ++c) dx[c] -= k * period(2, c);
    }

    double r2 = 0.0;
    for (int c = 0; c < 3; ++c) {
        r_out[c] = proj(c, 0) * dx[0] + proj(c, 1) * dx[1] + proj(c, 2) * dx[2];
        r2 += r_out[c] * r_out[c];
    }
    return sqrt(r2);
}

/**
 * SPH sum at one point over all markers, as in sph_eval_kernels.naive_physical: out[0] = sum_j c_j W_h(|r_j|) and
 * out[1:4] = sum_j c_j grad W_h(r_j). Holes and ghost particles (copies of markers already counted, id = -2) are
 * skipped; O(n_markers).
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); only read.
 * @param x1, x2, x3 Physical evaluation point.
 * @param eta1, eta2, eta3 Logical evaluation point (to count periodic images).
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param period Period vectors (3 x 3), row i for logical direction i (zero if not periodic).
 * @param proj Projection onto the directions resolved by the kernel (3 x 3).
 * @param x_idx First of the three marker rows with the physical position.
 * @param index Marker row of the coefficients c_j.
 * @param kernel Kernel id, see sph_radial_kernels.
 * @param dim Number of directions resolved by the kernel.
 * @param h Kernel width in physical units.
 * @param scale Factor multiplying the kernel (1 / physical measure of the unresolved directions).
 * @param out Output (length 4): value and physical gradient.
 */
__device__ inline void naive_physical(const MarkerArgs& args_markers, double x1, double x2, double x3, double eta1,
                                      double eta2, double eta3, const Array1D<bool>& holes, bool periodic1,
                                      bool periodic2, bool periodic3, const Array2D<double>& period,
                                      const Array2D<double>& proj, int x_idx, int index, int kernel, int dim, double h,
                                      double scale, double* out) {
    const Array2D<double>& markers = args_markers.markers;
    long long n_cols_markers = markers.shape[1];
    // CUDA-only: the last row holds the marker id
    long long id_row = markers.shape[0] - 1;
    double r_vec[3];

    for (int c = 0; c < 4; ++c) out[c] = 0.0;
    for (long long p = 0; p < n_cols_markers; ++p) {
        if (holes(p) || markers(id_row, p) == -2.0) continue;
        double r = distance_vector(markers, p, x1, x2, x3, eta1, eta2, eta3, periodic1, periodic2, periodic3, period,
                                   proj, x_idx, r_vec);
        if (r >= h) continue;
        double coeff = markers(index, p) * scale;
        out[0] += coeff * sph_radial_kernels::kernel_value(kernel, dim, r, h);
        if (r > 0.0) {
            double dw = coeff * sph_radial_kernels::kernel_dr(kernel, dim, r, h) / r;
            for (int c = 0; c < 3; ++c) out[1 + c] += dw * r_vec[c];
        }
    }
}

/**
 * SPH sums at one point over the markers in the 27 neighbouring boxes, for n_idx consecutive coefficient rows, as in
 * sph_eval_kernels.box_based_columns: values[a] = sum_j c_aj W_h(|r_j|) and grads[3 a + c] = sum_j c_aj (grad
 * W_h)_c(r_j) with c_aj = markers(first_idx + a, j). Holes are skipped, ghost particles are included; the markers are
 * summed in the order of pyccel.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); only read.
 * @param x1, x2, x3 Physical evaluation point.
 * @param eta1, eta2, eta3 Logical evaluation point (to count periodic images).
 * @param loc_box Box of the evaluation point.
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param period Period vectors (3 x 3), row i for logical direction i (zero if not periodic).
 * @param proj Projection onto the directions resolved by the kernel (3 x 3).
 * @param x_idx First of the three marker rows with the physical position.
 * @param first_idx First marker row of the coefficients.
 * @param n_idx Number of coefficient rows.
 * @param kernel Kernel id, see sph_radial_kernels.
 * @param dim Number of directions resolved by the kernel.
 * @param h Kernel width in physical units.
 * @param scale Factor multiplying the kernel (1 / physical measure of the unresolved directions).
 * @param values Output, length n_idx.
 * @param grads Output, n_idx x 3 row-major.
 */
__device__ inline void box_based_columns(const MarkerArgs& args_markers, double x1, double x2, double x3, double eta1,
                                         double eta2, double eta3, long long loc_box, const Array2D<long long>& boxes,
                                         const Array2D<long long>& neighbours, const Array1D<bool>& holes,
                                         bool periodic1, bool periodic2, bool periodic3, const Array2D<double>& period,
                                         const Array2D<double>& proj, int x_idx, int first_idx, int n_idx, int kernel,
                                         int dim, double h, double scale, double* values, double* grads) {
    const Array2D<double>& markers = args_markers.markers;
    double r_vec[3];

    for (int a = 0; a < n_idx; ++a) {
        values[a] = 0.0;
        for (int c = 0; c < 3; ++c) grads[3 * a + c] = 0.0;
    }
    for (int neigh = 0; neigh < 27; ++neigh) {
        long long box_to_search = neighbours(loc_box, neigh);
        long long n = 0;
        while (boxes(box_to_search, n) != -1) {
            long long p = boxes(box_to_search, n);
            n += 1;
            if (holes(p)) continue;
            double r = distance_vector(markers, p, x1, x2, x3, eta1, eta2, eta3, periodic1, periodic2, periodic3,
                                       period, proj, x_idx, r_vec);
            if (r >= h) continue;
            double w = scale * sph_radial_kernels::kernel_value(kernel, dim, r, h);
            double dw = 0.0;
            if (r > 0.0) dw = scale * sph_radial_kernels::kernel_dr(kernel, dim, r, h) / r;
            for (int a = 0; a < n_idx; ++a) {
                double coeff = markers(first_idx + a, p);
                values[a] += coeff * w;
                for (int c = 0; c < 3; ++c) grads[3 * a + c] += coeff * dw * r_vec[c];
            }
        }
    }
}

/**
 * SPH sum at one point over the markers in the 27 neighbouring boxes, as in sph_eval_kernels.box_based_physical:
 * out[0] = sum_j c_j W_h(|r_j|) and out[1:4] = sum_j c_j grad W_h(r_j). In pyccel a loop of its own, here
 * box_based_columns for one coefficient row.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); only read.
 * @param x1, x2, x3 Physical evaluation point.
 * @param eta1, eta2, eta3 Logical evaluation point (to count periodic images).
 * @param loc_box Box of the evaluation point.
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param period Period vectors (3 x 3), row i for logical direction i (zero if not periodic).
 * @param proj Projection onto the directions resolved by the kernel (3 x 3).
 * @param x_idx First of the three marker rows with the physical position.
 * @param index Marker row of the coefficients c_j.
 * @param kernel Kernel id, see sph_radial_kernels.
 * @param dim Number of directions resolved by the kernel.
 * @param h Kernel width in physical units.
 * @param scale Factor multiplying the kernel (1 / physical measure of the unresolved directions).
 * @param out Output (length 4): value and physical gradient.
 */
__device__ inline void box_based_physical(const MarkerArgs& args_markers, double x1, double x2, double x3, double eta1,
                                          double eta2, double eta3, long long loc_box, const Array2D<long long>& boxes,
                                          const Array2D<long long>& neighbours, const Array1D<bool>& holes,
                                          bool periodic1, bool periodic2, bool periodic3, const Array2D<double>& period,
                                          const Array2D<double>& proj, int x_idx, int index, int kernel, int dim,
                                          double h, double scale, double* out) {
    box_based_columns(args_markers, x1, x2, x3, eta1, eta2, eta3, loc_box, boxes, neighbours, holes, periodic1,
                      periodic2, periodic3, period, proj, x_idx, index, 1, kernel, dim, h, scale, out, out + 1);
}
}  // namespace struphy_cuda::sph_eval_kernels
