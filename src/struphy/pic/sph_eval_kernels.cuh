#pragma once
#include "struphy/kernel_arguments/pusher_args.cuh"
#include "struphy/pic/sph_smoothing_kernels.cuh"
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
 * SPH evaluation at one point as a sum over all markers, as in sph_eval_kernels.naive_evaluation_kernel. Holes and
 * ghost particles (copies of markers already counted, id = -2) are skipped; O(n_markers).
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker).
 * @param eta1, eta2, eta3 Evaluation point in logical space.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param index Marker row of the coefficient that multiplies the smoothing kernel.
 * @param kernel_type Number of the smoothing kernel (or of a component of its gradient).
 * @param h1, h2, h3 Kernel width in each direction.
 * @return out, the sum over the markers of coefficient times smoothing kernel.
 */
__device__ inline double naive_evaluation_kernel(const MarkerArgs& args_markers, double eta1, double eta2, double eta3,
                                                 const Array1D<bool>& holes, bool periodic1, bool periodic2,
                                                 bool periodic3, int index, int kernel_type, double h1, double h2,
                                                 double h3) {
    const Array2D<double>& markers = args_markers.markers;

    long long n_particles = markers.shape[1];
    // CUDA-only: the last row holds the marker id
    long long id_row = markers.shape[0] - 1;
    double out = 0.0;
    for (long long p = 0; p < n_particles; ++p) {
        // skip holes and ghost particles (copies of markers already counted, id = -2)
        if (!holes(p) && markers(id_row, p) != -2.0) {
            double r1 = distance(eta1, markers(0, p), periodic1);
            double r2 = distance(eta2, markers(1, p), periodic2);
            double r3 = distance(eta3, markers(2, p), periodic3);
            out += markers(index, p) *
                   sph_smoothing_kernels::smoothing_kernel(kernel_type, r1, r2, r3, h1, h2, h3);
        }
    }
    return out;
}

/**
 * SPH evaluation at one point as a sum over the markers in the 27 neighbouring boxes, as in
 * sph_eval_kernels.box_based_kernel. Holes are skipped, ghost particles are included; the markers are summed in the
 * order of pyccel.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); only read.
 * @param eta1, eta2, eta3 Evaluation point in logical space.
 * @param loc_box Box of the evaluation point.
 * @param boxes Box array: the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param index Marker row of the coefficient that multiplies the smoothing kernel.
 * @param kernel_type Number of the smoothing kernel (or of a component of its gradient).
 * @param h1, h2, h3 Kernel width in each direction.
 * @return out, the sum over the markers of coefficient times smoothing kernel.
 */
__device__ inline double box_based_kernel(const MarkerArgs& args_markers, double eta1, double eta2, double eta3,
                                          long long loc_box, const Array2D<long long>& boxes,
                                          const Array2D<long long>& neighbours, const Array1D<bool>& holes,
                                          bool periodic1, bool periodic2, bool periodic3, int index, int kernel_type,
                                          double h1, double h2, double h3) {
    const Array2D<double>& markers = args_markers.markers;

    double out = 0.0;
    for (int neigh = 0; neigh < 27; ++neigh) {
        long long box_to_search = neighbours(loc_box, neigh);
        long long c = 0;
        // loop over all particles in a box
        while (boxes(box_to_search, c) != -1) {
            long long p = boxes(box_to_search, c);
            c += 1;
            if (!holes(p)) {
                double r1 = distance(eta1, markers(0, p), periodic1);
                double r2 = distance(eta2, markers(1, p), periodic2);
                double r3 = distance(eta3, markers(2, p), periodic3);
                out += markers(index, p) *
                       sph_smoothing_kernels::smoothing_kernel(kernel_type, r1, r2, r3, h1, h2, h3);
            }
        }
    }
    return out;
}
}  // namespace struphy_cuda::sph_eval_kernels
