#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Velocity update of PushVinViscousPotential, as in push_v_viscosity_kernels.push_v_viscosity.
 *
 * v_p,j -= dt / det DF(eta_p) sum_k sum_i c_jk(i) (grad W_h)_k(eta_p - eta_i), with the coefficients c_jk(i) of the
 * viscosity tensor in Piola form; one thread per marker. Neighbours are read at their position and at the coefficient
 * rows, which no thread writes; only the velocity of the marker of this thread is changed.
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices; c_jk, from
 * sph_viscosity_tensor, in row first_free_idx + 3 (j + 1) + k and the box number in row n_cols - 2.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param kernel_type Number of the smoothing kernel (the gradient components are kernel_type + 1, 2, 3).
 * @param h1, h2, h3 Kernel width in each direction.
 *
 * Markers with valid_mks == false (holes and ghost particles) are not pushed.
 */
extern "C" __global__ void push_v_viscosity(double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain,
                                            Array2D<long long> boxes, Array2D<long long> neighbours,
                                            Array1D<bool> holes, bool periodic1, bool periodic2, bool periodic3,
                                            int kernel_type, double h1, double h2, double h3) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate arrays
    double tmp1[9];

    // get marker arguments
    Array2D<double>& markers = args_markers.markers;
    int first_free_idx = args_markers.first_free_idx;
    const bool* valid_mks = args_markers.valid_mks;
    long long n_cols = markers.shape[0];
    double f_visc[3] = {0.0, 0.0, 0.0};

    if (!valid_mks[ip]) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);
    long long loc_box = (long long)markers(n_cols - 2, ip);

    for (int j = 0; j < 3; ++j) {      // row of viscosity tensor
        for (int k = 0; k < 3; ++k) {  // column = derivative direction
            int coeff_idx = first_free_idx + 3 * (j + 1) + k;
            f_visc[j] += sph_eval_kernels::box_based_kernel(args_markers, eta1, eta2, eta3, loc_box, boxes, neighbours,
                                                            holes, periodic1, periodic2, periodic3, coeff_idx,
                                                            kernel_type + 1 + k, h1, h2, h3);
        }
    }

    // Cartesian divergence from Piola form: divide by the Jacobian determinant
    double detdf = evaluation_kernels::det_df(eta1, eta2, eta3, args_domain, tmp1);

    // update velocities
    for (int j = 0; j < 3; ++j) markers(3 + j, ip) -= dt * f_visc[j] / detdf;
}
