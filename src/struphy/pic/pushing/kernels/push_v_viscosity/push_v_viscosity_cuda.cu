#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Velocity update of PushVinViscousPotential, as in push_v_viscosity_kernels.push_v_viscosity.
 *
 * v_p,j -= dt / rho_p sum_m sum_i c_jm(i) d_m W_h(x_p - x_i) in physical space, with the coefficients
 * c_jm(i) = w_i sigma_jm(i) / rho_i and the density rho_p evaluated here; one thread per marker. Neighbours are read at
 * their position and at the weight and coefficient rows, which no thread writes; only the velocity of the marker of
 * this thread is changed.
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices; c_jm, from
 * sph_viscosity_tensor, in row first_free_idx + 3 (j + 1) + m and the box number in row n_cols - 2.
 * @param args_domain Mapping arguments (unused; the physical positions are read from the markers).
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param period Period vectors (3 x 3), row i for logical direction i (zero if not periodic).
 * @param proj Projection onto the directions resolved by the kernel (3 x 3).
 * @param x_idx First of the three marker rows with the physical position.
 * @param kernel Kernel id, see sph_radial_kernels.
 * @param dim Number of directions resolved by the kernel.
 * @param h Kernel width in physical units.
 * @param scale Factor multiplying the kernel (1 / physical measure of the unresolved directions).
 *
 * Markers with valid_mks == false (holes and ghost particles) are not pushed.
 */
extern "C" __global__ void push_v_viscosity(double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain,
                                            Array2D<long long> boxes, Array2D<long long> neighbours,
                                            Array1D<bool> holes, bool periodic1, bool periodic2, bool periodic3,
                                            Array2D<double> period, Array2D<double> proj, int x_idx, int kernel,
                                            int dim, double h, double scale) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate arrays
    double rho_val[1], rho_grad[3], s_val[9], s_grad[27];

    // get marker arguments
    Array2D<double>& markers = args_markers.markers;
    int weight_idx = args_markers.weight_idx;
    int first_free_idx = args_markers.first_free_idx;
    const bool* valid_mks = args_markers.valid_mks;
    long long n_cols = markers.shape[0];

    if (!valid_mks[ip]) return;

    // physical and logical position
    double x1 = markers(x_idx, ip);
    double x2 = markers(x_idx + 1, ip);
    double x3 = markers(x_idx + 2, ip);
    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);
    long long loc_box = (long long)markers(n_cols - 2, ip);

    // density and derivatives of the nine stress coefficients
    sph_eval_kernels::box_based_columns(args_markers, x1, x2, x3, eta1, eta2, eta3, loc_box, boxes, neighbours, holes,
                                        periodic1, periodic2, periodic3, period, proj, x_idx, weight_idx, 1, kernel,
                                        dim, h, scale, rho_val, rho_grad);
    sph_eval_kernels::box_based_columns(args_markers, x1, x2, x3, eta1, eta2, eta3, loc_box, boxes, neighbours, holes,
                                        periodic1, periodic2, periodic3, period, proj, x_idx, first_free_idx + 3, 9,
                                        kernel, dim, h, scale, s_val, s_grad);

    // update velocities
    for (int j = 0; j < 3; ++j) {
        double div_s = s_grad[3 * (3 * j)] + s_grad[3 * (3 * j + 1) + 1] + s_grad[3 * (3 * j + 2) + 2];
        markers(3 + j, ip) -= dt * div_s / rho_val[0];
    }
}
