#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Velocity update of PushVinSPHpressure with the polytropic closure, as in
 * push_v_sph_pressure_ideal_gas_kernels.push_v_sph_pressure_ideal_gas.
 *
 * v_p += dt (g - kappa sum_j w_j (rho_p^(gamma-2) + rho_j^(gamma-2)) grad W_h(x_p - x_j)) in physical space; one thread
 * per marker. Neighbours are read at their position and at the rows weight_idx and first_free_idx + 2, which no thread
 * writes; only the velocity of the marker of this thread is changed.
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices; the density
 * rho_p at first_free_idx and the coefficient w_j rho_j^(gamma-2) at first_free_idx + 2, both from sph_pressure_coeffs;
 * the box number in row n_cols - 2.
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
 * @param gravity Constant acceleration g (three Cartesian components).
 * @param kappa Polytropic coefficient.
 * @param gamma Polytropic exponent.
 *
 * Markers with valid_mks == false (holes and ghost particles) are not pushed.
 */
extern "C" __global__ void push_v_sph_pressure_ideal_gas(double dt, int stage, MarkerArgs args_markers,
                                                         DomainArgs args_domain, Array2D<long long> boxes,
                                                         Array2D<long long> neighbours, Array1D<bool> holes,
                                                         bool periodic1, bool periodic2, bool periodic3,
                                                         Array2D<double> period, Array2D<double> proj, int x_idx,
                                                         int kernel, int dim, double h, double scale,
                                                         Array1D<double> gravity, double kappa, double gamma) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate arrays
    double val_w[1], grad_w[3], val_c[1], grad_c[3];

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

    // rho_p^(gamma - 2)
    double rho_fac = pow(markers(first_free_idx, ip), gamma - 2.0);

    // sum_j w_j grad W_h and sum_j c_j grad W_h
    sph_eval_kernels::box_based_columns(args_markers, x1, x2, x3, eta1, eta2, eta3, loc_box, boxes, neighbours, holes,
                                        periodic1, periodic2, periodic3, period, proj, x_idx, weight_idx, 1, kernel,
                                        dim, h, scale, val_w, grad_w);
    sph_eval_kernels::box_based_columns(args_markers, x1, x2, x3, eta1, eta2, eta3, loc_box, boxes, neighbours, holes,
                                        periodic1, periodic2, periodic3, period, proj, x_idx, first_free_idx + 2, 1,
                                        kernel, dim, h, scale, val_c, grad_c);

    // update velocities
    for (int k = 0; k < 3; ++k) markers(3 + k, ip) -= dt * (kappa * (rho_fac * grad_w[k] + grad_c[k]) - gravity(k));
}
