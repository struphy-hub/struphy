#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/sph_eval_kernels.cuh"

using namespace struphy_cuda;

/**
 * Velocity update of PushVinSPHpressure with the polytropic (gamma = 5/3) closure, as in
 * push_v_sph_pressure_ideal_gas_kernels.push_v_sph_pressure_ideal_gas.
 *
 * v_p += dt (g - DF^(-T) sum_i w_i (kappa rho(eta_p)^(gamma-2) + kappa rho(eta_i)^(gamma-2))
 * grad W_h(eta_p - eta_i)); one thread per marker. Neighbours are read at their position and at the rows weight_idx and
 * first_free_idx + 2, which no thread writes; only the velocity of the marker of this thread is changed.
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices; the density
 * rho(eta_p) at first_free_idx and the coefficient w_i rho(eta_i)^(gamma-2) at first_free_idx + 2, both from
 * sph_pressure_coeffs; the box number in row n_cols - 2.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param boxes Box array (one row per box): the markers in each box, then -1.
 * @param neighbours The 27 neighbouring boxes of each box.
 * @param holes Hole mask (n_markers).
 * @param periodic1, periodic2, periodic3 Whether each direction is periodic.
 * @param kernel_type Number of the smoothing kernel (the gradient components are kernel_type + 1, 2, 3).
 * @param h1, h2, h3 Kernel width in each direction.
 * @param gravity Constant acceleration g (three Cartesian components).
 * @param kappa Polytropic coefficient.
 *
 * Markers with valid_mks == false (holes and ghost particles) are not pushed. The pyccel kernel writes out the
 * three components of grad_u one by one; here they are a loop over j.
 */
extern "C" __global__ void push_v_sph_pressure_ideal_gas(double dt, int stage, MarkerArgs args_markers,
                                                         DomainArgs args_domain, Array2D<long long> boxes,
                                                         Array2D<long long> neighbours, Array1D<bool> holes,
                                                         bool periodic1, bool periodic2, bool periodic3,
                                                         int kernel_type, double h1, double h2, double h3,
                                                         Array1D<double> gravity, double kappa) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // allocate arrays
    double grad_u[3] = {0.0, 0.0, 0.0};
    double grad_u_cart[3], tmp1[9], dfinv[9], dfinvT[9];

    // get marker arguments
    Array2D<double>& markers = args_markers.markers;
    int weight_idx = args_markers.weight_idx;
    int first_free_idx = args_markers.first_free_idx;
    const bool* valid_mks = args_markers.valid_mks;
    long long n_cols = markers.shape[0];

    const double gamma = 5.0 / 3.0;

    if (!valid_mks[ip]) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);
    double n_at_eta = markers(first_free_idx, ip);
    long long loc_box = (long long)markers(n_cols - 2, ip);

    // CUDA-only: number of directions the smoothing kernel depends on; the other components of grad_u stay 0
    int n_components = kernel_type >= 670 ? 3 : (kernel_type >= 340 ? 2 : 1);
    for (int j = 0; j < n_components; ++j) {
        grad_u[j] = sph_eval_kernels::box_based_kernel(args_markers, eta1, eta2, eta3, loc_box, boxes, neighbours,
                                                       holes, periodic1, periodic2, periodic3, weight_idx,
                                                       kernel_type + 1 + j, h1, h2, h3);
        grad_u[j] *= kappa * pow(n_at_eta, gamma - 2.0);

        // CUDA-only name: sum2, sum4, sum6 in pyccel
        double sum = sph_eval_kernels::box_based_kernel(args_markers, eta1, eta2, eta3, loc_box, boxes, neighbours,
                                                        holes, periodic1, periodic2, periodic3, first_free_idx + 2,
                                                        kernel_type + 1 + j, h1, h2, h3);
        sum *= kappa;
        grad_u[j] += sum;
    }

    // push to Cartesian coordinates
    evaluation_kernels::df_inv(eta1, eta2, eta3, args_domain, tmp1, false, dfinv);
    linalg_kernels::transpose(dfinv, dfinvT);
    linalg_kernels::matrix_vector(dfinvT, grad_u, grad_u_cart);

    // update velocities
    for (int j = 0; j < 3; ++j) markers(3 + j, ip) -= dt * (grad_u_cart[j] - gravity(j));
}
