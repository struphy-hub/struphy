#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/pushing/pusher_utilities_kernels.cuh"

using namespace struphy_cuda;

/**
 * One Newton iteration of the 1st-order (Itoh-Abe) discrete-gradient push of eta for the b x E* drift, as in
 * push_gc_bxEstar_dg_1st_order_newton_kernels.push_gc_bxEstar_dg_1st_order_newton.
 *
 * eta^{n+1,k+1} = eta^{n+1,k} - DF^-1 F with F(eta) = eta - eta^n - dt b_0^1(Z^n) x grad_I(eta, eta^n) / (sqrt(g)
 * B*_parallel)(Z^n), where grad_I is the Itoh-Abe discrete gradient of H and DF the 3x3 Jacobian of F; one thread per
 * marker. Read from the marker columns first_free_idx + 0, ..., 9, which the init and evaluation kernels wrote: H,
 * sqrt(g) B*_parallel and b_0^1 (three columns) at Z^n, H at eta_1^(n+1,k) and at (eta_1, eta_2)^(n+1,k), the first
 * component of grad H at eta_1^(n+1,k), and its first two components at (eta_1, eta_2)^(n+1,k).
 *
 * @param dt Time step.
 * @param stage Stage index (unused; part of the common pusher signature).
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments (used by the kinetic boundary conditions only).
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param epsilon Scaling parameter epsilon.
 * @param grad_b_full_1 Coefficients of the first component of grad |B| as a 1-form.
 * @param grad_b_full_2 Coefficients of the second component of grad |B| as a 1-form.
 * @param grad_b_full_3 Coefficients of the third component of grad |B| as a 1-form.
 * @param B_dot_b_coeffs Coefficients of the 0-form B . b.
 * @param e_field_1 Coefficients of the first component of the electric field as a 1-form.
 * @param e_field_2 Coefficients of the second component of the electric field as a 1-form.
 * @param e_field_3 Coefficients of the third component of the electric field as a 1-form.
 * @param phi_coeffs Coefficients of the 0-form electrostatic potential phi.
 * @param evaluate_e_field Whether the electric field and phi are evaluated (otherwise both are zero).
 *
 * Converged markers and holes (first_pusher_idx == -1) are skipped. The size of the update |eta^{n+1,k+1} -
 * eta^{n+1,k}| is written to residual_idx and the kinetic boundary conditions are applied after the update, with the
 * periodic shifts accumulated (newton = true).
 */
extern "C" __global__ void push_gc_bxEstar_dg_1st_order_newton(
    double dt, int stage, MarkerArgs args_markers, DomainArgs args_domain, DerhamArgs args_derham, double epsilon,
    Array3D<double> grad_b_full_1, Array3D<double> grad_b_full_2, Array3D<double> grad_b_full_3,
    Array3D<double> B_dot_b_coeffs, Array3D<double> e_field_1, Array3D<double> e_field_2, Array3D<double> e_field_3,
    Array3D<double> phi_coeffs, bool evaluate_e_field) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    int n_markers = args_markers.n_markers;
    if (ip >= n_markers) return;

    // allocate stack arrays
    double eta_k[3], eta_n[3], eta_k_shifted[3], eta_diff[3];
    double grad_H_12[2], grad_H[3];
    double unit_b1[3], e_field[3] = {0.0, 0.0, 0.0}, grad_I[3], func[3];
    double Dfunc[9], Dfunc_inv[9];

    // 3x3 matrices, row-major; the entries that are never assigned stay zero
    double Ddg[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double bcross_mat[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // intermediate k-vector
    double k[3];

    // get marker arguments
    int mu_idx = args_markers.mu_idx;
    int first_pusher_idx = args_markers.first_pusher_idx;
    int first_shift_idx = args_markers.first_shift_idx;
    int residual_idx = args_markers.residual_idx;
    int first_free_idx = args_markers.first_free_idx;

    // check if marker is converged or a hole
    if (args_markers.markers(first_pusher_idx, ip) == -1.0) return;

    for (int j = 0; j < 3; ++j) {
        eta_k[j] = args_markers.markers(j, ip);
        eta_n[j] = args_markers.markers(first_pusher_idx + j, ip);
        eta_k_shifted[j] = eta_k[j] + args_markers.markers(first_shift_idx + j, ip);
        eta_diff[j] = eta_k_shifted[j] - eta_n[j];
    }

    double v = args_markers.markers(3, ip);
    double mu = args_markers.markers(mu_idx, ip);

    // Hamiltonian at n
    double H_n = args_markers.markers(first_free_idx, ip);

    // Poisson matrix at n
    double b_star_parallel = args_markers.markers(first_free_idx + 1, ip);
    for (int j = 0; j < 3; ++j) unit_b1[j] = args_markers.markers(first_free_idx + 2 + j, ip);

    // Hamiltonian at eta_1^(n+1, k)
    double H_k1 = args_markers.markers(first_free_idx + 5, ip);

    // Hamiltonian at eta_1^(n+1, k), eta_2^(n+1, k)
    double H_k12 = args_markers.markers(first_free_idx + 6, ip);

    // 1st comp of gradient of Hamiltonian at eta_1^(n+1, k)
    double grad_H_1 = args_markers.markers(first_free_idx + 7, ip);

    // 1st and 2nd comps of gradient of Hamiltonian at eta_1^(n+1, k), eta_2^(n+1, k)
    for (int j = 0; j < 2; ++j) grad_H_12[j] = args_markers.markers(first_free_idx + 8 + j, ip);

    // evaluate H at (n+1, k): spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta_k[0], eta_k[1], eta_k[2], args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    double phi;
    if (evaluate_e_field)
        phi = evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, phi_coeffs);
    else
        phi = 0.0;

    double B_dot_b =
        evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, B_dot_b_coeffs);

    double H_k = epsilon * (v * v) / 2.0 + epsilon * mu * B_dot_b + phi;

    // compute grad_H at (n+1, k)
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, grad_b_full_1,
                                                 grad_b_full_2, grad_b_full_3, grad_H);

    for (int j = 0; j < 3; ++j) grad_H[j] *= epsilon * mu;

    if (evaluate_e_field) {
        evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, e_field_1, e_field_2,
                                                     e_field_3, e_field);

        for (int j = 0; j < 3; ++j) {
            e_field[j] *= -1.0;
            grad_H[j] += e_field[j];
        }
    }

    // compute the Itoh discrete gradient
    if (eta_diff[0] == 0.0)
        grad_I[0] = grad_H[0];
    else
        grad_I[0] = (H_k1 - H_n) / eta_diff[0];

    if (eta_diff[1] == 0.0)
        grad_I[1] = grad_H[1];
    else
        grad_I[1] = (H_k12 - H_k1) / eta_diff[1];

    if (eta_diff[2] == 0.0)
        grad_I[2] = grad_H[2];
    else
        grad_I[2] = (H_k - H_k12) / eta_diff[2];

    // compute matrix for cross product
    bcross_mat[1] = -unit_b1[2];
    bcross_mat[2] = unit_b1[1];
    bcross_mat[3] = unit_b1[2];
    bcross_mat[5] = -unit_b1[0];
    bcross_mat[6] = -unit_b1[1];
    bcross_mat[7] = unit_b1[0];
    for (int j = 0; j < 9; ++j) bcross_mat[j] /= b_star_parallel;

    // compute F
    linalg_kernels::matrix_vector(bcross_mat, grad_I, func);
    for (int j = 0; j < 3; ++j) {
        func[j] *= -dt;
        func[j] += eta_diff[j];
    }

    // compute the Jacobian of the discrete gradient
    if (eta_diff[0] == 0.0) {
        Ddg[0] = 0.0;
    } else {
        Ddg[0] = (grad_H_1 * eta_diff[0] - (H_k1 - H_n)) / (eta_diff[0] * eta_diff[0]);
    }

    if (eta_diff[1] == 0.0) {
        Ddg[4] = 0.0;
        Ddg[3] = 0.0;
    } else {
        Ddg[4] = (grad_H_12[1] * eta_diff[1] - (H_k12 - H_k1)) / (eta_diff[1] * eta_diff[1]);
        Ddg[3] = (grad_H_12[0] - grad_H_1) / eta_diff[1];
    }

    if (eta_diff[2] == 0.0) {
        Ddg[8] = 0.0;
        Ddg[6] = 0.0;
        Ddg[7] = 0.0;
    } else {
        Ddg[8] = (grad_H[2] * eta_diff[2] - (H_k - H_k12)) / (eta_diff[2] * eta_diff[2]);
        Ddg[6] = (grad_H[0] - grad_H_12[0]) / eta_diff[2];
        Ddg[7] = (grad_H[1] - grad_H_12[1]) / eta_diff[2];
    }

    // compute Jacobian matrix DF
    linalg_kernels::matrix_matrix(bcross_mat, Ddg, Dfunc);
    for (int j = 0; j < 9; ++j) Dfunc[j] *= -dt;
    Dfunc[0] += 1.0;
    Dfunc[4] += 1.0;
    Dfunc[8] += 1.0;

    // compute inverse and update
    linalg_kernels::matrix_inv(Dfunc, Dfunc_inv);
    linalg_kernels::matrix_vector(Dfunc_inv, func, k);

    for (int j = 0; j < 3; ++j) args_markers.markers(j, ip) -= k[j];

    // residual
    args_markers.markers(residual_idx, ip) = sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);

    // apply kinetic boundary conditions
    pusher_utilities_kernels::apply_kinetic_bc_marker(ip, args_markers, args_domain, true);
}
