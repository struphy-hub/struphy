#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/pushing/pusher_utilities_kernels.cuh"

using namespace struphy_cuda;

/**
 * One Newton iteration of the 1st-order (Itoh-Abe) discrete-gradient push of (eta, v_parallel) along B*, as in
 * push_gc_Bstar_discrete_gradient_1st_order_newton_kernels.push_gc_Bstar_discrete_gradient_1st_order_newton.
 *
 * Z^{n+1,k+1} = Z^{n+1,k} - DF^-1 F with F(Z) = Z - Z^n - dt J(Z^n) grad_I(Z, Z^n), where grad_I is the Itoh-Abe
 * discrete gradient of H, J = [[0, J_vec], [-J_vec^T, 0]] the Poisson matrix with J_vec = B*^2 / (epsilon sqrt(g)
 * B*_parallel), and the 4x4 Jacobian DF of F is inverted with a Schur complement; one thread per marker. Read from the
 * marker columns first_free_idx + 0, ..., 9, which the init and evaluation kernels wrote: H, sqrt(g) B*_parallel and
 * B*^2 (three columns) at Z^n, H at eta_1^(n+1,k) and at (eta_1, eta_2)^(n+1,k), the first component of grad H at
 * eta_1^(n+1,k), and its first two components at (eta_1, eta_2)^(n+1,k).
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
 * Converged markers and holes (first_pusher_idx == -1) are skipped. The size of the update (k in eta, relative in
 * v_parallel, absolute if v^{n+1,k} == 0) is written to residual_idx and the kinetic boundary conditions are applied
 * after the update, with the periodic shifts accumulated (newton = true).
 */
extern "C" __global__ void push_gc_Bstar_discrete_gradient_1st_order_newton(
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
    double b_star[3], e_field[3] = {0.0, 0.0, 0.0}, grad_I[3], J_vec[3];
    double func[3], B[3], C[3], DdgT[9], A_inv[9];

    // 3x3 matrices, row-major; the entries that are never assigned stay zero
    double Ddg[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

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

    double v_k = args_markers.markers(3, ip);
    double v_n = args_markers.markers(first_pusher_idx + 3, ip);
    double v_diff = v_k - v_n;

    double mu = args_markers.markers(mu_idx, ip);

    // Hamiltonian at n
    double H_n = args_markers.markers(first_free_idx, ip);

    // Poisson matrix at n
    double b_star_parallel = epsilon * args_markers.markers(first_free_idx + 1, ip);
    for (int j = 0; j < 3; ++j) b_star[j] = args_markers.markers(first_free_idx + 2 + j, ip);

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

    double H_k = epsilon * (v_k * v_k) / 2.0 + epsilon * mu * B_dot_b + phi;
    double H_k123 = epsilon * (v_n * v_n) / 2.0 + epsilon * mu * B_dot_b + phi;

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
    double grad_H_v = epsilon * v_k;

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
        grad_I[2] = (H_k123 - H_k12) / eta_diff[2];

    double grad_I_v;
    if (v_diff == 0.0)
        grad_I_v = grad_H_v;
    else
        grad_I_v = (H_k - H_k123) / v_diff;

    // compute F; the Poisson matrix is [[0, Jvec], [-Jvec^T, 0]]
    for (int j = 0; j < 3; ++j) {
        J_vec[j] = b_star[j] / b_star_parallel;
        func[j] = J_vec[j] * grad_I_v;
        func[j] *= -dt;
        func[j] += eta_diff[j];
    }

    double func_v = linalg_kernels::scalar_dot(J_vec, grad_I);
    func_v *= -1.0;
    func_v *= -dt;
    func_v += v_diff;

    // compute the Jacobian of the discrete gradient; it has the form [[Ddg, 0], [0, Ddg_v]]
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
        Ddg[8] = (grad_H[2] * eta_diff[2] - (H_k123 - H_k12)) / (eta_diff[2] * eta_diff[2]);
        Ddg[6] = (grad_H[0] - grad_H_12[0]) / eta_diff[2];
        Ddg[7] = (grad_H[1] - grad_H_12[1]) / eta_diff[2];
    }

    double Ddg_v;
    if (v_diff == 0.0)
        Ddg_v = 0.0;
    else
        Ddg_v = (grad_H_v * v_diff - (H_k - H_k123)) / (v_diff * v_diff);

    // the matrix DF is [[I_3x3, -dt*J_vec*Ddg_v], [dt*(Ddg^T*J_vec)^T, 1]]
    // we compute its inverse with the Schur complement of [[I_3x3, B], [C, 1]]
    // block matrix B
    for (int j = 0; j < 3; ++j) {
        B[j] = J_vec[j];
        B[j] *= Ddg_v;
        B[j] *= -dt;
    }
    // block matrix C
    linalg_kernels::transpose(Ddg, DdgT);
    linalg_kernels::matrix_vector(DdgT, J_vec, C);
    for (int j = 0; j < 3; ++j) C[j] *= dt;
    // Schur complement M/A
    double schur_comp = 1.0 - linalg_kernels::scalar_dot(C, B);
    // inverse blocks
    linalg_kernels::outer(B, C, A_inv);
    for (int j = 0; j < 9; ++j) A_inv[j] /= schur_comp;
    A_inv[0] += 1.0;
    A_inv[4] += 1.0;
    A_inv[8] += 1.0;

    for (int j = 0; j < 3; ++j) {
        B[j] /= -schur_comp;
        C[j] /= -schur_comp;
    }

    // update
    linalg_kernels::matrix_vector(A_inv, func, k);
    for (int j = 0; j < 3; ++j) k[j] += B[j] * func_v;
    double k_v = linalg_kernels::scalar_dot(C, func);
    k_v += func_v / schur_comp;

    for (int j = 0; j < 3; ++j) args_markers.markers(j, ip) -= k[j];
    args_markers.markers(3, ip) -= k_v;

    // residual (relative in v, absolute if v_k == 0)
    double v_scale = fabs(v_k);
    if (v_scale == 0.0) v_scale = 1.0;

    args_markers.markers(residual_idx, ip) =
        sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + (k_v / v_scale) * (k_v / v_scale));

    // apply kinetic boundary conditions
    pusher_utilities_kernels::apply_kinetic_bc_marker(ip, args_markers, args_domain, true);
}
