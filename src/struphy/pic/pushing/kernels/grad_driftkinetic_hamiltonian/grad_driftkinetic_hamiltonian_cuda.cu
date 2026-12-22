#include "struphy/bsplines/evaluation_kernels_3d.cuh"

using namespace struphy_cuda;

/**
 * Evaluate the eta-gradient of the drift-kinetic Hamiltonian, as in
 * grad_driftkinetic_hamiltonian_kernels.grad_driftkinetic_hamiltonian.
 *
 * grad H(Z_p) = epsilon mu_p grad |B|(eta_p) + grad phi(eta_p) at the weighted average eta_{p,i} = alpha_i
 * eta^{n+1,k}_{p,i} + (1 - alpha_i) eta^n_{p,i} (i = 1, 2, 3), with grad phi = -E; one thread per marker.
 *
 * @param alpha Weights of the average (at least three entries), one per logical coordinate.
 * @param output_indices Marker columns of the three components (three entries); -1 skips a component.
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments (unused; part of the common evaluation signature).
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param epsilon Scaling parameter epsilon.
 * @param grad_b_full_1 Coefficients of the first component of grad |B| as a 1-form.
 * @param grad_b_full_2 Coefficients of the second component of grad |B| as a 1-form.
 * @param grad_b_full_3 Coefficients of the third component of grad |B| as a 1-form.
 * @param e_field_1 Coefficients of the first component of the electric field as a 1-form.
 * @param e_field_2 Coefficients of the second component of the electric field as a 1-form.
 * @param e_field_3 Coefficients of the third component of the electric field as a 1-form.
 * @param evaluate_e_field Whether the electric field is added to grad H.
 *
 * Holes (markers[0, ip] == -1) are skipped, as in pyccel (which does not use valid_mks here).
 */
extern "C" __global__ void grad_driftkinetic_hamiltonian(
    const double* alpha, const long long* output_indices, MarkerArgs args_markers, DomainArgs args_domain,
    DerhamArgs args_derham, double epsilon, Array3D<double> grad_b_full_1, Array3D<double> grad_b_full_2,
    Array3D<double> grad_b_full_3, Array3D<double> e_field_1, Array3D<double> e_field_2, Array3D<double> e_field_3,
    bool evaluate_e_field) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    int n_markers = args_markers.n_markers;
    if (ip >= n_markers) return;

    // allocate stack arrays
    double eta_k[3], eta_n[3], eta[3], grad_H[3], e_field[3];

    // get marker arguments
    int mu_idx = args_markers.mu_idx;
    int first_pusher_idx = args_markers.first_pusher_idx;
    int first_shift_idx = args_markers.first_shift_idx;

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    for (int j = 0; j < 3; ++j) {
        eta_k[j] = args_markers.markers(j, ip) + args_markers.markers(first_shift_idx + j, ip);
        eta_n[j] = args_markers.markers(first_pusher_idx + j, ip);

        eta[j] = alpha[j] * eta_k[j] + (1.0 - alpha[j]) * eta_n[j];
        // numpy.mod(eta, 1.0) (Fortran MODULO): the result has the sign of the divisor
        eta[j] = eta[j] - floor(eta[j]);
    }

    double mu = args_markers.markers(mu_idx, ip);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta[0], eta[1], eta[2], args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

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

    // save
    for (int j = 0; j < 3; ++j)
        if (output_indices[j] >= 0) args_markers.markers(output_indices[j], ip) = grad_H[j];
}
