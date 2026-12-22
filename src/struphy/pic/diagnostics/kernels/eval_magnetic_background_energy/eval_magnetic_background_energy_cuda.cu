#include "struphy/bsplines/evaluation_kernels_3d.cuh"

using namespace struphy_cuda;

/**
 * Magnetic-moment energy mu_p |B_0|(eta_p) of each marker in the background field, as in
 * eval_magnetic_background_energy_kernels.eval_magnetic_background_energy; one thread per marker.
 *
 * @param markers Marker buffer (n_cols x n_markers, one column per marker); one thread per column.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments (unused, as in the pyccel kernel).
 * @param first_diagnostics_idx Marker column of the result.
 * @param mu_idx Marker column of the magnetic moment.
 * @param abs_B0 Coefficients of |B_0| as a 0-form (with ghost regions).
 *
 * Holes (markers[0, ip] == -1) are skipped.
 */
extern "C" __global__ void eval_magnetic_background_energy(Array2D<double> markers, DerhamArgs args_derham,
                                                           DomainArgs args_domain, int first_diagnostics_idx,
                                                           int mu_idx, Array3D<double> abs_B0) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    long long ip = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= markers.shape[1]) return;

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (markers(0, ip) == -1.0) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);

    double mu = markers(mu_idx, ip);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // abs_B0; 0form
    double abs_B = evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, abs_B0);

    markers(first_diagnostics_idx, ip) = mu * abs_B;
}
