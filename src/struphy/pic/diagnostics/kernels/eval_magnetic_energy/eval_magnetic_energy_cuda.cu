#include "cunumpy/index.cuh"
#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Evaluate the magnetic-moment energy mu_p (|B_0| + b . b_0 / det(DF))(eta_p) per marker, as in
 * eval_magnetic_energy_kernels.eval_magnetic_energy.
 *
 * One thread per marker (column of markers). Holes (markers[0, ip] == -1) are skipped.
 *
 * @param markers Marker buffer (n_cols x n_markers, one column per marker).
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param first_diagnostics_idx Marker column of the result; the next one holds the magnetic moment.
 * @param abs_B0 Coefficients of the 0-form |B_0| (with ghost regions).
 * @param norm_b11, norm_b12, norm_b13 Coefficients of the 1-form of the unit magnetic field b_0.
 * @param b1, b2, b3 Coefficients of the 2-form of the perturbed magnetic field.
 */
extern "C" __global__ void eval_magnetic_energy(Array2D<double> markers, DerhamArgs args_derham, DomainArgs args_domain,
                                                int first_diagnostics_idx, Array3D<double> abs_B0,
                                                Array3D<double> norm_b11, Array3D<double> norm_b12,
                                                Array3D<double> norm_b13, Array3D<double> b1, Array3D<double> b2,
                                                Array3D<double> b3) {
    CUNUMPY_THREAD_1D(ip, markers.shape[1]);

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (markers(0, ip) == -1.0) return;

    double norm_b1[3], b[3], dfm[9];

    const double eta1 = markers(0, ip);
    const double eta2 = markers(1, ip);
    const double eta3 = markers(2, ip);

    const double mu = markers(first_diagnostics_idx + 1, ip);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in thread_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    const int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    const double det_df = linalg_kernels::det(dfm);

    // abs_B0; 0form
    const double abs_B =
        evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, abs_B0);

    // b; 2form
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, b1, b2, b3, b);

    // norm_b1; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, norm_b11, norm_b12,
                                                 norm_b13, norm_b1);

    double b_para = linalg_kernels::scalar_dot(norm_b1, b);
    b_para /= det_df;

    markers(first_diagnostics_idx, ip) = mu * (abs_B + b_para);
}
