#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the vector of DriftKineticMaxwellCoupling into V1 and store the data of its two particle matrices per
 * marker, as in dk_maxwell_mf_kernels.dk_maxwell_mf (the fillings of dk_maxwell, for marker_operator_rank1_dot and
 * marker_operator_asym_dot).
 *
 * With a_p = B*2 / B*3_par, B*2 = B2 + epsilon v_par curl(b0)^2, B*3_par = det(DF) (B_par + epsilon v_par
 * curl(b0) . b0) and S_p x = x cross b0^1 / B*3_par (all at eta_p), the vector filling is
 * B_p = w_p v_par a_p, the rank-one matrix filling w_p0 a_p a_p^T and the antisymmetric one w_p0 S_p (w_p S_p with
 * exb_cv = 1); one thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); v_par is in column 3, the
 *                     simulation weight w_p in column weight_idx and the initial full-f weight w_p0 in column w0_idx.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param vec1 First component of the V1 vector data; written with atomic additions.
 * @param vec2 Second component of the V1 vector data; written atomically.
 * @param vec3 Third component of the V1 vector data; written atomically.
 * @param epsilon Factor of the parallel velocity in B*2 and B*3_par.
 * @param b2_1 Coefficients of the first component of the magnetic field as a 2-form.
 * @param b2_2 Coefficients of the second component of the magnetic field as a 2-form.
 * @param b2_3 Coefficients of the third component of the magnetic field as a 2-form.
 * @param curl_unit_b2_1 Coefficients of the first component of curl(b0) as a 2-form.
 * @param curl_unit_b2_2 Coefficients of the second component of curl(b0) as a 2-form.
 * @param curl_unit_b2_3 Coefficients of the third component of curl(b0) as a 2-form.
 * @param unit_b1_1 Coefficients of the first component of the unit magnetic field b0 as a 1-form.
 * @param unit_b1_2 Coefficients of the second component of b0 as a 1-form.
 * @param unit_b1_3 Coefficients of the third component of b0 as a 1-form.
 * @param B_dot_b_coeffs Coefficients of the parallel magnetic field B . b0 as a 0-form.
 * @param curl_unit_b_dot_b0 Coefficients of curl(b0) . b0 as a 0-form.
 * @param column First of the seven marker columns that receive a_p (three entries), w_p0 and the entries 12, 13, 23 of
 *               the antisymmetric filling.
 * @param exb_cv 1: the antisymmetric filling has the weights w_p (control variate of the E x B current), else w_p0.
 *
 * Holes (markers[0, ip] == -1) are skipped. The summation order of the vector differs from the pyccel loop.
 */
extern "C" __global__ void dk_maxwell_mf(MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain,
                                         Array3D<double> vec1, Array3D<double> vec2, Array3D<double> vec3,
                                         double epsilon, Array3D<double> b2_1, Array3D<double> b2_2,
                                         Array3D<double> b2_3, Array3D<double> curl_unit_b2_1,
                                         Array3D<double> curl_unit_b2_2, Array3D<double> curl_unit_b2_3,
                                         Array3D<double> unit_b1_1, Array3D<double> unit_b1_2,
                                         Array3D<double> unit_b1_3, Array3D<double> B_dot_b_coeffs,
                                         Array3D<double> curl_unit_b_dot_b0, int column, int exb_cv) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // 3 x 3 matrices as nine row-major entries
    double dfm[9], b2[3], b_star[3], unit_b1[3], a[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);
    double v = args_markers.markers(3, ip);
    double weight = args_markers.markers(args_markers.weight_idx, ip);
    double weight0 = args_markers.markers(args_markers.w0_idx, ip);

    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);
    double det_df = linalg_kernels::det(dfm);

    // CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // B* (2-form) and B*_parallel (3-form)
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, b2_1, b2_2, b2_3, b2);
    evaluation_kernels_3d::eval_2form_spline_mpi(span1, span2, span3, args_derham, scratch, curl_unit_b2_1,
                                                 curl_unit_b2_2, curl_unit_b2_3, b_star);
    for (int j = 0; j < 3; ++j) {
        b_star[j] *= epsilon * v;
        b_star[j] += b2[j];
    }

    double b_star_parallel = evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch,
                                                                          curl_unit_b_dot_b0);
    b_star_parallel *= epsilon * v;
    b_star_parallel += evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch,
                                                                    B_dot_b_coeffs);
    b_star_parallel *= det_df;

    for (int j = 0; j < 3; ++j) a[j] = b_star[j] / b_star_parallel;

    // unit vector b0 (1-form)
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, unit_b1_1, unit_b1_2,
                                                 unit_b1_3, unit_b1);

    double s;
    if (exb_cv == 1)
        s = weight / b_star_parallel;
    else
        s = weight0 / b_star_parallel;

    args_markers.markers(column, ip) = a[0];
    args_markers.markers(column + 1, ip) = a[1];
    args_markers.markers(column + 2, ip) = a[2];
    args_markers.markers(column + 3, ip) = weight0;
    args_markers.markers(column + 4, ip) = s * unit_b1[2];
    args_markers.markers(column + 5, ip) = -s * unit_b1[1];
    args_markers.markers(column + 6, ip) = s * unit_b1[0];

    particle_to_mat_kernels::vec_fill_v1(args_derham, scratch, span1, span2, span3, vec1, vec2, vec3,
                                         weight * v * a[0], weight * v * a[1], weight * v * a[2]);
}
