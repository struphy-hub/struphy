#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the matrix and vector of DriftKineticMaxwellCoupling into V1, as in dk_maxwell_kernels.dk_maxwell.
 *
 * With a_p = B*2 / B*3_par, B*2 = B2 + epsilon v_par curl(b0)^2, B*3_par = det(DF) (B_par + epsilon v_par
 * curl(b0) . b0) and S_p x = x cross b0^1 / B*3_par (all at eta_p), the filling functions are
 *     A_p = w_p0 (a_p a_p^T + skew S_p),   B_p = w_p v_par a_p;
 * one thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); v_par is in column 3, the
 *                     simulation weight w_p in column weight_idx and the initial full-f weight w_p0 in column w0_idx.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param mat11 (1,1)-block data of the (non-symmetric) V1 -> V1 block matrix; written with atomic additions.
 * @param mat12 (1,2)-block data; written atomically.
 * @param mat13 (1,3)-block data; written atomically.
 * @param mat21 (2,1)-block data; written atomically.
 * @param mat22 (2,2)-block data; written atomically.
 * @param mat23 (2,3)-block data; written atomically.
 * @param mat31 (3,1)-block data; written atomically.
 * @param mat32 (3,2)-block data; written atomically.
 * @param mat33 (3,3)-block data; written atomically.
 * @param vec1 First component of the V1 vector data; written atomically.
 * @param vec2 Second component of the V1 vector data; written atomically.
 * @param vec3 Third component of the V1 vector data; written atomically.
 * @param epsilon Factor of the parallel velocity in B*2 and B*3_par.
 * @param skew Factor of the antisymmetric part S_p (the E x B current).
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
 *
 * Holes (markers[0, ip] == -1) are skipped. Many threads add to the same entries, so the summation order (and the
 * last bits of the result) differs from the pyccel loop.
 */
extern "C" __global__ void dk_maxwell(MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain,
                                      Array6D<double> mat11, Array6D<double> mat12, Array6D<double> mat13,
                                      Array6D<double> mat21, Array6D<double> mat22, Array6D<double> mat23,
                                      Array6D<double> mat31, Array6D<double> mat32, Array6D<double> mat33,
                                      Array3D<double> vec1, Array3D<double> vec2, Array3D<double> vec3, double epsilon,
                                      double skew, Array3D<double> b2_1, Array3D<double> b2_2, Array3D<double> b2_3,
                                      Array3D<double> curl_unit_b2_1, Array3D<double> curl_unit_b2_2,
                                      Array3D<double> curl_unit_b2_3, Array3D<double> unit_b1_1,
                                      Array3D<double> unit_b1_2, Array3D<double> unit_b1_3,
                                      Array3D<double> B_dot_b_coeffs, Array3D<double> curl_unit_b_dot_b0) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // 3 x 3 matrices as nine row-major entries
    double dfm[9], b2[3], b_star[3], unit_b1[3], a[3], filling_m[9];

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

    // filling: w (a a^T + skew S), with S x = x cross b0 / B*_parallel
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) filling_m[3 * i + j] = weight0 * a[i] * a[j];

    double s = weight0 * skew / b_star_parallel;
    filling_m[1] += s * unit_b1[2];
    filling_m[2] -= s * unit_b1[1];
    filling_m[3] -= s * unit_b1[2];
    filling_m[5] += s * unit_b1[0];
    filling_m[6] += s * unit_b1[1];
    filling_m[7] -= s * unit_b1[0];

    particle_to_mat_kernels::m_v_fill_b_v1_full(
        args_derham, eta1, eta2, eta3, mat11, mat12, mat13, mat21, mat22, mat23, mat31, mat32, mat33, filling_m[0],
        filling_m[1], filling_m[2], filling_m[3], filling_m[4], filling_m[5], filling_m[6], filling_m[7], filling_m[8],
        vec1, vec2, vec3, weight * v * a[0], weight * v * a[1], weight * v * a[2]);
}
