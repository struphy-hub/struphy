#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the vector of the full-orbit Vlasov-Maxwell (Vlasov-Ampere) coupling into V1 and store the symmetric
 * filling of its matrix per marker, as in vlasov_maxwell_mf_kernels.vlasov_maxwell_mf (the fillings of vlasov_maxwell,
 * for marker_operator_symm_dot).
 *
 * The vector filling is B_p = w_p DF^{-1}(eta_p) v_p and the matrix filling F_p = w_p G^{-1}(eta_p), with
 * G^{-1} = DF^{-1} DF^{-T}; one thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column 6.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param vec1 First component of the V1 vector data; written with atomic additions.
 * @param vec2 Second component of the V1 vector data; written atomically.
 * @param vec3 Third component of the V1 vector data; written atomically.
 * @param column First of the six marker columns that receive F_11, F_12, F_13, F_22, F_23, F_33.
 *
 * Holes (markers[0, ip] == -1) are skipped; boundary particles are not, as in pyccel. The summation order of the
 * vector differs from the pyccel loop.
 */
extern "C" __global__ void vlasov_maxwell_mf(MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain,
                                             Array3D<double> vec1, Array3D<double> vec2, Array3D<double> vec3,
                                             int column) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // metric coefficients (3 x 3 matrices as nine row-major entries) and velocity
    double dfm[9], df_inv[9], df_inv_t[9], g_inv[9], v[3], df_inv_times_v[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    for (int j = 0; j < 3; ++j) v[j] = args_markers.markers(3 + j, ip);
    double weight = args_markers.markers(6, ip);

    // CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    linalg_kernels::matrix_inv(dfm, df_inv);
    linalg_kernels::transpose(df_inv, df_inv_t);
    linalg_kernels::matrix_matrix(df_inv, df_inv_t, g_inv);
    linalg_kernels::matrix_vector(df_inv, v, df_inv_times_v);

    args_markers.markers(column, ip) = weight * g_inv[0];
    args_markers.markers(column + 1, ip) = weight * g_inv[1];
    args_markers.markers(column + 2, ip) = weight * g_inv[2];
    args_markers.markers(column + 3, ip) = weight * g_inv[4];
    args_markers.markers(column + 4, ip) = weight * g_inv[5];
    args_markers.markers(column + 5, ip) = weight * g_inv[8];

    particle_to_mat_kernels::vec_fill_v1(args_derham, scratch, span1, span2, span3, vec1, vec2, vec3,
                                         weight * df_inv_times_v[0], weight * df_inv_times_v[1],
                                         weight * df_inv_times_v[2]);
}
