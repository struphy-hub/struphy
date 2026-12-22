#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the vector of the linear Vlasov-Ampere system (delta-f) into V1 and store the rank-one filling of its
 * matrix per marker, as in linear_vlasov_ampere_mf_kernels.linear_vlasov_ampere_mf (the fillings of
 * linear_vlasov_ampere, for marker_operator_rank1_dot).
 *
 * With e_p = DF^{-1}(eta_p) v_p, the vector filling is B_p = w_p e_p and the matrix filling F_p = c_p e_p e_p^T, with
 * c_p = f_0(eta_p, v_p) / (N s_0); one thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and the total marker number Np; the
 *                     weight is in column 6 and s_0 in column 7, as in pyccel.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param vec1 First component of the V1 vector data; written with atomic additions.
 * @param vec2 Second component of the V1 vector data; written atomically.
 * @param vec3 Third component of the V1 vector data; written atomically.
 * @param f0_values Value of f0 for each marker (n_markers entries).
 * @param column First of the four marker columns that receive e_p (three entries) and c_p.
 *
 * Holes (markers[0, ip] == -1) are skipped; boundary particles (markers[-1, ip] == -2) only get c_p = 0. The summation
 * order of the vector differs from the pyccel loop.
 */
extern "C" __global__ void linear_vlasov_ampere_mf(MarkerArgs args_markers, DerhamArgs args_derham,
                                                   DomainArgs args_domain, Array3D<double> vec1, Array3D<double> vec2,
                                                   Array3D<double> vec3, const double* f0_values, int column) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;

    int n_markers = args_markers.n_markers;
    if (ip >= n_markers) return;

    // total number of markers (weights are w_p = delta f_p / (N * s_0))
    int n_markers_tot = args_markers.Np;

    // metric coefficients (3 x 3 matrices as nine row-major entries) and velocity
    double dfm[9], df_inv[9], v[3], df_inv_v[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    if (args_markers.markers(args_markers.markers.shape[0] - 1, ip) == -2.0) {
        args_markers.markers(column + 3, ip) = 0.0;
        return;
    }

    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    for (int j = 0; j < 3; ++j) v[j] = args_markers.markers(3 + j, ip);

    // CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    linalg_kernels::matrix_inv(dfm, df_inv);
    linalg_kernels::matrix_vector(df_inv, v, df_inv_v);

    args_markers.markers(column, ip) = df_inv_v[0];
    args_markers.markers(column + 1, ip) = df_inv_v[1];
    args_markers.markers(column + 2, ip) = df_inv_v[2];
    args_markers.markers(column + 3, ip) = f0_values[ip] / (args_markers.markers(7, ip) * n_markers_tot);

    double weight = args_markers.markers(6, ip);

    particle_to_mat_kernels::vec_fill_v1(args_derham, scratch, span1, span2, span3, vec1, vec2, vec3,
                                         weight * df_inv_v[0], weight * df_inv_v[1], weight * df_inv_v[2]);
}
