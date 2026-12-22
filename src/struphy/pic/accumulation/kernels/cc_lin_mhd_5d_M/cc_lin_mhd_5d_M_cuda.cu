#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"
#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the magnetization vector of the 5D current coupling (V2), as in cc_lin_mhd_5d_M_kernels.cc_lin_mhd_5d_M.
 *
 * B_p = w_p mu_p b_0 / sqrt(g) scale_vec with the unit vector b_0 as a 1-form; one thread per marker. The matrix blocks
 * are in the parameter list as in the pyccel kernel, which does not fill them either.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column 5 and mu
 *     in column mu_idx.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param mat11 Block (mu, nu) = (1, 1) of the stencil matrix data; not accessed, as in the pyccel kernel.
 * @param mat12 Block (mu, nu) = (1, 2) of the stencil matrix data; not accessed, as in the pyccel kernel.
 * @param mat13 Block (mu, nu) = (1, 3) of the stencil matrix data; not accessed, as in the pyccel kernel.
 * @param mat22 Block (mu, nu) = (2, 2) of the stencil matrix data; not accessed, as in the pyccel kernel.
 * @param mat23 Block (mu, nu) = (2, 3) of the stencil matrix data; not accessed, as in the pyccel kernel.
 * @param mat33 Block (mu, nu) = (3, 3) of the stencil matrix data; not accessed, as in the pyccel kernel.
 * @param vec1 First component of the vector data (V2); written with atomic additions.
 * @param vec2 Second component of the vector data; written with atomic additions.
 * @param vec3 Third component of the vector data; written with atomic additions.
 * @param norm_b11 Coefficients of the first component of the unit vector b_0 as a 1-form.
 * @param norm_b12 Coefficients of the second component of the unit vector b_0 as a 1-form.
 * @param norm_b13 Coefficients of the third component of the unit vector b_0 as a 1-form.
 * @param scale_vec Scaling factor of the vector.
 *
 * Holes (markers[0, ip] == -1) are skipped.
 */
extern "C" __global__ void cc_lin_mhd_5d_M(
    MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain, Array6D<double> mat11,
    Array6D<double> mat12, Array6D<double> mat13, Array6D<double> mat22, Array6D<double> mat23,
    Array6D<double> mat33, Array3D<double> vec1, Array3D<double> vec2, Array3D<double> vec3,
    Array3D<double> norm_b11, Array3D<double> norm_b12, Array3D<double> norm_b13, double scale_vec) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    int mu_idx = args_markers.mu_idx;

    // allocate for a field evaluation
    double norm_b1[3];

    // allocate for metric coeffs (3 x 3 matrix as nine row-major entries)
    double dfm[9];

    // allocate for filling
    double filling_v[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    // marker positions
    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);

    // marker weight and velocity
    double weight = args_markers.markers(5, ip);
    double mu = args_markers.markers(mu_idx, ip);

    // b-field evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    double det_df = linalg_kernels::det(dfm);

    // norm_b1; 1form
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, norm_b11, norm_b12,
                                                 norm_b13, norm_b1);

    for (int j = 0; j < 3; ++j) filling_v[j] = weight * mu / det_df * scale_vec * norm_b1[j];

    // call the appropriate matvec filler
    particle_to_mat_kernels::vec_fill_v2(args_derham, scratch, span1, span2, span3, vec1, vec2, vec3,
                                         filling_v[0], filling_v[1], filling_v[2]);
}
