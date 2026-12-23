#include "cunumpy/atomic.cuh"
#include "struphy/bsplines/evaluation_kernels_3d.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Kinetic energy 1/2 sum_p w_p |p_p - A(eta_p)|^2 of markers that carry the canonical momentum p_p, as in
 * canonical_kinetic_particles_kernels.canonical_kinetic_particles; one thread per marker.
 *
 * @param res Result (one entry); every marker adds its energy atomically. It must be zero before the launch: pyccel
 * sets it to zero itself, which no thread could do here before the others add to it.
 * @param markers Marker buffer (n_cols x n_markers, one column per marker); one thread per column.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 * @param a1_1 Coefficients of the first component of the vector potential as a 1-form.
 * @param a1_2 Coefficients of the second component of the vector potential as a 1-form.
 * @param a1_3 Coefficients of the third component of the vector potential as a 1-form.
 *
 * Holes (markers[0, ip] == -1) are skipped.
 */
extern "C" __global__ void canonical_kinetic_particles(Array1D<double> res, Array2D<double> markers,
                                                       DerhamArgs args_derham, DomainArgs args_domain,
                                                       Array3D<double> a1_1, Array3D<double> a1_2,
                                                       Array3D<double> a1_3) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    long long ip = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= markers.shape[1]) return;

    // allocate metric coeffs
    double dfm[9], dfinv[9], dfinv_t[9];

    // allocate for field evaluations (1-form components)
    double a_form[3], dfta_form[3];

    // particle velocity
    double v[3];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (markers(0, ip) == -1.0) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);
    for (int j = 0; j < 3; ++j) v[j] = markers(3 + j, ip);
    double w = markers(6, ip);

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    linalg_kernels::matrix_inv(dfm, dfinv);
    linalg_kernels::transpose(dfinv, dfinv_t);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    // vector potential: 1-form components
    evaluation_kernels_3d::eval_1form_spline_mpi(span1, span2, span3, args_derham, scratch, a1_1, a1_2, a1_3, a_form);

    linalg_kernels::matrix_vector(dfinv_t, a_form, dfta_form);

    cunumpy_atomic_add(&res(0), 0.5 * w *
                                    ((v[0] - dfta_form[0]) * (v[0] - dfta_form[0]) +
                                     (v[1] - dfta_form[1]) * (v[1] - dfta_form[1]) +
                                     (v[2] - dfta_form[2]) * (v[2] - dfta_form[2])));
}
