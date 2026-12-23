// NVRTC provides the device math function sqrt without a host math.h header.
#include "struphy/pic/pushing/pusher_utilities_kernels.cuh"

using namespace struphy_cuda;

/**
 * One stage of an explicit Runge-Kutta solve of the random diffusion, as in
 * push_random_diffusion_stage_kernels.push_random_diffusion_stage.
 *
 * eta_p += b[stage] sqrt(2 dt D) xi_p with the normal random numbers xi_p of the step (the same in every stage), one
 * thread per marker.
 *
 * @param dt Time step.
 * @param stage Index of the current stage, 0 <= stage < n_stages.
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker) and column indices.
 * @param args_domain Mapping arguments, for the velocity reflection; every spline and analytic mapping.
 * @param noise Random numbers xi_p (3 x at least n_markers, one column per marker).
 * @param diffusion_coeff Diffusion coefficient D.
 * @param a Butcher coefficients a_stage (unused, as in the pyccel kernel).
 * @param b Butcher weights b (n_stages entries).
 * @param c Butcher nodes c (unused, as in the pyccel kernel).
 *
 * Holes (markers[0, ip] == -1) are skipped. The kinetic boundary conditions are applied after the update.
 */
extern "C" __global__ void push_random_diffusion_stage(double dt, int stage, MarkerArgs args_markers,
                                                       DomainArgs args_domain, Array2D<double> noise,
                                                       double diffusion_coeff, Array1D<double> a, Array1D<double> b,
                                                       Array1D<double> c) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    // fraction of the Wiener increment added in this stage
    double scale = b(stage) * sqrt(2 * dt * diffusion_coeff);

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (args_markers.markers(0, ip) == -1.0) return;

    for (int j = 0; j < 3; ++j) args_markers.markers(j, ip) += scale * noise(j, ip);

    // apply kinetic boundary conditions
    pusher_utilities_kernels::apply_kinetic_bc_marker(ip, args_markers, args_domain, false);
}
