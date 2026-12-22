#include "struphy/pic/accumulation/particle_to_mat_kernels.cuh"

using namespace struphy_cuda;

/**
 * Accumulate the marker velocities into a V1 vector, as in div_u_weak_1form_kernels.div_u_weak_1form.
 *
 * B_p = w_p / n_p v_p, with the (previously accumulated) density n_p at the marker position; one thread per marker.
 *
 * @param args_markers Marker buffer (n_cols x n_markers, one column per marker); the weight is in column
 *                     args_markers.weight_idx and the density n_p in column args_markers.first_free_idx.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param args_domain Mapping arguments (unused; part of the common accumulation signature).
 * @param vec1 First component of the V1 vector data; written with atomic additions.
 * @param vec2 Second component of the V1 vector data; written atomically.
 * @param vec3 Third component of the V1 vector data; written atomically.
 *
 * Markers with args_markers.valid_mks[ip] == false (holes and ghosts) are skipped. Many threads add to the same
 * entries, so the summation order (and the last bits of the result) differs from the pyccel loop.
 */
extern "C" __global__ void div_u_weak_1form(MarkerArgs args_markers, DerhamArgs args_derham, DomainArgs args_domain,
                                            Array3D<double> vec1, Array3D<double> vec2, Array3D<double> vec3) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    int ip = blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= args_markers.n_markers) return;

    int weight_idx = args_markers.weight_idx;
    int density_idx = args_markers.first_free_idx;

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (!args_markers.valid_mks[ip]) return;

    // marker positions and velocites
    double eta1 = args_markers.markers(0, ip);
    double eta2 = args_markers.markers(1, ip);
    double eta3 = args_markers.markers(2, ip);
    double v1 = args_markers.markers(3, ip);
    double v2 = args_markers.markers(4, ip);
    double v3 = args_markers.markers(5, ip);

    // weight and density
    double weight = args_markers.markers(weight_idx, ip);
    double density = args_markers.markers(density_idx, ip);

    // filling is just the weights
    double fill1 = weight * v1 / density;
    double fill2 = weight * v2 / density;
    double fill3 = weight * v3 / density;

    particle_to_mat_kernels::vec_fill_b_v1(args_derham, eta1, eta2, eta3, vec1, vec2, vec3, fill1, fill2, fill3);
}
