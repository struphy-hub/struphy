#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

/**
 * Weighted arc lengths between neighbouring points of a flux surface, as in
 * weighted_arc_lengths_flux_surface_kernels.weighted_arc_lengths_flux_surface.
 *
 * One thread per line segment (j --> j+1), n_threads = dwls.size (see __init__.py). Each thread reads the points j-1,
 * j, j+1 and j+2 (modulo the number of points) and writes dwls[j]; the segments are independent (the cumulative sum is
 * up to the caller).
 *
 * @param r R coordinates of the flux surface.
 * @param z Z coordinates of the flux surface.
 * @param grad_psi Absolute values of the flux function gradient on the flux surface.
 * @param dwls Output, one entry less than r, z and grad_psi.
 * @param kind Weight: 1 equal arc length, 2 straight field line, 3 constant area, 4 constant volume; nothing is written
 *        for other values.
 */
extern "C" __global__ void weighted_arc_lengths_flux_surface(Array1D<double> r, Array1D<double> z,
                                                             Array1D<double> grad_psi, Array1D<double> dwls, int kind) {
    // number of angle boundaries
    const long long n_th = r.size();

    CUNUMPY_THREAD_1D(j, n_th - 1);

    // local orthonormal coordinate system at line segment (j --> j+1)
    double er_1 = r(j + 1) - r(j);
    double er_2 = z(j + 1) - z(j);

    // normalization
    const double ds = sqrt(er_1 * er_1 + er_2 * er_2);
    er_1 /= ds;
    er_2 /= ds;

    // counter-clockwise rotation by 90 degrees to ensure er.dot(ez) = 0
    const double ez_1 = -1 * er_2;
    const double ez_2 = 1 * er_1;

    // CUDA-only: (j - 1) % n_th as in Python, where the result is non-negative
    const long long j_minus = (j - 1 + n_th) % n_th;

    // vectors (j-1 --> j+1) and (j --> j+2) in global coordinate system
    const double vec1_r = r(j + 1) - r(j_minus);
    const double vec1_z = z(j + 1) - z(j_minus);

    const double vec2_r = r((j + 2) % n_th) - r(j);
    const double vec2_z = z((j + 2) % n_th) - z(j);

    // base transformation to convert to local coord system A = [[er_1, ez_1], [er_2, ez_2]]
    const double detA = er_1 * ez_2 - ez_1 * er_2;

    // vectors in local coordinate system
    const double vec1_1 = (ez_2 * vec1_r - ez_1 * vec1_z) / detA;
    const double vec1_2 = (er_1 * vec1_z - er_2 * vec1_r) / detA;

    const double vec2_1 = (ez_2 * vec2_r - ez_1 * vec2_z) / detA;
    const double vec2_2 = (er_1 * vec2_z - er_2 * vec2_r) / detA;

    // slopes z/r in local coordinates
    const double m1 = vec1_2 / vec1_1;
    const double m2 = vec2_2 / vec2_1;

    // arc length dl_(j+1/2)
    const double dls = ds * (1 + (2 * (m1 * m1) + 2 * (m2 * m2) - m1 * m2) / 30);

    // weighted arc length dl_(j+1/2) * 1/2 * [(R/(h*|grad(psi)|))_j + (R/(h*|grad(psi)|))_(j+1)]
    if (kind == 1) {
        // h = R/|grad(psi)| (equal arc)
        dwls(j) = dls;
    } else if (kind == 2) {
        // h = R^2 (straight field line)
        dwls(j) = dls * 1 / 2 * (1 / (r(j) * grad_psi(j)) + 1 / (r(j + 1) * grad_psi(j + 1)));
    } else if (kind == 3) {
        // h = R (constant area)
        dwls(j) = dls * 1 / 2 * (1 / grad_psi(j) + 1 / grad_psi(j + 1));
    } else if (kind == 4) {
        // h = 1 (constant volume)
        dwls(j) = dls * 1 / 2 * (r(j) / grad_psi(j) + r(j + 1) / grad_psi(j + 1));
    }
}
