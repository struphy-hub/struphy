#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Guiding-center positions, parallel and perpendicular velocity and magnetic moment from Cartesian phase-space
 * coordinates, as in calculate_guiding_center_from_6d_kernels.calculate_guiding_center_from_6d.
 *
 * One thread per marker, a ROW of markers (saved orbits have one row per marker, unlike the marker buffer). Lost
 * markers, whose three positions are exactly zero, are skipped.
 *
 * @param markers Saved orbits, shape (n_markers, n_cols); columns 0-2 (x) are overwritten by the guiding center,
 *        columns 3-5 (v) by v_parallel, |v_perp| and the magnetic moment.
 * @param B_cart Cartesian components of the magnetic field at the markers, shape (n_markers, 3).
 */
extern "C" __global__ void calculate_guiding_center_from_6d(Array2D<double> markers, Array2D<double> B_cart) {
    CUNUMPY_THREAD_1D(ip, markers.shape[0]);

    // skip holes
    if (markers(ip, 0) == 0.0 && markers(ip, 1) == 0.0 && markers(ip, 2) == 0.0) return;

    double x[3], v[3], B[3], unit_B[3], vperp[3], temp[3], Larmor_r[3];

    for (int i = 0; i < 3; ++i) {
        x[i] = markers(ip, i);
        v[i] = markers(ip, 3 + i);
        B[i] = B_cart(ip, i);
    }

    // calculate magnitude of the magnetic field unit magnetic field
    const double absB = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
    for (int i = 0; i < 3; ++i) unit_B[i] = B[i] / absB;

    // calculate parallel velocity
    markers(ip, 3) = linalg_kernels::scalar_dot(v, unit_B);

    // calculate perpendicular velocity and magnetic moment
    linalg_kernels::cross(v, unit_B, temp);
    linalg_kernels::cross(unit_B, temp, vperp);

    const double vperp_square = sqrt(vperp[0] * vperp[0] + vperp[1] * vperp[1] + vperp[2] * vperp[2]);

    markers(ip, 4) = vperp_square;
    markers(ip, 5) = vperp_square * vperp_square / (2 * absB);

    // calculate unit Larmor radius vector
    linalg_kernels::cross(unit_B, vperp, Larmor_r);
    for (int i = 0; i < 3; ++i) Larmor_r[i] /= absB;

    // calculate guiding center positions
    for (int i = 0; i < 3; ++i) markers(ip, i) = x[i] - Larmor_r[i];
}
