// NVRTC provides the device math functions (sqrt, floor) without a host math.h header.
#include "struphy/bsplines/evaluation_kernels_3d.cuh"

using namespace struphy_cuda;

/**
 * Shifted canonical toroidal momentum P_phi = psi - epsilon B0 R0 / |B| v_para of each marker at its guiding center,
 * as in eval_canonical_toroidal_moment_6d_kernels.eval_canonical_toroidal_moment_6d; one thread per marker.
 *
 * The shift uses the reference field B_ref = B0 (shift_mode = 1) or the maximum of |B| on the flux surface psi = P_phi
 * (shift_mode = 2, interpolated linearly in bmax_table); no shift for shift_mode = 0. Markers with
 * energy - mu B_ref <= 0 are not shifted.
 *
 * @param markers Marker buffer (n_cols x n_markers, one column per marker); one thread per column.
 * @param args_derham Spline degrees (1 to 8), knots and start indices.
 * @param first_diagnostics_idx First diagnostics column d: the energy is read from column d + 3, the magnetic moment
 * from d + 4 and the parallel velocity from d + 6; column d + 5 holds psi on entry and the result on exit.
 * @param epsilon Inverse normalized cyclotron frequency.
 * @param B0 Magnetic field on axis.
 * @param R0 Major radius of the axis.
 * @param absB Coefficients of |B_0| as a 0-form (with ghost regions).
 * @param shift_mode 0 (no shift), 1 (B_ref = B0) or 2 (B_ref from bmax_table).
 * @param psi_axis Poloidal flux on the axis.
 * @param psi_edge Poloidal flux at the edge.
 * @param bmax_table Maximum of |B| on the flux surfaces, at equidistant values in [0, 1] of the square root of the
 * normalized flux; at least two entries. It is read for shift_mode = 2 only.
 *
 * Holes (markers[0, ip] == -1) are skipped.
 */
extern "C" __global__ void eval_canonical_toroidal_moment_6d(Array2D<double> markers, DerhamArgs args_derham,
                                                             int first_diagnostics_idx, double epsilon, double B0,
                                                             double R0, Array3D<double> absB, int shift_mode,
                                                             double psi_axis, double psi_edge,
                                                             Array1D<double> bmax_table) {
    // CUDA-only: the marker of this thread replaces the pyccel loop variable
    long long ip = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (ip >= markers.shape[1]) return;

    int n_table = bmax_table.shape[0];

    // only do something if particle is a "true" particle (i.e. not a hole)
    if (markers(0, ip) == -1.0) return;

    double eta1 = markers(0, ip);
    double eta2 = markers(1, ip);
    double eta3 = markers(2, ip);

    double energy = markers(first_diagnostics_idx + 3, ip);
    double mu = markers(first_diagnostics_idx + 4, ip);
    double psi = markers(first_diagnostics_idx + 5, ip);
    double v_para = markers(first_diagnostics_idx + 6, ip);

    // spline evaluation; CUDA-only scratch holds the spline values pyccel keeps in args_derham
    evaluation_kernels_3d::SplineScratch scratch;
    evaluation_kernels_3d::get_spans(eta1, eta2, eta3, args_derham, scratch);
    int span1 = scratch.span1, span2 = scratch.span2, span3 = scratch.span3;

    double abs_B = evaluation_kernels_3d::eval_0form_spline_mpi(span1, span2, span3, args_derham, scratch, absB);

    // canonical toroidal momentum
    double p_phi = psi - epsilon * B0 * R0 / abs_B * v_para;
    markers(first_diagnostics_idx + 5, ip) = p_phi;

    // CUDA-only: numpy.sign(v_para), zero for v_para = 0
    double sign_v_para = (v_para > 0.0) - (v_para < 0.0);

    if (shift_mode == 1) {
        if (energy - mu * B0 > 0)
            markers(first_diagnostics_idx + 5, ip) += epsilon * sign_v_para * sqrt(2 * (energy - mu * B0)) * R0;
    } else if (shift_mode == 2) {
        // maximum of abs(B) on the flux surface psi = p_phi (table in the square root of the clamped normalized flux)
        double s = (p_phi - psi_axis) / (psi_edge - psi_axis);
        // clamp to [0, 1] (a NaN goes to 0, never out of the table)
        if (s > 1.0)
            s = 1.0;
        else if (!(s >= 0.0))
            s = 0.0;
        double rho = sqrt(s) * (n_table - 1);
        int i_tab = (int)floor(rho);
        if (i_tab > n_table - 2) i_tab = n_table - 2;
        double b_ref = bmax_table(i_tab) + (rho - i_tab) * (bmax_table(i_tab + 1) - bmax_table(i_tab));

        if (energy - mu * b_ref > 0)
            markers(first_diagnostics_idx + 5, ip) +=
                epsilon * sign_v_para * sqrt(2 * (energy - mu * b_ref)) * R0 * (B0 / b_ref);
    }
}
