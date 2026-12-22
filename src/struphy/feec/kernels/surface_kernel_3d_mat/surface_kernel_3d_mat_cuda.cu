// CUDA version of surface_kernel_3d_mat (surface_kernel_3d_mat_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "cunumpy/index.cuh"

/**
 * Integral of Lambda_i * mat_fun * Lambda_j over the boundary surface at the global index boundary_index in direction
 * normal_dir, added to the stencil matrix data, as in surface_kernel_3d_mat_kernels.surface_kernel_3d_mat.
 *
 * One thread per (surface element, codomain basis function (il1, il2), domain basis function (jl1, jl2)) of the two
 * tangential directions s1 < s2: n_threads = ne1 * ne2 * (pi_s1 + 1) * (pi_s2 + 1) * (pj_s1 + 1) * (pj_s2 + 1) (see
 * __init__.py), the element index varying slowest and jl2 fastest. Each thread computes the quadrature sum of its
 * pair and adds it to its entry of `data` with an atomic addition: neighbouring elements contribute to the same
 * entries, so only the summation order over elements differs from pyccel (round-off).
 *
 * @param spans1, spans2 Knot span index of each local element in the two tangential directions.
 * @param pi0, pi1, pi2 Degrees of the codomain basis functions along the logical axes 0, 1, 2.
 * @param pj0, pj1, pj2 Degrees of the domain basis functions along the logical axes 0, 1, 2.
 * @param starts0, starts1, starts2 Global start index of the rows on this process, along the logical axes 0, 1, 2.
 * @param pads0, pads1, pads2 Paddings (ghost regions) of `data`, along the logical axes 0, 1, 2.
 * @param w1, w2 Quadrature weights in the two tangential directions [element, quadrature point].
 * @param bi1, bi2 Codomain basis functions in the two tangential directions [element, local basis function,
 *        derivative, quadrature point].
 * @param bj1, bj2 Domain basis functions, same layout.
 * @param boundary_index Global index of the surface in direction normal_dir.
 * @param normal_dir Logical direction normal to the surface: 0, 1, or 2 (any other value counts as 2).
 * @param mat_fun Weight function at the surface quadrature points [flattened point 1, flattened point 2].
 * @param data StencilMatrix data (rows with ghost regions..., diagonals...); the results are added (not set).
 */
extern "C" __global__ void surface_kernel_3d_mat(Array1D<long long> spans1, Array1D<long long> spans2, int pi0,
                                                 int pi1, int pi2, int pj0, int pj1, int pj2, int starts0,
                                                 int starts1, int starts2, int pads0, int pads1, int pads2,
                                                 Array2D<double> w1, Array2D<double> w2, Array4D<double> bi1,
                                                 Array4D<double> bi2, Array4D<double> bj1, Array4D<double> bj2,
                                                 int boundary_index, int normal_dir, Array2D<double> mat_fun,
                                                 Array6D<double> data)
{
    const long long ne1 = spans1.size();
    const long long ne2 = spans2.size();

    // select the normal (n) and the two tangential (s1, s2) directions
    int pi_s1, pi_s2, pj_s1, pj_s2;
    int starts_n, starts_s1, starts_s2;
    int pads_n, pads_s1, pads_s2;
    if (normal_dir == 0) {
        pi_s1 = pi1;
        pi_s2 = pi2;
        pj_s1 = pj1;
        pj_s2 = pj2;
        starts_n = starts0;
        starts_s1 = starts1;
        starts_s2 = starts2;
        pads_n = pads0;
        pads_s1 = pads1;
        pads_s2 = pads2;
    } else if (normal_dir == 1) {
        pi_s1 = pi0;
        pi_s2 = pi2;
        pj_s1 = pj0;
        pj_s2 = pj2;
        starts_n = starts1;
        starts_s1 = starts0;
        starts_s2 = starts2;
        pads_n = pads1;
        pads_s1 = pads0;
        pads_s2 = pads2;
    } else {
        pi_s1 = pi0;
        pi_s2 = pi1;
        pj_s1 = pj0;
        pj_s2 = pj1;
        starts_n = starts2;
        starts_s1 = starts0;
        starts_s2 = starts1;
        pads_n = pads2;
        pads_s1 = pads0;
        pads_s2 = pads1;
    }

    const long long ni1 = pi_s1 + 1, ni2 = pi_s2 + 1;
    const long long nj1 = pj_s1 + 1, nj2 = pj_s2 + 1;

    CUNUMPY_THREAD_1D(thread, ne1 * ne2 * ni1 * ni2 * nj1 * nj2);

    // CUDA-only: split the thread index into the pyccel loop variables (iel1, iel2, il1, il2, jl1, jl2), jl2 fastest
    long long rest = thread;
    const long long jl2 = rest % nj2; rest /= nj2;
    const long long jl1 = rest % nj1; rest /= nj1;
    const long long il2 = rest % ni2; rest /= ni2;
    const long long il1 = rest % ni1; rest /= ni1;
    const long long iel2 = rest % ne2; rest /= ne2;
    const long long iel1 = rest;

    const long long nq1 = w1.shape[1];
    const long long nq2 = w2.shape[1];

    const long long i_local_n = boundary_index - starts_n;

    const long long i_global1 = spans1(iel1) - pi_s1 + il1;
    const long long i_global2 = spans2(iel2) - pi_s2 + il2;

    const long long i_local1 = i_global1 - starts_s1;
    const long long i_local2 = i_global2 - starts_s2;

    const long long j_local1 = jl1 - il1;
    const long long j_local2 = jl2 - il2;

    double value = 0.0;

    for (long long q1 = 0; q1 < nq1; ++q1) {
        for (long long q2 = 0; q2 < nq2; ++q2) {
            const double wvol = w1(iel1, q1) * w2(iel2, q2) * mat_fun(iel1 * nq1 + q1, iel2 * nq2 + q2);

            value += wvol * bi1(iel1, il1, 0, q1) * bi2(iel2, il2, 0, q2) * bj1(iel1, jl1, 0, q1) *
                     bj2(iel2, jl2, 0, q2);
        }
    }

    // CUDA-only: the entry of `data` this thread adds to
    double* entry;
    if (normal_dir == 0) {
        entry = &data(pads_n + i_local_n, pads_s1 + i_local1, pads_s2 + i_local2, pads_n, pads_s1 + j_local1,
                      pads_s2 + j_local2);
    } else if (normal_dir == 1) {
        entry = &data(pads_s1 + i_local1, pads_n + i_local_n, pads_s2 + i_local2, pads_s1 + j_local1, pads_n,
                      pads_s2 + j_local2);
    } else {
        entry = &data(pads_s1 + i_local1, pads_s2 + i_local2, pads_n + i_local_n, pads_s1 + j_local1,
                      pads_s2 + j_local2, pads_n);
    }
    cunumpy_atomic_add(entry, value);
}
