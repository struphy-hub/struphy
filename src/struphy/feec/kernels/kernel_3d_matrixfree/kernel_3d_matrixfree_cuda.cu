// CUDA version of kernel_3d_matrixfree (kernel_3d_matrixfree_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"
#include "cunumpy/index.cuh"
#include "struphy/bsplines/bsplines_kernels.cuh"

using namespace struphy_cuda;

/**
 * Action of a mass matrix on a vector without assembling the matrix, as in
 * kernel_3d_matrixfree_kernels.kernel_3d_matrixfree: integral of Lambda_i * mat_fun * f with the spline function f of
 * the coefficients data_in, added to data_out.
 *
 * One thread per (element, codomain basis function il1 in direction 1): n_threads = ne1 * ne2 * ne3 * (pi1 + 1) (see
 * __init__.py), il1 varying fastest. A thread loops over the quadrature points of its element, evaluates f there (bj)
 * and collects the integrals of its (pi2 + 1) * (pi3 + 1) basis functions in thread-local storage, which it then adds
 * to `data_out` with one atomic addition per basis function. The pyccel kernel adds every quadrature point to data_out
 * directly; that would be nq1 * nq2 * nq3 atomic additions to each entry from the same element. The threads of an
 * element repeat the evaluation of f, in exchange for more threads and less local storage. Only the summation order
 * differs from pyccel (round-off).
 *
 * @param spansi1, spansi2, spansi3 Knot span index of each local element for the codomain functions, per direction.
 * @param spansj1, spansj2, spansj3 Knot span index of each local element for the domain functions.
 * @param pi1, pi2, pi3 Degrees of the codomain basis functions; pi2 and pi3 at most MAX_SPLINE_DEGREE (8).
 * @param pj1, pj2, pj3 Degrees of the domain basis functions.
 * @param startsi1, startsi2, startsi3 Global start index of the codomain functions on this process.
 * @param startsj1, startsj2, startsj3 Global start index of the domain functions on this process.
 * @param padsi1, padsi2, padsi3 Paddings (ghost regions) of `data_out`.
 * @param padsj1, padsj2, padsj3 Paddings (ghost regions) of `data_in`.
 * @param w1, w2, w3 Quadrature weights [element, quadrature point].
 * @param bi1, bi2, bi3 Codomain basis functions [element, local basis function, derivative, quadrature point].
 * @param bj1, bj2, bj3 Domain basis functions, same layout.
 * @param mat_fun Weight function at the quadrature points [flattened point 1, flattened point 2, flattened point 3].
 * @param data_out StencilVector data (with ghost regions) of the result; the results are added (not set).
 * @param data_in StencilVector data (with ghost regions) with the coefficients of f.
 */
extern "C" __global__ void kernel_3d_matrixfree(
    Array1D<long long> spansi1, Array1D<long long> spansi2, Array1D<long long> spansi3, Array1D<long long> spansj1,
    Array1D<long long> spansj2, Array1D<long long> spansj3, int pi1, int pi2, int pi3, int pj1, int pj2, int pj3,
    int startsi1, int startsi2, int startsi3, int startsj1, int startsj2, int startsj3, int padsi1, int padsi2,
    int padsi3, int padsj1, int padsj2, int padsj3, Array2D<double> w1, Array2D<double> w2, Array2D<double> w3,
    Array4D<double> bi1, Array4D<double> bi2, Array4D<double> bi3, Array4D<double> bj1, Array4D<double> bj2,
    Array4D<double> bj3, Array3D<double> mat_fun, Array3D<double> data_out, Array3D<double> data_in)
{
    const long long ne1 = spansi1.size();
    const long long ne2 = spansi2.size();
    const long long ne3 = spansi3.size();

    const long long ni1 = pi1 + 1;

    CUNUMPY_THREAD_1D(thread, ne1 * ne2 * ne3 * ni1);

    // CUDA-only: split the thread index into the pyccel loop variables (iel1, iel2, iel3, il1), il1 fastest
    long long rest = thread;
    const long long il1 = rest % ni1; rest /= ni1;
    const long long iel3 = rest % ne3; rest /= ne3;
    const long long iel2 = rest % ne2; rest /= ne2;
    const long long iel1 = rest;

    const long long nq1 = w1.shape[1];
    const long long nq2 = w2.shape[1];
    const long long nq3 = w3.shape[1];

    // CUDA-only: integrals of the basis functions (il1, il2, il3) of this thread over its element
    constexpr int MAX_BASIS = bsplines_kernels::MAX_SPLINE_DEGREE + 1;
    double values[MAX_BASIS * MAX_BASIS];
    for (int il2 = 0; il2 < pi2 + 1; ++il2) {
        for (int il3 = 0; il3 < pi3 + 1; ++il3) values[il2 * MAX_BASIS + il3] = 0.0;
    }

    // local index of the first non-zero domain basis function (pyccel: j_local = spansj - pj + jl - startsj + padsj)
    const long long j_local1 = spansj1(iel1) - pj1 - startsj1 + padsj1;
    const long long j_local2 = spansj2(iel2) - pj2 - startsj2 + padsj2;
    const long long j_local3 = spansj3(iel3) - pj3 - startsj3 + padsj3;

    for (long long q1 = 0; q1 < nq1; ++q1) {
        for (long long q2 = 0; q2 < nq2; ++q2) {
            for (long long q3 = 0; q3 < nq3; ++q3) {
                double bj = 0.0;
                for (int jl1 = 0; jl1 < pj1 + 1; ++jl1) {
                    for (int jl2 = 0; jl2 < pj2 + 1; ++jl2) {
                        // CUDA-only: the factor of the two outer loops
                        const double bj12 = bj1(iel1, jl1, 0, q1) * bj2(iel2, jl2, 0, q2);
                        for (int jl3 = 0; jl3 < pj3 + 1; ++jl3) {
                            bj += bj12 * bj3(iel3, jl3, 0, q3) *
                                  data_in(j_local1 + jl1, j_local2 + jl2, j_local3 + jl3);
                        }
                    }
                }

                const double wvol = w1(iel1, q1) * w2(iel2, q2) * w3(iel3, q3) *
                                    mat_fun(iel1 * nq1 + q1, iel2 * nq2 + q2, iel3 * nq3 + q3);

                for (int il2 = 0; il2 < pi2 + 1; ++il2) {
                    // CUDA-only: the factor of the two outer loops
                    const double bi12 = bi1(iel1, il1, 0, q1) * bi2(iel2, il2, 0, q2);
                    for (int il3 = 0; il3 < pi3 + 1; ++il3) {
                        const double bi = bi12 * bi3(iel3, il3, 0, q3);

                        values[il2 * MAX_BASIS + il3] += wvol * bi * bj;
                    }
                }
            }
        }
    }

    for (int il2 = 0; il2 < pi2 + 1; ++il2) {
        for (int il3 = 0; il3 < pi3 + 1; ++il3) {
            // global spline indices
            const long long i_global1 = spansi1(iel1) - pi1 + il1;
            const long long i_global2 = spansi2(iel2) - pi2 + il2;
            const long long i_global3 = spansi3(iel3) - pi3 + il3;

            // local spline indices (- starts --> can be negative, will therefore be written to ghost regions)
            const long long i_local1 = i_global1 - startsi1 + padsi1;
            const long long i_local2 = i_global2 - startsi2 + padsi2;
            const long long i_local3 = i_global3 - startsi3 + padsi3;

            cunumpy_atomic_add(&data_out(i_local1, i_local2, i_local3), values[il2 * MAX_BASIS + il3]);
        }
    }
}
