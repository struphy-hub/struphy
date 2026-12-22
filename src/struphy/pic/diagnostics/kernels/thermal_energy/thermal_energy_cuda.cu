// NVRTC provides the device math functions (log, fabs) without a host math.h header.
#include "cunumpy/atomic.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"
#include "struphy/linear_algebra/linalg_kernels.cuh"

using namespace struphy_cuda;

/**
 * Thermal energy int n ln(n) sqrt(g) d eta of the electrons by quadrature, as in thermal_energy_kernels.thermal_energy.
 *
 * One thread per quadrature point (nel1 nel2 nel3 nq1 nq2 nq3 threads, _n_threads in __init__.py); the thread index
 * runs over (iel1, iel2, iel3, q1, q2, q3) with q3 the fastest.
 *
 * @param res Result (one entry); every quadrature point adds its contribution atomically. It must be zero before the
 * launch: pyccel sets it to zero itself, which no thread could do here before the others add to it.
 * @param density Density at the quadrature points, density[pads1 + iel1, pads2 + iel2, pads3 + iel3, q1, q2, q3];
 * values with |n| < 1e-5 are replaced by 1 (no contribution).
 * @param pads1 Size of the ghost region in direction 1.
 * @param pads2 Size of the ghost region in direction 2.
 * @param pads3 Size of the ghost region in direction 3.
 * @param nel1 Number of cells in direction 1.
 * @param nel2 Number of cells in direction 2.
 * @param nel3 Number of cells in direction 3.
 * @param nq1 Number of quadrature points per cell in direction 1.
 * @param nq2 Number of quadrature points per cell in direction 2.
 * @param nq3 Number of quadrature points per cell in direction 3.
 * @param w1 Quadrature weights (nel1, nq1) in direction 1.
 * @param w2 Quadrature weights (nel2, nq2) in direction 2.
 * @param w3 Quadrature weights (nel3, nq3) in direction 3.
 * @param pts1 Quadrature points (nel1, nq1) in direction 1.
 * @param pts2 Quadrature points (nel2, nq2) in direction 2.
 * @param pts3 Quadrature points (nel3, nq3) in direction 3.
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 */
extern "C" __global__ void thermal_energy(Array1D<double> res, Array6D<double> density, int pads1, int pads2, int pads3,
                                          int nel1, int nel2, int nel3, int nq1, int nq2, int nq3, Array2D<double> w1,
                                          Array2D<double> w2, Array2D<double> w3, Array2D<double> pts1,
                                          Array2D<double> pts2, Array2D<double> pts3, DomainArgs args_domain) {
    // CUDA-only: the quadrature point of this thread replaces the six pyccel loops
    long long point = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (point >= (long long)nel1 * nel2 * nel3 * nq1 * nq2 * nq3) return;

    int q3 = point % nq3;
    point /= nq3;
    int q2 = point % nq2;
    point /= nq2;
    int q1 = point % nq1;
    point /= nq1;
    int iel3 = point % nel3;
    point /= nel3;
    int iel2 = point % nel2;
    int iel1 = point / nel2;

    // allocate metric coeffs
    double dfm[9];

    double eta1 = pts1(iel1, q1);
    double eta2 = pts2(iel2, q2);
    double eta3 = pts3(iel3, q3);

    double wvol = w1(iel1, q1) * w2(iel2, q2) * w3(iel3, q3);

    double vv = density(pads1 + iel1, pads2 + iel2, pads3 + iel3, q1, q2, q3);

    if (fabs(vv) < 0.00001) vv = 1.0;

    // evaluate Jacobian, result in dfm
    evaluation_kernels::df(eta1, eta2, eta3, args_domain, dfm);

    double det_df = linalg_kernels::det(dfm);

    cunumpy_atomic_add(&res(0), vv * det_df * log(vv) * wvol);
}
