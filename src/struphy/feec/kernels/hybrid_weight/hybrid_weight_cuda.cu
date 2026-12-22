// CUDA version of hybrid_weight (hybrid_weight_kernels.py), with the same arguments in the same order.
#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "struphy/geometry/evaluation_kernels.cuh"

using namespace struphy_cuda;

/**
 * Multiply a vector field at the quadrature points with the metric tensor G = DF^T DF and divide it by the density, as
 * in hybrid_weight_kernels.hybrid_weight.
 *
 * One thread per quadrature point (iel1, iel2, iel3, q1, q2, q3): n_threads = nel1 * nel2 * nel3 * nq1 * nq2 * nq3
 * (see __init__.py), q3 varying fastest. Each thread reads and overwrites the three components at its own point only.
 * Where the density is below 0.001, the result is zero.
 *
 * @param pads1, pads2, pads3 Paddings (ghost regions) of `n_data`.
 * @param pts1, pts2, pts3 Quadrature points [element, quadrature point], per direction.
 * @param spans1, spans2, spans3 Knot span index of each local element; only their lengths nel1, nel2, nel3 are used.
 * @param nq1, nq2, nq3 Number of quadrature points per element.
 * @param w1, w2, w3 Quadrature weights (not used, as in pyccel).
 * @param data1, data2, data3 Components of the field [flattened point 1, flattened point 2, flattened point 3];
 *        overwritten with the result.
 * @param n_data Density at the quadrature points [element 1, 2, 3 (with ghost regions), q1, q2, q3].
 * @param args_domain Mapping arguments; every spline and analytic mapping.
 */
extern "C" __global__ void hybrid_weight(int pads1, int pads2, int pads3, Array2D<double> pts1, Array2D<double> pts2,
                                         Array2D<double> pts3, Array1D<long long> spans1, Array1D<long long> spans2,
                                         Array1D<long long> spans3, int nq1, int nq2, int nq3, Array2D<double> w1,
                                         Array2D<double> w2, Array2D<double> w3, Array3D<double> data1,
                                         Array3D<double> data2, Array3D<double> data3, Array6D<double> n_data,
                                         DomainArgs args_domain)
{
    const long long nel1 = spans1.size();
    const long long nel2 = spans2.size();
    const long long nel3 = spans3.size();

    CUNUMPY_THREAD_1D(thread, nel1 * nel2 * nel3 * nq1 * nq2 * nq3);

    // CUDA-only: split the thread index into the pyccel loop variables (iel1, iel2, iel3, q1, q2, q3), q3 fastest
    long long rest = thread;
    const long long q3 = rest % nq3; rest /= nq3;
    const long long q2 = rest % nq2; rest /= nq2;
    const long long q1 = rest % nq1; rest /= nq1;
    const long long iel3 = rest % nel3; rest /= nel3;
    const long long iel2 = rest % nel2; rest /= nel2;
    const long long iel1 = rest;

    // 3x3 matrices, row-major
    double df_out[9], G[9];
    double value_new[3];

    const double value1 = data1(iel1 * nq1 + q1, iel2 * nq2 + q2, iel3 * nq3 + q3);
    const double value2 = data2(iel1 * nq1 + q1, iel2 * nq2 + q2, iel3 * nq3 + q3);
    const double value3 = data3(iel1 * nq1 + q1, iel2 * nq2 + q2, iel3 * nq3 + q3);

    const double eta1 = pts1(iel1, q1);
    const double eta2 = pts2(iel2, q2);
    const double eta3 = pts3(iel3, q3);

    evaluation_kernels::df(eta1, eta2, eta3, args_domain, df_out);

    G[0] = df_out[0] * df_out[0] + df_out[3] * df_out[3] + df_out[6] * df_out[6];
    G[1] = df_out[0] * df_out[1] + df_out[3] * df_out[4] + df_out[6] * df_out[7];
    G[2] = df_out[0] * df_out[2] + df_out[3] * df_out[5] + df_out[6] * df_out[8];

    G[4] = df_out[1] * df_out[1] + df_out[4] * df_out[4] + df_out[7] * df_out[7];
    G[5] = df_out[1] * df_out[2] + df_out[4] * df_out[5] + df_out[7] * df_out[8];

    G[8] = df_out[2] * df_out[2] + df_out[5] * df_out[5] + df_out[8] * df_out[8];

    G[3] = G[1];
    G[6] = G[2];
    G[7] = G[5];

    double overn;
    if (n_data(pads1 + iel1, pads2 + iel2, pads3 + iel3, q1, q2, q3) < 0.001) {
        overn = 0.0;
    } else {
        overn = 1.0 / n_data(pads1 + iel1, pads2 + iel2, pads3 + iel3, q1, q2, q3);
    }

    value_new[0] = (G[0] * value1 + G[1] * value2 + G[2] * value3) * overn;
    value_new[1] = (G[3] * value1 + G[4] * value2 + G[5] * value3) * overn;
    value_new[2] = (G[6] * value1 + G[7] * value2 + G[8] * value3) * overn;

    data1(iel1 * nq1 + q1, iel2 * nq2 + q2, iel3 * nq3 + q3) = value_new[0];
    data2(iel1 * nq1 + q1, iel2 * nq2 + q2, iel3 * nq3 + q3) = value_new[1];
    data3(iel1 * nq1 + q1, iel2 * nq2 + q2, iel3 * nq3 + q3) = value_new[2];
}
