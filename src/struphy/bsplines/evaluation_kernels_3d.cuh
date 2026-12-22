#pragma once
#include "struphy/kernel_arguments/pusher_args.cuh"
#include "struphy/kernel_arguments/spline_args.cuh"
#include "struphy/bsplines/bsplines_kernels.cuh"
#include "struphy/bsplines/evaluation_kernels_1d.cuh"
#include "cunumpy/array_view.cuh"
namespace struphy_cuda::evaluation_kernels_3d {
/** Per-thread outputs of get_spans; spline names match DerhamArguments. */
struct SplineScratch {
    int span1, span2, span3;
    double bn1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], bn2[bsplines_kernels::MAX_SPLINE_DEGREE + 1],
        bn3[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    double bd1[bsplines_kernels::MAX_SPLINE_DEGREE], bd2[bsplines_kernels::MAX_SPLINE_DEGREE],
        bd3[bsplines_kernels::MAX_SPLINE_DEGREE];
};

/**
 * Compute knot spans and B-/D-spline values, as in evaluation_kernels_3d.get_spans.
 *
 * @param eta1 Logical coordinate along the first axis.
 * @param eta2 Logical coordinate along the second axis.
 * @param eta3 Logical coordinate along the third axis.
 * @param args_derham Knot sequences, lengths and degrees (between 1 and 8).
 * @param scratch Thread-local output spans and spline values.
 *
 * Pyccel returns span1/span2/span3 and writes bn1/bd1, etc. into args_derham.
 * CUDA writes all outputs into scratch to avoid sharing mutable arrays
 * between marker threads.
 */
__device__ inline void get_spans(double eta1, double eta2, double eta3,
                                const DerhamArgs& args_derham, SplineScratch& scratch) {
    int span1 = bsplines_kernels::find_span(args_derham.tn1, args_derham.nt1, args_derham.pn[0], eta1);
    int span2 = bsplines_kernels::find_span(args_derham.tn2, args_derham.nt2, args_derham.pn[1], eta2);
    int span3 = bsplines_kernels::find_span(args_derham.tn3, args_derham.nt3, args_derham.pn[2], eta3);
    scratch.span1 = span1;
    scratch.span2 = span2;
    scratch.span3 = span3;
    bsplines_kernels::b_d_splines_slim(args_derham.tn1, args_derham.pn[0], eta1, span1, scratch.bn1, scratch.bd1);
    bsplines_kernels::b_d_splines_slim(args_derham.tn2, args_derham.pn[1], eta2, span2, scratch.bn2, scratch.bd2);
    bsplines_kernels::b_d_splines_slim(args_derham.tn3, args_derham.pn[2], eta3, span3, scratch.bn3, scratch.bd3);
}

/**
 * Sum the non-zero contributions of a distributed spline, as in evaluation_kernels_3d.eval_spline_mpi_kernel.
 *
 * @param p1 Degree of the univariate splines along the first axis.
 * @param p2 Degree of the univariate splines along the second axis.
 * @param p3 Degree of the univariate splines along the third axis.
 * @param basis1 The p1 + 1 non-zero basis values along the first axis.
 * @param basis2 The p2 + 1 non-zero basis values along the second axis.
 * @param basis3 The p3 + 1 non-zero basis values along the third axis.
 * @param span1 Knot span index along the first axis.
 * @param span2 Knot span index along the second axis.
 * @param span3 Knot span index along the third axis.
 * @param _data Spline coefficients of the current process (the _data of a StencilVector); strides as in cunumpy/array_view.cuh.
 * @param starts Start indices of the current process (three entries).
 * @return spline_value, the value of the tensor-product spline.
 */
__device__ inline double eval_spline_mpi_kernel(int p1, int p2, int p3, const double* basis1, const double* basis2,
                                                const double* basis3, int span1, int span2, int span3,
                                                Array3D<double> _data, const long long* starts) {
    double spline_value = 0.;
    for (int il1 = 0; il1 <= p1; ++il1) {
        long long i1 = span1 + il1 - starts[0];
        for (int il2 = 0; il2 <= p2; ++il2) {
            long long i2 = span2 + il2 - starts[1];
            for (int il3 = 0; il3 <= p3; ++il3) {
                long long i3 = span3 + il3 - starts[2];
                spline_value += _data(i1, i2, i3) * basis1[il1] * basis2[il2] * basis3[il3];
            }
        }
    }
    return spline_value;
}

/**
 * Evaluate a 0-form spline, as in evaluation_kernels_3d.eval_0form_spline_mpi.
 *
 * @param span1 Knot span index along the first axis (from get_spans).
 * @param span2 Knot span index along the second axis.
 * @param span3 Knot span index along the third axis.
 * @param args_derham Spline degrees and start indices.
 * @param scratch N-spline values from get_spans; pyccel reads them from args_derham.bn1, bn2, bn3.
 * @param form_coeffs Coefficients of the 0-form (N N N).
 * @return out, the value of the 0-form at the point of get_spans.
 */
__device__ inline double eval_0form_spline_mpi(int span1, int span2, int span3, const DerhamArgs& args_derham,
                                               const SplineScratch& scratch, Array3D<double> form_coeffs) {
    double out = eval_spline_mpi_kernel(args_derham.pn[0], args_derham.pn[1], args_derham.pn[2], scratch.bn1,
                                        scratch.bn2, scratch.bn3, span1, span2, span3, form_coeffs, args_derham.starts);
    return out;
}

/**
 * Evaluate the three components of a 1-form spline, as in evaluation_kernels_3d.eval_1form_spline_mpi.
 *
 * @param span1 Knot span index along the first axis (from get_spans).
 * @param span2 Knot span index along the second axis.
 * @param span3 Knot span index along the third axis.
 * @param args_derham Spline degrees and start indices.
 * @param scratch N- and D-spline values from get_spans; pyccel reads them from args_derham.bn1, ..., bd3.
 * @param form_coeffs_1 Coefficients of the first component (D N N).
 * @param form_coeffs_2 Coefficients of the second component (N D N).
 * @param form_coeffs_3 Coefficients of the third component (N N D).
 * @param out Output buffer for the three components.
 */
__device__ inline void eval_1form_spline_mpi(int span1, int span2, int span3, const DerhamArgs& args_derham,
                                             const SplineScratch& scratch, Array3D<double> form_coeffs_1,
                                             Array3D<double> form_coeffs_2, Array3D<double> form_coeffs_3,
                                             double* out) {
    out[0] = eval_spline_mpi_kernel(args_derham.pn[0] - 1, args_derham.pn[1], args_derham.pn[2], scratch.bd1,
                                    scratch.bn2, scratch.bn3, span1, span2, span3, form_coeffs_1, args_derham.starts);
    out[1] = eval_spline_mpi_kernel(args_derham.pn[0], args_derham.pn[1] - 1, args_derham.pn[2], scratch.bn1,
                                    scratch.bd2, scratch.bn3, span1, span2, span3, form_coeffs_2, args_derham.starts);
    out[2] = eval_spline_mpi_kernel(args_derham.pn[0], args_derham.pn[1], args_derham.pn[2] - 1, scratch.bn1,
                                    scratch.bn2, scratch.bd3, span1, span2, span3, form_coeffs_3, args_derham.starts);
}

/**
 * Evaluate the three components of a 2-form spline, as in evaluation_kernels_3d.eval_2form_spline_mpi.
 *
 * @param span1 Knot span index along the first axis (from get_spans).
 * @param span2 Knot span index along the second axis.
 * @param span3 Knot span index along the third axis.
 * @param args_derham Spline degrees and start indices.
 * @param scratch N- and D-spline values from get_spans; pyccel reads them from args_derham.bn1, ..., bd3.
 * @param form_coeffs_1 Coefficients of the first component (N D D).
 * @param form_coeffs_2 Coefficients of the second component (D N D).
 * @param form_coeffs_3 Coefficients of the third component (D D N).
 * @param out Output buffer for the three components.
 */
__device__ inline void eval_2form_spline_mpi(int span1, int span2, int span3, const DerhamArgs& args_derham,
                                             const SplineScratch& scratch, Array3D<double> form_coeffs_1,
                                             Array3D<double> form_coeffs_2, Array3D<double> form_coeffs_3,
                                             double* out) {
    out[0] = eval_spline_mpi_kernel(args_derham.pn[0], args_derham.pn[1] - 1, args_derham.pn[2] - 1, scratch.bn1,
                                    scratch.bd2, scratch.bd3, span1, span2, span3, form_coeffs_1, args_derham.starts);
    out[1] = eval_spline_mpi_kernel(args_derham.pn[0] - 1, args_derham.pn[1], args_derham.pn[2] - 1, scratch.bd1,
                                    scratch.bn2, scratch.bd3, span1, span2, span3, form_coeffs_2, args_derham.starts);
    out[2] = eval_spline_mpi_kernel(args_derham.pn[0] - 1, args_derham.pn[1] - 1, args_derham.pn[2], scratch.bd1,
                                    scratch.bd2, scratch.bn3, span1, span2, span3, form_coeffs_3, args_derham.starts);
}

/**
 * Evaluate the three components of a vector-field spline in (H^1)^3, as in
 * evaluation_kernels_3d.eval_vectorfield_spline_mpi.
 *
 * @param span1 Knot span index along the first axis (from get_spans).
 * @param span2 Knot span index along the second axis.
 * @param span3 Knot span index along the third axis.
 * @param args_derham Spline degrees and start indices.
 * @param scratch N-spline values from get_spans; pyccel reads them from args_derham.bn1, bn2, bn3.
 * @param form_coeffs_1 Coefficients of the first component (N N N).
 * @param form_coeffs_2 Coefficients of the second component (N N N).
 * @param form_coeffs_3 Coefficients of the third component (N N N).
 * @param out Output buffer for the three components.
 */
__device__ inline void eval_vectorfield_spline_mpi(int span1, int span2, int span3, const DerhamArgs& args_derham,
                                                   const SplineScratch& scratch, Array3D<double> form_coeffs_1,
                                                   Array3D<double> form_coeffs_2, Array3D<double> form_coeffs_3,
                                                   double* out) {
    out[0] = eval_spline_mpi_kernel(args_derham.pn[0], args_derham.pn[1], args_derham.pn[2], scratch.bn1,
                                    scratch.bn2, scratch.bn3, span1, span2, span3, form_coeffs_1, args_derham.starts);
    out[1] = eval_spline_mpi_kernel(args_derham.pn[0], args_derham.pn[1], args_derham.pn[2], scratch.bn1,
                                    scratch.bn2, scratch.bn3, span1, span2, span3, form_coeffs_2, args_derham.starts);
    out[2] = eval_spline_mpi_kernel(args_derham.pn[0], args_derham.pn[1], args_derham.pn[2], scratch.bn1,
                                    scratch.bn2, scratch.bn3, span1, span2, span3, form_coeffs_3, args_derham.starts);
}

// Point-wise evaluation shared by the eval_spline_mpi_* kernels (bsplines/kernels/<name>/<name>_cuda.cu).
/**
 * Point-wise evaluation of a distributed tensor-product spline, as in evaluation_kernels_3d.eval_spline_mpi.
 *
 * @param eta1 Evaluation point along the first axis.
 * @param eta2 Evaluation point along the second axis.
 * @param eta3 Evaluation point along the third axis.
 * @param _data Spline coefficients of the current process (the _data of a StencilVector), any strides.
 * @param args_spline Kind of 1d basis (0 = N-spline, 1 = D-spline), spline degrees (1 to 8) and knot vectors
 *        (contiguous) of V0 in each direction, and start indices of the splines on the current process.
 * @return value, the value of the spline at (eta1, eta2, eta3).
 *
 * Pyccel writes the spline values into bn1, ..., bd3 of args_spline; here they are fields of the thread-local
 * SplineScratch.
 */
__device__ inline double eval_spline_mpi(double eta1, double eta2, double eta3, Array3D<double> _data,
                                         const SplineArgs& args_spline) {
    SplineScratch scratch;

    // get spline values at eta
    scratch.span1 =
        bsplines_kernels::find_span(args_spline.tn1.data, args_spline.tn1.shape[0], args_spline.pn[0], eta1);
    scratch.span2 =
        bsplines_kernels::find_span(args_spline.tn2.data, args_spline.tn2.shape[0], args_spline.pn[1], eta2);
    scratch.span3 =
        bsplines_kernels::find_span(args_spline.tn3.data, args_spline.tn3.shape[0], args_spline.pn[2], eta3);
    bsplines_kernels::b_d_splines_slim(args_spline.tn1.data, args_spline.pn[0], eta1, scratch.span1, scratch.bn1,
                                       scratch.bd1);
    bsplines_kernels::b_d_splines_slim(args_spline.tn2.data, args_spline.pn[1], eta2, scratch.span2, scratch.bn2,
                                       scratch.bd2);
    bsplines_kernels::b_d_splines_slim(args_spline.tn3.data, args_spline.pn[2], eta3, scratch.span3, scratch.bn3,
                                       scratch.bd3);

    const double* b1 = args_spline.kind[0] == 0 ? scratch.bn1 : scratch.bd1;
    const double* b2 = args_spline.kind[1] == 0 ? scratch.bn2 : scratch.bd2;
    const double* b3 = args_spline.kind[2] == 0 ? scratch.bn3 : scratch.bd3;

    double value = eval_spline_mpi_kernel(
        args_spline.pn[0] - args_spline.kind[0], args_spline.pn[1] - args_spline.kind[1],
        args_spline.pn[2] - args_spline.kind[2], b1, b2, b3, scratch.span1, scratch.span2, scratch.span3, _data,
        args_spline.starts);
    return value;
}

/**
 * Sum the non-zero contributions of a spline with global coefficients, as in evaluation_kernels_3d.evaluation_kernel_3d.
 *
 * @param p1 Degree of the univariate splines along the first axis.
 * @param p2 Degree of the univariate splines along the second axis.
 * @param p3 Degree of the univariate splines along the third axis.
 * @param basis1 The p1 + 1 non-zero basis values along the first axis.
 * @param basis2 The p2 + 1 non-zero basis values along the second axis.
 * @param basis3 The p3 + 1 non-zero basis values along the third axis.
 * @param ind1 Global indices of the p1 + 1 non-vanishing splines along the first axis (a row of DomainArgs.ind1).
 * @param ind2 Global indices of the p2 + 1 non-vanishing splines along the second axis.
 * @param ind3 Global indices of the p3 + 1 non-vanishing splines along the third axis.
 * @param coeff The spline coefficients c_ijk (serial, global array, any strides).
 * @return spline_value, the value of the tensor-product spline.
 */
__device__ inline double evaluation_kernel_3d(int p1, int p2, int p3, const double* basis1, const double* basis2,
                                              const double* basis3, Array1D<long long> ind1, Array1D<long long> ind2,
                                              Array1D<long long> ind3, Array3D<double> coeff) {
    double spline_value = 0.;
    for (int il1 = 0; il1 <= p1; ++il1) {
        long long i1 = ind1(il1);
        for (int il2 = 0; il2 <= p2; ++il2) {
            long long i2 = ind2(il2);
            for (int il3 = 0; il3 <= p3; ++il3) {
                long long i3 = ind3(il3);
                spline_value += coeff(i1, i2, i3) * basis1[il1] * basis2[il2] * basis3[il3];
            }
        }
    }
    return spline_value;
}

/**
 * Point-wise evaluation of a tensor-product spline with global coefficients, as in evaluation_kernels_3d.evaluate_3d.
 *
 * @param kind1 Kind of the splines along the first axis: 1 for B-splines, 2 for M-splines, 3 for derivatives of
 *        B-splines.
 * @param kind2 Kind of the splines along the second axis.
 * @param kind3 Kind of the splines along the third axis.
 * @param t1 Knot vector along the first axis (contiguous).
 * @param nt1 Number of knots in t1; CUDA pointers do not carry the length len(t1).
 * @param t2 Knot vector along the second axis (contiguous).
 * @param nt2 Number of knots in t2.
 * @param t3 Knot vector along the third axis (contiguous).
 * @param nt3 Number of knots in t3.
 * @param p1 Spline degree along the first axis, at most MAX_SPLINE_DEGREE.
 * @param p2 Spline degree along the second axis, at most MAX_SPLINE_DEGREE.
 * @param p3 Spline degree along the third axis, at most MAX_SPLINE_DEGREE.
 * @param ind1 Global indices of the non-vanishing splines in each element, shape (number of elements, p1 + 1).
 * @param ind2 Global indices along the second axis, shape (number of elements, p2 + 1).
 * @param ind3 Global indices along the third axis, shape (number of elements, p3 + 1).
 * @param coeff The spline coefficients c_ijk (serial, global array, any strides).
 * @param eta1 First coordinate of the evaluation point.
 * @param eta2 Second coordinate of the evaluation point.
 * @param eta3 Third coordinate of the evaluation point.
 * @return spline_value, the value of the tensor-product spline at (eta1, eta2, eta3).
 */
__device__ inline double evaluate_3d(int kind1, int kind2, int kind3, const double* t1, int nt1, const double* t2,
                                     int nt2, const double* t3, int nt3, int p1, int p2, int p3,
                                     const Array2D<long long>& ind1, const Array2D<long long>& ind2,
                                     const Array2D<long long>& ind3, Array3D<double> coeff, double eta1, double eta2,
                                     double eta3) {
    double b1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], b2[bsplines_kernels::MAX_SPLINE_DEGREE + 1],
        b3[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    long long tmp1[bsplines_kernels::MAX_SPLINE_DEGREE + 1], tmp2[bsplines_kernels::MAX_SPLINE_DEGREE + 1],
        tmp3[bsplines_kernels::MAX_SPLINE_DEGREE + 1];
    evaluation_kernels_1d::basis_values(kind1, t1, nt1, p1, ind1, eta1, b1, tmp1);
    evaluation_kernels_1d::basis_values(kind2, t2, nt2, p2, ind2, eta2, b2, tmp2);
    evaluation_kernels_1d::basis_values(kind3, t3, nt3, p3, ind3, eta3, b3, tmp3);

    // sum up non-vanishing contributions
    double spline_value =
        evaluation_kernel_3d(p1, p2, p3, b1, b2, b3, Array1D<long long>{tmp1, {p1 + 1}, {1}},
                             Array1D<long long>{tmp2, {p2 + 1}, {1}}, Array1D<long long>{tmp3, {p3 + 1}, {1}}, coeff);
    return spline_value;
}

/**
 * Split the kind of a 3d spline evaluation into the kinds of its three directions.
 *
 * CUDA-only helper for the kind branches of the pyccel kernels evaluate_tensor_product, evaluate_matrix and
 * evaluate_sparse.
 *
 * @param kind 0: NNN, 11: DNN, 12: NDN, 13: NND, 21: NDD, 22: DND, 23: DDN, 3: DDD, 41: dN/deta N N, 42: N dN/deta N,
 *        43: N N dN/deta.
 * @param kind1 Output kind along the first axis, as evaluate_3d takes it.
 * @param kind2 Output kind along the second axis.
 * @param kind3 Output kind along the third axis.
 * @return false for any other kind, for which the pyccel kernels write nothing.
 */
__device__ inline bool split_kind(int kind, int& kind1, int& kind2, int& kind3) {
    kind1 = 1;
    kind2 = 1;
    kind3 = 1;
    if (kind == 0) return true;
    if (kind == 11) {
        kind1 = 2;
    } else if (kind == 12) {
        kind2 = 2;
    } else if (kind == 13) {
        kind3 = 2;
    } else if (kind == 21) {
        kind2 = 2;
        kind3 = 2;
    } else if (kind == 22) {
        kind1 = 2;
        kind3 = 2;
    } else if (kind == 23) {
        kind1 = 2;
        kind2 = 2;
    } else if (kind == 3) {
        kind1 = 2;
        kind2 = 2;
        kind3 = 2;
    } else if (kind == 41) {
        kind1 = 3;
    } else if (kind == 42) {
        kind2 = 3;
    } else if (kind == 43) {
        kind3 = 3;
    } else {
        return false;
    }
    return true;
}

/**
 * Derivative of a distributed spline in one direction, as in evaluation_kernels_3d.eval_spline_derivative_mpi_kernel.
 *
 * @param p1 Degree of the univariate splines along the first axis.
 * @param p2 Degree of the univariate splines along the second axis.
 * @param p3 Degree of the univariate splines along the third axis.
 * @param basis1 The p1 + 1 non-zero basis values along the first axis.
 * @param basis2 The p2 + 1 non-zero basis values along the second axis.
 * @param basis3 The p3 + 1 non-zero basis values along the third axis.
 * @param span1 Knot span index along the first axis.
 * @param span2 Knot span index along the second axis.
 * @param span3 Knot span index along the third axis.
 * @param _data Spline coefficients of the current process (the _data of a StencilVector), any strides.
 * @param starts Start indices of the current process (three entries).
 * @param direction Axis of the derivative: 1, 2 or 3 (any other value gives zero, as in pyccel).
 * @return spline_value, the sum over the coefficient differences along the axis times the basis values.
 *
 * The three direction branches of the pyccel kernel differ only in the shifted index, here (d1, d2, d3).
 */
__device__ inline double eval_spline_derivative_mpi_kernel(int p1, int p2, int p3, const double* basis1,
                                                           const double* basis2, const double* basis3, int span1,
                                                           int span2, int span3, Array3D<double> _data,
                                                           const long long* starts, int direction) {
    double spline_value = 0.;
    if (direction < 1 || direction > 3) return spline_value;
    // CUDA-only: index shift by one along the axis of the derivative
    int d1 = direction == 1, d2 = direction == 2, d3 = direction == 3;
    for (int il1 = 0; il1 <= p1; ++il1) {
        long long i1 = span1 + il1 - starts[0];
        for (int il2 = 0; il2 <= p2; ++il2) {
            long long i2 = span2 + il2 - starts[1];
            for (int il3 = 0; il3 <= p3; ++il3) {
                long long i3 = span3 + il3 - starts[2];
                spline_value += (_data(i1 + d1, i2 + d2, i3 + d3) - _data(i1, i2, i3)) * basis1[il1] * basis2[il2] *
                                basis3[il3];
            }
        }
    }
    return spline_value;
}

/**
 * Evaluate a 3-form spline, as in evaluation_kernels_3d.eval_3form_spline_mpi.
 *
 * @param span1 Knot span index along the first axis (from get_spans).
 * @param span2 Knot span index along the second axis.
 * @param span3 Knot span index along the third axis.
 * @param args_derham Spline degrees and start indices.
 * @param scratch D-spline values from get_spans; pyccel reads them from args_derham.bd1, bd2, bd3.
 * @param form_coeffs Coefficients of the 3-form (D D D).
 * @return out, the value of the 3-form at the point of get_spans.
 */
__device__ inline double eval_3form_spline_mpi(int span1, int span2, int span3, const DerhamArgs& args_derham,
                                               const SplineScratch& scratch, Array3D<double> form_coeffs) {
    double out = eval_spline_mpi_kernel(args_derham.pn[0] - 1, args_derham.pn[1] - 1, args_derham.pn[2] - 1,
                                        scratch.bd1, scratch.bd2, scratch.bd3, span1, span2, span3, form_coeffs,
                                        args_derham.starts);
    return out;
}
}  // namespace struphy_cuda::evaluation_kernels_3d
