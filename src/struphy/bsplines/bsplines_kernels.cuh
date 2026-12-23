#pragma once
namespace struphy_cuda::bsplines_kernels {
// Fixed capacity of the per-thread spline scratch arrays.
constexpr int MAX_SPLINE_DEGREE = 8;

/**
 * Compute the knot span containing eta, as in bsplines_kernels.find_span.
 *
 * @param t Knot sequence.
 * @param nt Number of knots; CUDA pointers do not carry the length len(t).
 * @param p B-spline degree.
 * @param eta Evaluation point.
 * @return Span index of the non-vanishing splines, clamped at the boundaries.
 */
__device__ inline int find_span(const double* t, int nt, int p, double eta) {
    int low = p, high = nt - 1 - p;
    int returnVal;
    if (eta <= t[low]) {
        returnVal = low;
    } else if (eta >= t[high]) {
        returnVal = high - 1;
    } else {
        int span = (low + high) / 2;
        while (eta < t[span] || eta >= t[span + 1]) {
            if (eta < t[span]) high = span;
            else low = span;
            span = (low + high) / 2;
        }
        returnVal = span;
    }
    return returnVal;
}

/**
 * Evaluate the p + 1 non-vanishing B-splines, as in bsplines_kernels.basis_funs.
 *
 * @param t Knot sequence.
 * @param p Degree, at most MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param values Output buffer with at least p + 1 entries.
 *
 * The Pyccel left/right scratch arguments are thread-local arrays here.
 */
__device__ inline void basis_funs(const double* t, int p, double eta, int span, double* values) {
    double left[MAX_SPLINE_DEGREE], right[MAX_SPLINE_DEGREE];
    values[0] = 1.;
    for (int j = 0; j < p; ++j) {
        left[j] = eta - t[span - j];
        right[j] = t[span + 1 + j] - eta;
        double saved = 0.;
        for (int r = 0; r <= j; ++r) {
            double temp = values[r] / (right[r] + left[j - r]);
            values[r] = saved + right[r] * temp;
            saved = left[j - r] * temp;
        }
        values[j + 1] = saved;
    }
}

/**
 * Evaluate B- and D-splines, as in bsplines_kernels.b_d_splines_slim.
 *
 * @param tn B-spline knot sequence.
 * @param pn B-spline degree, between 1 and MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param bn Output buffer for pn + 1 B-spline values.
 * @param bd Output buffer for pn D-spline values of degree pd = pn - 1.
 *
 * D-splines are the scaled B-splines from the penultimate recursion step.
 * left/right are fixed-size, thread-local scratch arrays.
 */
__device__ inline void b_d_splines_slim(const double* tn, int pn, double eta, int span, double* bn, double* bd) {
    int pd = pn - 1;
    double left[MAX_SPLINE_DEGREE], right[MAX_SPLINE_DEGREE];
    bn[0] = 1.;
    for (int j = 0; j < pn; ++j) {
        left[j] = eta - tn[span - j];
        right[j] = tn[span + 1 + j] - eta;
        double saved = 0.;
        if (j == pn - 1) {
            for (int il = 0; il <= pd; ++il) {
                bd[pd - il] = pn / (tn[span - il + pn] - tn[span - il]) * bn[pd - il];
            }
        }
        for (int r = 0; r <= j; ++r) {
            double temp = bn[r] / (right[r] + left[j - r]);
            bn[r] = saved + right[r] * temp;
            saved = left[j - r] * temp;
        }
        bn[j + 1] = saved;
    }
}

/**
 * Evaluate the pn + 1 non-vanishing B-splines, as in bsplines_kernels.b_splines_slim.
 *
 * @param tn Knot sequence.
 * @param pn B-spline degree, at most MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param values Output buffer with at least pn + 1 entries.
 *
 * Same recursion as basis_funs; the Pyccel left/right arrays are thread-local arrays here.
 */
__device__ inline void b_splines_slim(const double* tn, int pn, double eta, int span, double* values) {
    double left[MAX_SPLINE_DEGREE], right[MAX_SPLINE_DEGREE];
    values[0] = 1.;
    for (int j = 0; j < pn; ++j) {
        left[j] = eta - tn[span - j];
        right[j] = tn[span + 1 + j] - eta;
        double saved = 0.;
        for (int r = 0; r <= j; ++r) {
            double temp = values[r] / (right[r] + left[j - r]);
            values[r] = saved + right[r] * temp;
            saved = left[j - r] * temp;
        }
        values[j + 1] = saved;
    }
}

/**
 * Evaluate the pn + 1 non-vanishing B-splines and their derivatives, as in bsplines_kernels.b_der_splines_slim.
 *
 * @param tn Knot sequence.
 * @param pn B-spline degree, between 1 and MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param bn Output buffer for the pn + 1 B-spline values.
 * @param der Output buffer for the pn + 1 derivatives of the B-splines.
 *
 * The Pyccel scratch arrays left, right, diff and the triangular table values ((pn + 1) x (pn + 1)) are
 * fixed-size, thread-local arrays here.
 */
__device__ inline void b_der_splines_slim(const double* tn, int pn, double eta, int span, double* bn, double* der) {
    double left[MAX_SPLINE_DEGREE], right[MAX_SPLINE_DEGREE], diff[MAX_SPLINE_DEGREE];
    double values[MAX_SPLINE_DEGREE + 1][MAX_SPLINE_DEGREE + 1];
    values[0][0] = 1.;
    for (int j = 0; j < pn; ++j) {
        left[j] = eta - tn[span - j];
        right[j] = tn[span + 1 + j] - eta;
        double saved = 0.;
        for (int r = 0; r <= j; ++r) {
            diff[r] = 1. / (right[r] + left[j - r]);
            double temp = values[j][r] * diff[r];
            values[j + 1][r] = saved + right[r] * temp;
            saved = left[j - r] * temp;
        }
        values[j + 1][j + 1] = saved;
    }

    for (int r = 0; r < pn; ++r) diff[r] = diff[r] * pn;

    // compute derivatives
    // j = 0
    double saved = values[pn - 1][0] * diff[0];
    der[0] = -saved;

    // j = 1, ... , pn - 1
    for (int j = 1; j < pn; ++j) {
        double temp = saved;
        saved = values[pn - 1][j] * diff[j];
        der[j] = temp - saved;
    }

    // j = pn
    for (int j = 0; j <= pn; ++j) bn[j] = values[pn][j];
    der[pn] = saved;
}

/**
 * Scale B-splines to M-splines (D-splines), as in bsplines_kernels.scaling.
 *
 * @param t_d Knot sequence.
 * @param p_d Polynomial degree of the splines.
 * @param span_d Knot span index from find_span.
 * @param values In/out buffer of p_d + 1 spline values; the value of spline i is multiplied by
 *        (p_d + 1) / (t_d[i + p_d + 1] - t_d[i]).
 */
__device__ inline void scaling(const double* t_d, int p_d, int span_d, double* values) {
    for (int il = 0; il <= p_d; ++il) {
        int i = span_d - il;
        values[p_d - il] *= (p_d + 1) / (t_d[i + p_d + 1] - t_d[i]);
    }
}

/**
 * Evaluate the non-vanishing B-splines of all degrees 0, ..., p, as in bsplines_kernels.basis_funs_all.
 *
 * @param t Knot sequence.
 * @param p B-spline degree, at most MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param values Output table with at least p + 1 rows (rows of MAX_SPLINE_DEGREE + 1 entries): row j holds the j + 1
 *        non-vanishing splines of degree j; the rest of the leading (p + 1) x (p + 1) block is set to zero.
 * @param diff Output buffer for the p scaling factors p / (t[...] - t[...]) for M-splines.
 *
 * The Pyccel left/right scratch arguments are thread-local arrays here.
 */
__device__ inline void basis_funs_all(const double* t, int p, double eta, int span,
                                      double (*values)[MAX_SPLINE_DEGREE + 1], double* diff) {
    double left[MAX_SPLINE_DEGREE], right[MAX_SPLINE_DEGREE];
    for (int j = 0; j <= p; ++j) {
        for (int r = 0; r <= p; ++r) values[j][r] = 0.;
    }
    values[0][0] = 1.;
    for (int j = 0; j < p; ++j) {
        left[j] = eta - t[span - j];
        right[j] = t[span + 1 + j] - eta;
        double saved = 0.;
        for (int r = 0; r <= j; ++r) {
            diff[r] = 1. / (right[r] + left[j - r]);
            double temp = values[j][r] * diff[r];
            values[j + 1][r] = saved + right[r] * temp;
            saved = left[j - r] * temp;
        }
        values[j + 1][j + 1] = saved;
    }

    for (int r = 0; r < p; ++r) diff[r] = diff[r] * p;
}

/**
 * Evaluate the non-vanishing B-splines and their first n derivatives, as in bsplines_kernels.basis_funs_all_ders
 * (Algorithm A2.3 of The NURBS Book).
 *
 * @param knots Knot sequence.
 * @param degree B-spline degree, at most MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param n Highest derivative of interest.
 * @param ders Output table with at least n + 1 rows (rows of MAX_SPLINE_DEGREE + 1 entries): ders[i][j] is the i-th
 *        derivative of spline span - degree + j. As in pyccel, rows i > degree (zero derivatives) are not written: the
 *        caller initializes them.
 *
 * The Pyccel left/right scratch arguments and the tables ndu and a are fixed-size, thread-local arrays here.
 */
__device__ inline void basis_funs_all_ders(const double* knots, int degree, double eta, int span, int n,
                                           double (*ders)[MAX_SPLINE_DEGREE + 1]) {
    double left[MAX_SPLINE_DEGREE], right[MAX_SPLINE_DEGREE];
    double ndu[MAX_SPLINE_DEGREE + 1][MAX_SPLINE_DEGREE + 1];
    double a[2][MAX_SPLINE_DEGREE + 1];

    // Number of derivatives that need to be effectively computed
    // Derivatives higher than degree are = 0.
    int ne = n < degree ? n : degree;

    // Compute nonzero basis functions and knot differences for splines up to degree, which are needed to compute
    // derivatives. Store values in 2D temporary array 'ndu' (square matrix).
    ndu[0][0] = 1.;
    for (int j = 0; j < degree; ++j) {
        left[j] = eta - knots[span - j];
        right[j] = knots[span + 1 + j] - eta;
        double saved = 0.;
        for (int r = 0; r <= j; ++r) {
            // compute inverse of knot differences and save them into lower triangular part of ndu
            ndu[j + 1][r] = 1. / (right[r] + left[j - r]);
            // compute basis functions and save them into upper triangular part of ndu
            double temp = ndu[r][j] * ndu[j + 1][r];
            ndu[r][j + 1] = saved + right[r] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j + 1][j + 1] = saved;
    }

    // Compute derivatives in 2D output array 'ders'
    for (int j = 0; j <= degree; ++j) ders[0][j] = ndu[j][degree];
    for (int r = 0; r <= degree; ++r) {
        int s1 = 0;
        int s2 = 1;
        a[0][0] = 1.;
        for (int k = 1; k <= ne; ++k) {
            double d = 0.;
            int rk = r - k;
            int pk = degree - k;
            if (r >= k) {
                a[s2][0] = a[s1][0] * ndu[pk + 1][rk];
                d = a[s2][0] * ndu[rk][pk];
            }
            int j1 = rk > -1 ? 1 : -rk;
            int j2 = r - 1 <= pk ? k - 1 : degree - r;
            for (int l = j1; l <= j2; ++l) a[s2][l] = (a[s1][l] - a[s1][l - 1]) * ndu[pk + 1][rk + l];
            for (int l = 0; l < j2 + 1 - j1; ++l) d += a[s2][j1 + l] * ndu[rk + j1 + l][pk];
            if (r <= pk) {
                a[s2][k] = -a[s1][k - 1] * ndu[pk + 1][r];
                d += a[s2][k] * ndu[r][pk];
            }
            ders[k][r] = d;
            int j = s1;
            s1 = s2;
            s2 = j;
        }
    }

    // Multiply derivatives by correct factors
    int r = degree;
    for (int k = 1; k <= ne; ++k) {
        for (int j = 0; j <= degree; ++j) ders[k][j] = ders[k][j] * r;
        r = r * (degree - k);
    }
}

/**
 * Evaluate the pn non-vanishing D-splines, as in bsplines_kernels.d_splines_slim.
 *
 * @param tn Knot sequence of the B-splines.
 * @param pn B-spline degree, between 1 and MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param values Output buffer for the pn D-spline values of degree pd = pn - 1. Pyccel also zeroes any further
 *        entries of values; here only these pn entries are written.
 *
 * The Pyccel scratch arrays left, right and b_values are fixed-size, thread-local arrays here.
 */
__device__ inline void d_splines_slim(const double* tn, int pn, double eta, int span, double* values) {
    // compute D-spline degree
    int pd = pn - 1;

    // compute B-splines up to degree pn - 1
    double left[MAX_SPLINE_DEGREE], right[MAX_SPLINE_DEGREE], b_values[MAX_SPLINE_DEGREE];
    b_values[0] = 1.;
    for (int j = 0; j < pd; ++j) {
        left[j] = eta - tn[span - j];
        right[j] = tn[span + 1 + j] - eta;
        double saved = 0.;
        for (int r = 0; r <= j; ++r) {
            double temp = b_values[r] / (right[r] + left[j - r]);
            b_values[r] = saved + right[r] * temp;
            saved = left[j - r] * temp;
        }
        b_values[j + 1] = saved;
    }

    // compute D-splines values by scaling
    for (int il = 0; il <= pd; ++il) {
        values[pd - il] = pn / (tn[span - il + pn] - tn[span - il]) * b_values[pd - il];
    }
}

/**
 * Evaluate the non-vanishing B-splines of all degrees 0, ..., p and the derivatives of those of degree p, as in
 * bsplines_kernels.basis_funs_and_der.
 *
 * @param t Knot sequence.
 * @param p B-spline degree, between 1 and MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param values Output table as in basis_funs_all: values[p] are the p + 1 B-splines of degree p.
 * @param diff Output buffer for the p scaling factors for M-splines.
 * @param der Output buffer for the p + 1 derivatives of the B-splines of degree p.
 *
 * The first part of the pyccel function is the body of basis_funs_all, which is called here.
 */
__device__ inline void basis_funs_and_der(const double* t, int p, double eta, int span,
                                          double (*values)[MAX_SPLINE_DEGREE + 1], double* diff, double* der) {
    basis_funs_all(t, p, eta, span, values, diff);

    // compute derivatives
    // j = 0
    double saved = values[p - 1][0] * diff[0];
    der[0] = -saved;

    // j = 1, ... , p - 1
    for (int j = 1; j < p; ++j) {
        double temp = saved;
        saved = values[p - 1][j] * diff[j];
        der[j] = temp - saved;
    }

    // j = p
    der[p] = saved;
}

/**
 * Evaluate the derivatives of the p + 1 non-vanishing B-splines, as in bsplines_kernels.basis_funs_1st_der.
 *
 * @param t Knot sequence.
 * @param p B-spline degree, between 1 and MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param values Output buffer for the p + 1 derivatives.
 *
 * The Pyccel left/right scratch arguments live in basis_funs; values_b is a fixed-size, thread-local array here.
 */
__device__ inline void basis_funs_1st_der(const double* t, int p, double eta, int span, double* values) {
    // Compute nonzero basis functions and knot differences for splines up to degree p - 1
    double values_b[MAX_SPLINE_DEGREE + 1];
    basis_funs(t, p - 1, eta, span, values_b);

    // Compute derivatives at eta using formula based on difference of splines of degree p - 1
    // j = 0
    double saved = p * values_b[0] / (t[span + 1] - t[span + 1 - p]);
    values[0] = -saved;

    // j = 1, ... , p - 1
    for (int j = 1; j < p; ++j) {
        double temp = saved;
        saved = p * values_b[j] / (t[span + j + 1] - t[span + j + 1 - p]);
        values[j] = temp - saved;
    }

    // j = degree
    values[p] = saved;
}

/**
 * Evaluate the derivatives of the p + 1 non-vanishing B-splines, as in bsplines_kernels.b_spl_1st_der_slim.
 *
 * @param t Knot sequence.
 * @param p B-spline degree, between 1 and MAX_SPLINE_DEGREE.
 * @param eta Evaluation point.
 * @param span Knot span index from find_span.
 * @param values Output buffer for the p + 1 derivatives.
 *
 * Without the left/right arguments, the pyccel function is the same as basis_funs_1st_der, which is called here.
 */
__device__ inline void b_spl_1st_der_slim(const double* t, int p, double eta, int span, double* values) {
    basis_funs_1st_der(t, p, eta, span, values);
}

/**
 * Evaluate a hat function (B-spline of degree 0, 1 or 2) on a uniform mesh, as in bsplines_kernels.piecewise.
 *
 * @param p Degree of the hat function.
 * @param delta Cell size of the uniform mesh.
 * @param eta Distance of the evaluation point from the centre of the support.
 * @return The value S(eta / delta) of the hat function, zero outside the support; -1 for an unsupported degree p > 2.
 */
__device__ inline double piecewise(int p, double delta, double eta) {
    if (fabs(eta) > delta * (p + 1) * 0.5) return 0.;
    if (p == 0) return 1.;
    if (p == 1) return 1 - fabs(eta / delta);
    if (p == 2) {
        double temp = eta / delta + 1.5;
        if (eta >= 0.5 * delta) return 0.5 * ((3 - temp) * (3 - temp));
        if (eta < -0.5 * delta) return 0.5 * (temp * temp);
        return 0.5 * (-3. + 6. * temp - 2 * (temp * temp));
    }
    return -1.;
}

/**
 * Evaluate the derivative of a hat function (B-spline of degree 0, 1 or 2) on a uniform mesh, as in
 * bsplines_kernels.piecewise_der.
 *
 * @param p Degree of the hat function.
 * @param delta Cell size of the uniform mesh.
 * @param eta Distance of the evaluation point from the centre of the support.
 * @return The value S'(eta / delta) / delta, zero outside the support; -1 for an unsupported degree p > 2.
 */
__device__ inline double piecewise_der(int p, double delta, double eta) {
    if (fabs(eta) > delta * (p + 1) * 0.5) return 0.;
    if (p == 0) return 0.;
    if (p == 1) return eta < 0 ? 1 / delta : -1 / delta;
    if (p == 2) {
        double temp = eta / delta + 1.5;
        if (eta >= 0.5 * delta) return -(3 - temp) / delta;
        if (eta < -0.5 * delta) return temp / delta;
        return 0.5 * (6. - 4. * temp) / delta;
    }
    return -1.;
}

/**
 * Evaluate a hat function (B-spline) by its recursive convolution definition, as in bsplines_kernels.convolution.
 *
 * @param p Degree of the hat function, at most MAX_SPLINE_DEGREE.
 * @param grids The p + 2 (uniform) grid points that define the B-spline.
 * @param eta Evaluation point.
 * @return result, the value of the hat function at eta, zero outside [grids[0], grids[p + 1]).
 *
 * The Pyccel scratch arrays value_stored, value_temp and w are fixed-size, thread-local arrays here.
 */
__device__ inline double convolution(int p, const double* grids, double eta) {
    if (!(eta < grids[p + 1] && eta >= grids[0])) return 0.;

    double value_stored[MAX_SPLINE_DEGREE + 1] = {}, value_temp[MAX_SPLINE_DEGREE + 1] = {},
           w[MAX_SPLINE_DEGREE + 1] = {};
    // 0 degree B-spline evaluation
    // index of the cell where eta is located
    int ie = (int)((eta - grids[0]) / (grids[1] - grids[0]));
    // value (is 1) in this cell
    value_stored[ie] = 1.;

    for (int loop = 0; loop < p; ++loop) {
        for (int ii = 0; ii < p - loop + 1; ++ii) {
            w[ii] = (eta - grids[ii]) / (grids[ii + loop + 1] - grids[ii]);
        }
        for (int ii = 0; ii < p - loop; ++ii) {
            value_temp[ii] = w[ii] * value_stored[ii] + (1 - w[ii + 1]) * value_stored[ii + 1];
        }
        for (int ii = 0; ii <= p; ++ii) value_stored[ii] = value_temp[ii];
    }

    double result = value_stored[0];
    return result;
}

/**
 * Evaluate the derivative of a hat function (B-spline) by its recursive convolution definition, as in
 * bsplines_kernels.convolution_der.
 *
 * @param p Degree of the hat function, between 1 and MAX_SPLINE_DEGREE.
 * @param grids The p + 2 (uniform) grid points that define the B-spline.
 * @param eta Evaluation point.
 * @return result, the derivative of the hat function at eta, zero outside [grids[0], grids[p + 1]).
 *
 * The Pyccel scratch arrays value_stored, value_temp and w are fixed-size, thread-local arrays here.
 */
__device__ inline double convolution_der(int p, const double* grids, double eta) {
    if (!(eta < grids[p + 1] && eta >= grids[0])) return 0.;

    double value_stored[MAX_SPLINE_DEGREE + 1] = {}, value_temp[MAX_SPLINE_DEGREE + 1] = {},
           w[MAX_SPLINE_DEGREE + 1] = {};
    // 0 degree B-spline evaluation
    // index of the cell where eta is located
    int ie = (int)((eta - grids[0]) / (grids[1] - grids[0]));
    // value (is 1) in this cell
    value_stored[ie] = 1.;

    for (int loop = 1; loop < p; ++loop) {
        for (int ii = 0; ii < p - loop + 2; ++ii) {
            w[ii] = (eta - grids[ii]) / (grids[ii + loop] - grids[ii]);
        }
        for (int ii = 0; ii < p - loop + 1; ++ii) {
            value_temp[ii] = w[ii] * value_stored[ii] + (1 - w[ii + 1]) * value_stored[ii + 1];
        }
        for (int ii = 0; ii <= p; ++ii) value_stored[ii] = value_temp[ii];
    }

    double result = p / (grids[p] - grids[0]) * value_stored[0] - p / (grids[p + 1] - grids[1]) * value_stored[1];
    return result;
}
}  // namespace struphy_cuda::bsplines_kernels
