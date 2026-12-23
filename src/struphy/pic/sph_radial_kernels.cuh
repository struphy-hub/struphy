#pragma once
/** Device versions of the radial SPH smoothing kernels in struphy.pic.sph_radial_kernels. */
namespace struphy_cuda::sph_radial_kernels {
/**
 * Normalization constant of the kernel shape for support radius 1, as in sph_radial_kernels.sigma.
 *
 * @param kernel Kernel id (1: gaussian, 2: wendland_c2, 3: cubic_spline).
 * @param dim Dimension of the physical space (1, 2 or 3).
 * @return out, such that out * shape(|x|) integrates to 1 over the unit ball; 0 for an unknown kernel.
 */
__device__ inline double sigma(int kernel, int dim) {
    double out = 0.0;
    if (kernel == 1) {
        if (dim == 1) {
            out = 1.6926061411541502;  // 3 / (sqrt(pi) erf(3))
        } else if (dim == 2) {
            out = 2.865142562336415;  // 9 / (pi (1 - exp(-9)))
        } else {
            out = 4.850986001888355;  // 1 / (4 pi (sqrt(pi) erf(3) / 108 - exp(-9) / 18))
        }
    } else if (kernel == 2) {
        if (dim == 1) {
            out = 1.25;  // 5 / 4
        } else if (dim == 2) {
            out = 2.228169203286535;  // 7 / pi
        } else {
            out = 3.342253804929802;  // 21 / (2 pi)
        }
    } else if (kernel == 3) {
        if (dim == 1) {
            out = 1.3333333333333333;  // 4 / 3
        } else if (dim == 2) {
            out = 1.818913635335947;  // 40 / (7 pi)
        } else {
            out = 2.546479089470326;  // 8 / pi
        }
    }
    return out;
}

/**
 * Kernel shape w(q), as in sph_radial_kernels.shape.
 *
 * @param kernel Kernel id (1: gaussian, 2: wendland_c2, 3: cubic_spline).
 * @param dim Dimension of the physical space (1, 2 or 3).
 * @param q Normalized distance r / h >= 0.
 * @return out, w(q); 0 for q > 1.
 */
__device__ inline double shape(int kernel, int dim, double q) {
    double out = 0.0;
    if (q > 1.0) return out;
    double s = 1.0 - q;  // CUDA-only: the powers of 1 - q are written as products
    if (kernel == 1) {
        out = exp(-9.0 * q * q);
    } else if (kernel == 2) {
        if (dim == 1) {
            out = s * s * s * (1.0 + 3.0 * q);
        } else {
            out = s * s * s * s * (1.0 + 4.0 * q);
        }
    } else if (kernel == 3) {
        if (q <= 0.5) {
            out = 1.0 - 6.0 * q * q + 6.0 * q * q * q;
        } else {
            out = 2.0 * (s * s * s);
        }
    }
    return out;
}

/**
 * Derivative w'(q) of the kernel shape, as in sph_radial_kernels.dshape.
 *
 * @param kernel Kernel id (1: gaussian, 2: wendland_c2, 3: cubic_spline).
 * @param dim Dimension of the physical space (1, 2 or 3).
 * @param q Normalized distance r / h >= 0.
 * @return out, w'(q); 0 for q > 1.
 */
__device__ inline double dshape(int kernel, int dim, double q) {
    double out = 0.0;
    if (q > 1.0) return out;
    double s = 1.0 - q;  // CUDA-only: the powers of 1 - q are written as products
    if (kernel == 1) {
        out = -18.0 * q * exp(-9.0 * q * q);
    } else if (kernel == 2) {
        if (dim == 1) {
            out = -12.0 * q * (s * s);
        } else {
            out = -20.0 * q * (s * s * s);
        }
    } else if (kernel == 3) {
        if (q <= 0.5) {
            out = -12.0 * q + 18.0 * q * q;
        } else {
            out = -6.0 * (s * s);
        }
    }
    return out;
}

/**
 * Integer power of the kernel width, h**n in pyccel.
 *
 * @param h Kernel width.
 * @param n Exponent (>= 0).
 * @return out, the power.
 */
__device__ inline double power(double h, int n) {
    double out = 1.0;
    for (int i = 0; i < n; ++i) out *= h;
    return out;
}

/**
 * Kernel value W_h(r) = sigma w(r / h) / h^dim, as in sph_radial_kernels.kernel_value.
 *
 * @param kernel Kernel id (1: gaussian, 2: wendland_c2, 3: cubic_spline).
 * @param dim Dimension of the physical space (1, 2 or 3).
 * @param r Physical distance >= 0.
 * @param h Kernel width (support radius) in physical units.
 * @return The kernel value.
 */
__device__ inline double kernel_value(int kernel, int dim, double r, double h) {
    double q = r / h;
    if (q > 1.0) return 0.0;
    return sigma(kernel, dim) / power(h, dim) * shape(kernel, dim, q);
}

/**
 * Radial derivative of the kernel, sigma w'(r / h) / h^(dim + 1), as in sph_radial_kernels.kernel_dr.
 *
 * @param kernel Kernel id (1: gaussian, 2: wendland_c2, 3: cubic_spline).
 * @param dim Dimension of the physical space (1, 2 or 3).
 * @param r Physical distance >= 0.
 * @param h Kernel width (support radius) in physical units.
 * @return The derivative with respect to r.
 */
__device__ inline double kernel_dr(int kernel, int dim, double r, double h) {
    double q = r / h;
    if (q > 1.0) return 0.0;
    return sigma(kernel, dim) / power(h, dim + 1) * dshape(kernel, dim, q);
}
}  // namespace struphy_cuda::sph_radial_kernels
