#pragma once
#include "struphy/geometry/domains/constants_cuda.cuh"
/**
 * Device versions of the SPH smoothing kernels in struphy.pic.sph_smoothing_kernels: the uni-variate kernels, their
 * tensor products and gradients, the isotropic linear kernel and the selector smoothing_kernel. Same arithmetic as
 * pyccel; `x**2` and `h**3` are written as products.
 *
 * Every 1d, 2d and 3d kernel takes the distances r1, r2, r3 and the kernel widths h1, h2, h3 in all three directions,
 * also where it does not use them all.
 */
namespace struphy_cuda::sph_smoothing_kernels {
// ------------------------------------------- uni-variate kernels for tensor products
/**
 * Uni-variate kernel pi/4/h cos(x/h pi/2) if |x/h| <= 1, 0 else, as in sph_smoothing_kernels.trigonometric_uni.
 *
 * @param x Distance.
 * @param h Kernel width.
 */
__device__ inline double trigonometric_uni(double x, double h) {
    if (fabs(x / h) <= 1.0) return 0.785398163397448 / h * cos(x / h * pi / 2.0);
    return 0.0;
}

/**
 * Derivative of trigonometric_uni with respect to x, as in sph_smoothing_kernels.grad_trigonometric_uni.
 *
 * @param x Distance.
 * @param h Kernel width.
 */
__device__ inline double grad_trigonometric_uni(double x, double h) {
    if (fabs(x / h) <= 1.0) return -(1.2337005501361697 / (h * h)) * sin(x / h * pi / 2.0);
    return 0.0;
}

/**
 * Uni-variate kernel 1/(sqrt(pi) h/3) exp(-x^2/(h/3)^2) if |x/h| <= 1, 0 else, as in
 * sph_smoothing_kernels.gaussian_uni.
 *
 * @param x Distance.
 * @param h Kernel width.
 */
__device__ inline double gaussian_uni(double x, double h) {
    if (fabs(x / h) <= 1.0) return 1.0 / (sqrt(pi) * h / 3.0) * exp(-(x * x) / ((h / 3.0) * (h / 3.0)));
    return 0.0;
}

/**
 * Derivative of gaussian_uni with respect to x, as in sph_smoothing_kernels.grad_gaussian_uni.
 *
 * @param x Distance.
 * @param h Kernel width.
 */
__device__ inline double grad_gaussian_uni(double x, double h) {
    if (fabs(x / h) <= 1.0) return -54.0 * x / (h * h * h * sqrt(pi)) * exp(-(x * x) / ((h / 3.0) * (h / 3.0)));
    return 0.0;
}

/**
 * Uni-variate kernel (1 - |x/h|)/h if |x/h| <= 1, 0 else, as in sph_smoothing_kernels.linear_uni.
 *
 * @param x Distance.
 * @param h Kernel width.
 */
__device__ inline double linear_uni(double x, double h) {
    if (fabs(x / h) <= 1.0) return (1.0 - fabs(x / h)) / h;
    return 0.0;
}

/**
 * Derivative of linear_uni with respect to x, as in sph_smoothing_kernels.grad_linear_uni; 0 at the kink x = 0 (the
 * symmetric value, no self-force).
 *
 * @param x Distance.
 * @param h Kernel width.
 */
__device__ inline double grad_linear_uni(double x, double h) {
    if (fabs(x / h) <= 1.0) {
        if (x > 0.0) return -(1.0 / (h * h));
        if (x < 0.0) return 1.0 / (h * h);
        return 0.0;
    }
    return 0.0;
}

// ------------------------------------------- 1d kernels
/**
 * trigonometric_uni in direction 1, as in sph_smoothing_kernels.trigonometric_1d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double trigonometric_1d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = trigonometric_uni(r1, h1);
    return s1;
}

/**
 * Component 1 of the gradient of trigonometric_1d, as in sph_smoothing_kernels.grad_trigonometric_1d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_trigonometric_1d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_trigonometric_uni(r1, h1);
    return ds1;
}

/**
 * gaussian_uni in direction 1, as in sph_smoothing_kernels.gaussian_1d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double gaussian_1d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = gaussian_uni(r1, h1);
    return s1;
}

/**
 * Component 1 of the gradient of gaussian_1d, as in sph_smoothing_kernels.grad_gaussian_1d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_gaussian_1d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_gaussian_uni(r1, h1);
    return ds1;
}

/**
 * linear_uni in direction 1, as in sph_smoothing_kernels.linear_1d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double linear_1d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = linear_uni(r1, h1);
    return s1;
}

/**
 * Component 1 of the gradient of linear_1d, as in sph_smoothing_kernels.grad_linear_1d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_1d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_linear_uni(r1, h1);
    return ds1;
}

// ------------------------------------------- 2d kernels
/**
 * Tensor product of trigonometric_uni in directions 1 and 2, as in sph_smoothing_kernels.trigonometric_2d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double trigonometric_2d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = trigonometric_uni(r1, h1);
    double s2 = trigonometric_uni(r2, h2);
    return s1 * s2;
}

/**
 * Component 1 of the gradient of trigonometric_2d, as in sph_smoothing_kernels.grad_trigonometric_2d_1.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_trigonometric_2d_1(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_trigonometric_uni(r1, h1);
    double s2 = trigonometric_uni(r2, h2);
    return ds1 * s2;
}

/**
 * Component 2 of the gradient of trigonometric_2d, as in sph_smoothing_kernels.grad_trigonometric_2d_2.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_trigonometric_2d_2(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = trigonometric_uni(r1, h1);
    double ds2 = grad_trigonometric_uni(r2, h2);
    return s1 * ds2;
}

/**
 * Tensor product of gaussian_uni in directions 1 and 2, as in sph_smoothing_kernels.gaussian_2d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double gaussian_2d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = gaussian_uni(r1, h1);
    double s2 = gaussian_uni(r2, h2);
    return s1 * s2;
}

/**
 * Component 1 of the gradient of gaussian_2d, as in sph_smoothing_kernels.grad_gaussian_2d_1.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_gaussian_2d_1(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_gaussian_uni(r1, h1);
    double s2 = gaussian_uni(r2, h2);
    return ds1 * s2;
}

/**
 * Component 2 of the gradient of gaussian_2d, as in sph_smoothing_kernels.grad_gaussian_2d_2.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_gaussian_2d_2(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = gaussian_uni(r1, h1);
    double ds2 = grad_gaussian_uni(r2, h2);
    return s1 * ds2;
}

/**
 * Tensor product of linear_uni in directions 1 and 2, as in sph_smoothing_kernels.linear_2d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double linear_2d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = linear_uni(r1, h1);
    double s2 = linear_uni(r2, h2);
    return s1 * s2;
}

/**
 * Component 1 of the gradient of linear_2d, as in sph_smoothing_kernels.grad_linear_2d_1.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_2d_1(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_linear_uni(r1, h1);
    double s2 = linear_uni(r2, h2);
    return ds1 * s2;
}

/**
 * Component 2 of the gradient of linear_2d, as in sph_smoothing_kernels.grad_linear_2d_2.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_2d_2(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = linear_uni(r1, h1);
    double ds2 = grad_linear_uni(r2, h2);
    return s1 * ds2;
}

// ------------------------------------------- 3d kernels
/**
 * Tensor product of trigonometric_uni in directions 1, 2 and 3, as in sph_smoothing_kernels.trigonometric_3d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double trigonometric_3d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = trigonometric_uni(r1, h1);
    double s2 = trigonometric_uni(r2, h2);
    double s3 = trigonometric_uni(r3, h3);
    return s1 * s2 * s3;
}

/**
 * Component 1 of the gradient of trigonometric_3d, as in sph_smoothing_kernels.grad_trigonometric_3d_1.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_trigonometric_3d_1(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_trigonometric_uni(r1, h1);
    double s2 = trigonometric_uni(r2, h2);
    double s3 = trigonometric_uni(r3, h3);
    return ds1 * s2 * s3;
}

/**
 * Component 2 of the gradient of trigonometric_3d, as in sph_smoothing_kernels.grad_trigonometric_3d_2.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_trigonometric_3d_2(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = trigonometric_uni(r1, h1);
    double ds2 = grad_trigonometric_uni(r2, h2);
    double s3 = trigonometric_uni(r3, h3);
    return s1 * ds2 * s3;
}

/**
 * Component 3 of the gradient of trigonometric_3d, as in sph_smoothing_kernels.grad_trigonometric_3d_3.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_trigonometric_3d_3(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = trigonometric_uni(r1, h1);
    double s2 = trigonometric_uni(r2, h2);
    double ds3 = grad_trigonometric_uni(r3, h3);
    return s1 * s2 * ds3;
}

/**
 * Tensor product of gaussian_uni in directions 1, 2 and 3, as in sph_smoothing_kernels.gaussian_3d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double gaussian_3d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = gaussian_uni(r1, h1);
    double s2 = gaussian_uni(r2, h2);
    double s3 = gaussian_uni(r3, h3);
    return s1 * s2 * s3;
}

/**
 * Component 1 of the gradient of gaussian_3d, as in sph_smoothing_kernels.grad_gaussian_3d_1.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_gaussian_3d_1(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_gaussian_uni(r1, h1);
    double s2 = gaussian_uni(r2, h2);
    double s3 = gaussian_uni(r3, h3);
    return ds1 * s2 * s3;
}

/**
 * Component 2 of the gradient of gaussian_3d, as in sph_smoothing_kernels.grad_gaussian_3d_2.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_gaussian_3d_2(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = gaussian_uni(r1, h1);
    double ds2 = grad_gaussian_uni(r2, h2);
    double s3 = gaussian_uni(r3, h3);
    return s1 * ds2 * s3;
}

/**
 * Component 3 of the gradient of gaussian_3d, as in sph_smoothing_kernels.grad_gaussian_3d_3.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_gaussian_3d_3(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = gaussian_uni(r1, h1);
    double s2 = gaussian_uni(r2, h2);
    double ds3 = grad_gaussian_uni(r3, h3);
    return s1 * s2 * ds3;
}

/**
 * Isotropic kernel (1 - r/h) / (pi h^3 / 3) if r/h <= 1, 0 else, with r = |(r1, r2, r3)| and h = h1, as in
 * sph_smoothing_kernels.linear_isotropic_3d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double linear_isotropic_3d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double r = sqrt(r1 * r1 + r2 * r2 + r3 * r3);
    double h = h1;
    if (r / h > 1.0) return 0.0;
    return (1.0 - r / h) / (1.0471975512 * (h * h * h));
}

/**
 * Component 1 of the gradient of linear_isotropic_3d, as in sph_smoothing_kernels.grad_linear_isotropic_3d_1; 0 at the
 * cusp r = 0 (the symmetric value, no self-force).
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_isotropic_3d_1(double r1, double r2, double r3, double h1, double h2, double h3) {
    double r = sqrt(r1 * r1 + r2 * r2 + r3 * r3);
    double h = h1;
    if (r / h > 1.0) return 0.0;
    if (r == 0.0) return 0.0;
    return -r1 / (r * h) / (1.0471975512 * (h * h * h));
}

/**
 * Component 2 of the gradient of linear_isotropic_3d, as in sph_smoothing_kernels.grad_linear_isotropic_3d_2; 0 at the
 * cusp r = 0 (the symmetric value, no self-force).
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_isotropic_3d_2(double r1, double r2, double r3, double h1, double h2, double h3) {
    double r = sqrt(r1 * r1 + r2 * r2 + r3 * r3);
    double h = h1;
    if (r / h > 1.0) return 0.0;
    if (r == 0.0) return 0.0;
    return -r2 / (r * h) / (1.0471975512 * (h * h * h));
}

/**
 * Component 3 of the gradient of linear_isotropic_3d, as in sph_smoothing_kernels.grad_linear_isotropic_3d_3; 0 at the
 * cusp r = 0 (the symmetric value, no self-force).
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_isotropic_3d_3(double r1, double r2, double r3, double h1, double h2, double h3) {
    double r = sqrt(r1 * r1 + r2 * r2 + r3 * r3);
    double h = h1;
    if (r / h > 1.0) return 0.0;
    if (r == 0.0) return 0.0;
    return -r3 / (r * h) / (1.0471975512 * (h * h * h));
}

/**
 * Tensor product of linear_uni in directions 1, 2 and 3, as in sph_smoothing_kernels.linear_3d.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double linear_3d(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = linear_uni(r1, h1);
    double s2 = linear_uni(r2, h2);
    double s3 = linear_uni(r3, h3);
    return s1 * s2 * s3;
}

/**
 * Component 1 of the gradient of linear_3d, as in sph_smoothing_kernels.grad_linear_3d_1.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_3d_1(double r1, double r2, double r3, double h1, double h2, double h3) {
    double ds1 = grad_linear_uni(r1, h1);
    double s2 = linear_uni(r2, h2);
    double s3 = linear_uni(r3, h3);
    return ds1 * s2 * s3;
}

/**
 * Component 2 of the gradient of linear_3d, as in sph_smoothing_kernels.grad_linear_3d_2.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_3d_2(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = linear_uni(r1, h1);
    double ds2 = grad_linear_uni(r2, h2);
    double s3 = linear_uni(r3, h3);
    return s1 * ds2 * s3;
}

/**
 * Component 3 of the gradient of linear_3d, as in sph_smoothing_kernels.grad_linear_3d_3.
 *
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 */
__device__ inline double grad_linear_3d_3(double r1, double r2, double r3, double h1, double h2, double h3) {
    double s1 = linear_uni(r1, h1);
    double s2 = linear_uni(r2, h2);
    double ds3 = grad_linear_uni(r3, h3);
    return s1 * s2 * ds3;
}

// ------------------------------------------- selector
/**
 * Evaluate the smoothing kernel with number kernel_type, as in sph_smoothing_kernels.smoothing_kernel.
 *
 * If a kernel has the number n (the last digit is 0), component i of its gradient has the number n + i; the components
 * in directions a 1d or 2d kernel does not depend on are 0.
 *
 * @param kernel_type Number of the kernel, see Particles.ker_dct.
 * @param r1, r2, r3 Distance in each direction.
 * @param h1, h2, h3 Kernel width in each direction.
 * @return The value; 0 for an unknown number (undefined in pyccel).
 */
__device__ inline double smoothing_kernel(int kernel_type, double r1, double r2, double r3, double h1, double h2,
                                          double h3) {
    switch (kernel_type) {
        // 1d kernels
        case 100:
            return trigonometric_1d(r1, r2, r3, h1, h2, h3);
        case 101:
            return grad_trigonometric_1d(r1, r2, r3, h1, h2, h3);
        case 102:
            return 0.0;
        case 103:
            return 0.0;
        case 110:
            return gaussian_1d(r1, r2, r3, h1, h2, h3);
        case 111:
            return grad_gaussian_1d(r1, r2, r3, h1, h2, h3);
        case 112:
            return 0.0;
        case 113:
            return 0.0;
        case 120:
            return linear_1d(r1, r2, r3, h1, h2, h3);
        case 121:
            return grad_linear_1d(r1, r2, r3, h1, h2, h3);
        case 122:
            return 0.0;
        case 123:
            return 0.0;
        // 2d kernels
        case 340:
            return trigonometric_2d(r1, r2, r3, h1, h2, h3);
        case 341:
            return grad_trigonometric_2d_1(r1, r2, r3, h1, h2, h3);
        case 342:
            return grad_trigonometric_2d_2(r1, r2, r3, h1, h2, h3);
        case 343:
            return 0.0;
        case 350:
            return gaussian_2d(r1, r2, r3, h1, h2, h3);
        case 351:
            return grad_gaussian_2d_1(r1, r2, r3, h1, h2, h3);
        case 352:
            return grad_gaussian_2d_2(r1, r2, r3, h1, h2, h3);
        case 353:
            return 0.0;
        case 360:
            return linear_2d(r1, r2, r3, h1, h2, h3);
        case 361:
            return grad_linear_2d_1(r1, r2, r3, h1, h2, h3);
        case 362:
            return grad_linear_2d_2(r1, r2, r3, h1, h2, h3);
        case 363:
            return 0.0;
        // 3d kernels
        case 670:
            return trigonometric_3d(r1, r2, r3, h1, h2, h3);
        case 671:
            return grad_trigonometric_3d_1(r1, r2, r3, h1, h2, h3);
        case 672:
            return grad_trigonometric_3d_2(r1, r2, r3, h1, h2, h3);
        case 673:
            return grad_trigonometric_3d_3(r1, r2, r3, h1, h2, h3);
        case 680:
            return gaussian_3d(r1, r2, r3, h1, h2, h3);
        case 681:
            return grad_gaussian_3d_1(r1, r2, r3, h1, h2, h3);
        case 682:
            return grad_gaussian_3d_2(r1, r2, r3, h1, h2, h3);
        case 683:
            return grad_gaussian_3d_3(r1, r2, r3, h1, h2, h3);
        case 690:
            return linear_isotropic_3d(r1, r2, r3, h1, h2, h3);
        case 691:
            return grad_linear_isotropic_3d_1(r1, r2, r3, h1, h2, h3);
        case 692:
            return grad_linear_isotropic_3d_2(r1, r2, r3, h1, h2, h3);
        case 693:
            return grad_linear_isotropic_3d_3(r1, r2, r3, h1, h2, h3);
        case 700:
            return linear_3d(r1, r2, r3, h1, h2, h3);
        case 701:
            return grad_linear_3d_1(r1, r2, r3, h1, h2, h3);
        case 702:
            return grad_linear_3d_2(r1, r2, r3, h1, h2, h3);
        case 703:
            return grad_linear_3d_3(r1, r2, r3, h1, h2, h3);
        default:
            return 0.0;
    }
}
}  // namespace struphy_cuda::sph_smoothing_kernels
