#pragma once

// C++17 AVX2+FMA backport of the 2-accumulator f64x4 `rajaperf_stream_dot_f64`
// kernel from `rattle_opt/src/lib.rt`.
//
// NOTE: Rattle formal proofs (totalness, bounds safety, and arithmetic
// specifications) cover ONLY `rattle_opt/src/lib.rt`, NOT this C++ backport.

#include <cmath>
#include <cstddef>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace rajaperf_backport {

inline double stream_dot_f64_avx2(const double* a, const double* b, std::size_t n) {
#if defined(__AVX2__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();

    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d va0 = _mm256_loadu_pd(a + i);
        __m256d vb0 = _mm256_loadu_pd(b + i);
        __m256d va1 = _mm256_loadu_pd(a + i + 4);
        __m256d vb1 = _mm256_loadu_pd(b + i + 4);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_pd(va0, vb0, acc0);
        acc1 = _mm256_fmadd_pd(va1, vb1, acc1);
#else
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(va0, vb0));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(va1, vb1));
#endif
    }

    __m256d acc = _mm256_add_pd(acc0, acc1);

    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
#if defined(__FMA__)
        acc = _mm256_fmadd_pd(va, vb, acc);
#else
        acc = _mm256_add_pd(acc, _mm256_mul_pd(va, vb));
#endif
    }

    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, acc);
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);

    for (; i < n; ++i) {
        sum = std::fma(a[i], b[i], sum);
    }
    return sum;
#else
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum = std::fma(a[i], b[i], sum);
    }
    return sum;
#endif
}

}  // namespace rajaperf_backport
