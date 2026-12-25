#include "rajaperf_dot_backport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <vector>

__attribute__((noinline))
static double cpp_scalar_dot(const double* a, const double* b, std::size_t n) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__attribute__((noinline))
static double cpp_avx2_backport_dot(const double* a, const double* b, std::size_t n) {
    return rajaperf_backport::stream_dot_f64_avx2(a, b, n);
}

template <typename Fn>
static double benchmark_median_ns_per_elem(Fn&& fn, std::size_t n, int warmup, int samples, int iters_per_sample) {
    volatile double sink = 0.0;
    for (int i = 0; i < warmup; ++i) {
        sink = fn();
    }

    std::vector<double> ns_per_elem(samples);
    for (int s = 0; s < samples; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        double acc = 0.0;
        for (int it = 0; it < iters_per_sample; ++it) {
            asm volatile("" : : : "memory");
            acc += fn();
        }
        auto t1 = std::chrono::steady_clock::now();
        sink = acc;
        double elapsed_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        ns_per_elem[s] = elapsed_ns / (static_cast<double>(iters_per_sample) * static_cast<double>(n));
    }
    (void)sink;

    std::sort(ns_per_elem.begin(), ns_per_elem.end());
    return ns_per_elem[samples / 2];
}

int main() {
    // Smoke tests across tail/unroll boundaries (0, 1, 3, 4, 7, 8, 13, 20).
    const double sa[20] = {
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
        11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0,
    };
    const double sb[20] = {
        20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 11.0,
        10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
    };
    for (std::size_t len : {0ul, 1ul, 3ul, 4ul, 7ul, 8ul, 13ul, 20ul}) {
        double ref = cpp_scalar_dot(sa, sb, len);
        double got = cpp_avx2_backport_dot(sa, sb, len);
        if (ref != got) {
            std::fprintf(stderr, "Smoke test failed for len=%zu: ref=%.17g got=%.17g\n", len, ref, got);
            return 1;
        }
    }

    // IEEE-754 edge-case tests: ±0.0, ±Inf, NaN across vector and scalar tail lanes.
    {
        const double pos_zero = +0.0;
        const double neg_zero = -0.0;
        const double pos_inf = std::numeric_limits<double>::infinity();
        const double neg_inf = -std::numeric_limits<double>::infinity();
        const double qnan = std::numeric_limits<double>::quiet_NaN();

        // ±0.0: +0.0 * -0.0 and -0.0 * -0.0 across lengths 0, 1, 4, 8, 13.
        for (std::size_t len : {0ul, 1ul, 4ul, 8ul, 13ul}) {
            std::vector<double> za(len, neg_zero), zb(len, pos_zero);
            double ref = cpp_scalar_dot(za.data(), zb.data(), len);
            double got = cpp_avx2_backport_dot(za.data(), zb.data(), len);
            if (got != 0.0 || std::signbit(got) != std::signbit(ref)) {
                std::fprintf(stderr, "Signed-zero test failed for len=%zu: ref=%.17g got=%.17g\n", len, ref, got);
                return 1;
            }
            std::vector<double> zc(len, neg_zero);
            ref = cpp_scalar_dot(za.data(), zc.data(), len);
            got = cpp_avx2_backport_dot(za.data(), zc.data(), len);
            if (got != 0.0 || std::signbit(got) != std::signbit(ref)) {
                std::fprintf(stderr, "Neg-zero*Neg-zero test failed for len=%zu: ref=%.17g got=%.17g\n", len, ref, got);
                return 1;
            }
        }

        // +Inf and -Inf propagation in acc0 (lane 0), acc1 (lane 5), and scalar tail (lane 12).
        for (std::size_t pos : {0ul, 5ul, 12ul}) {
            std::vector<double> ia(13, 1.0), ib(13, 1.0);
            ia[pos] = pos_inf;
            double got_pos = cpp_avx2_backport_dot(ia.data(), ib.data(), 13);
            if (!std::isinf(got_pos) || got_pos < 0.0) {
                std::fprintf(stderr, "+Inf propagation failed at pos=%zu: got=%.17g\n", pos, got_pos);
                return 1;
            }
            ia[pos] = neg_inf;
            double got_neg = cpp_avx2_backport_dot(ia.data(), ib.data(), 13);
            if (!std::isinf(got_neg) || got_neg > 0.0) {
                std::fprintf(stderr, "-Inf propagation failed at pos=%zu: got=%.17g\n", pos, got_neg);
                return 1;
            }
        }

        // (+Inf) + (-Inf) -> NaN, and 0.0 * Inf -> NaN.
        {
            std::vector<double> ca(13, 1.0), cb(13, 1.0);
            ca[0] = pos_inf;
            ca[5] = neg_inf;
            double got = cpp_avx2_backport_dot(ca.data(), cb.data(), 13);
            if (!std::isnan(got)) {
                std::fprintf(stderr, "Inf - Inf cancellation did not produce NaN: got=%.17g\n", got);
                return 1;
            }
            std::vector<double> za(13, 0.0), zb(13, 1.0);
            zb[12] = pos_inf;
            got = cpp_avx2_backport_dot(za.data(), zb.data(), 13);
            if (!std::isnan(got)) {
                std::fprintf(stderr, "0.0 * Inf did not produce NaN: got=%.17g\n", got);
                return 1;
            }
        }

        // NaN propagation in acc0 (lane 0), acc1 (lane 5), and scalar tail (lane 12).
        for (std::size_t pos : {0ul, 5ul, 12ul}) {
            std::vector<double> na(13, 1.0), nb(13, 1.0);
            na[pos] = qnan;
            double got = cpp_avx2_backport_dot(na.data(), nb.data(), 13);
            if (!std::isnan(got)) {
                std::fprintf(stderr, "NaN propagation failed at pos=%zu: got=%.17g\n", pos, got);
                return 1;
            }
        }
        std::printf("Edge-case audit passed (N={0,1,3,4,7,8,13,20}, ±0.0, ±Inf, NaN).\n");
    }

    constexpr std::size_t N = 65536;
    std::vector<double> a(N), b(N);
    for (std::size_t i = 0; i < N; ++i) {
        a[i] = std::sin(static_cast<double>(i) * 0.001 + 0.5);
        b[i] = std::cos(static_cast<double>(i) * 0.002 + 0.25);
    }

    const double ref = cpp_scalar_dot(a.data(), b.data(), N);
    const double got = cpp_avx2_backport_dot(a.data(), b.data(), N);
    const double abs_err = std::fabs(got - ref);
    const double rel_err = abs_err / std::max(std::fabs(ref), 1e-30);

    std::printf("N = %zu\n", N);
    std::printf("C++ scalar result:        %.17g\n", ref);
    std::printf("C++ AVX2 backport result: %.17g\n", got);
    std::printf("abs_err = %.3e, rel_err = %.3e\n", abs_err, rel_err);

    if (rel_err > 1e-12) {
        std::fprintf(stderr, "ERROR: relative error %.3e exceeds 1e-12\n", rel_err);
        return 2;
    }

    constexpr int WARMUP = 100;
    constexpr int SAMPLES = 101;
    constexpr int ITERS_PER_SAMPLE = 200;

    const double scalar_ns = benchmark_median_ns_per_elem(
        [&]() { return cpp_scalar_dot(a.data(), b.data(), N); },
        N, WARMUP, SAMPLES, ITERS_PER_SAMPLE);

    const double avx2_ns = benchmark_median_ns_per_elem(
        [&]() { return cpp_avx2_backport_dot(a.data(), b.data(), N); },
        N, WARMUP, SAMPLES, ITERS_PER_SAMPLE);

    const double speedup = scalar_ns / avx2_ns;
    const double scalar_gflops = 2.0 / scalar_ns;
    const double avx2_gflops = 2.0 / avx2_ns;

    std::printf("\nBenchmark (median over %d samples x %d iters):\n", SAMPLES, ITERS_PER_SAMPLE);
    std::printf("  C++ scalar (-O3 -march=native):        %.4f ns/elem (%.2f GFLOP/s)\n", scalar_ns, scalar_gflops);
    std::printf("  C++ AVX2+FMA backport (2-acc f64x4):   %.4f ns/elem (%.2f GFLOP/s)\n", avx2_ns, avx2_gflops);
    std::printf("  Speedup (AVX2 backport / C++ scalar):  %.2fx\n", speedup);

    return 0;
}
