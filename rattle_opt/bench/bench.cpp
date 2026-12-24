#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>

using RattleDotFn = double (*)(const double*, size_t, const double*, size_t);

__attribute__((noinline))
static double cpp_scalar_dot(const double* a, const double* b, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

template <typename Fn>
static double benchmark_median_ns_per_elem(Fn&& fn, size_t n, int warmup, int samples, int iters_per_sample) {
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

int main(int argc, char** argv) {
    const char* so_path = (argc > 1) ? argv[1] : "bazel-bin/librajaperf_rattle.so";

    void* handle = dlopen(so_path, RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 1;
    }

    dlerror();
    auto rattle_dot = reinterpret_cast<RattleDotFn>(dlsym(handle, "rajaperf_stream_dot_f64"));
    const char* err = dlerror();
    if (err || !rattle_dot) {
        std::fprintf(stderr, "dlsym(rajaperf_stream_dot_f64) failed: %s\n", err ? err : "null symbol");
        dlclose(handle);
        return 1;
    }

    constexpr size_t N = 65536;
    std::vector<double> a(N), b(N);
    for (size_t i = 0; i < N; ++i) {
        a[i] = std::sin(static_cast<double>(i) * 0.001 + 0.5);
        b[i] = std::cos(static_cast<double>(i) * 0.002 + 0.25);
    }

    const double ref = cpp_scalar_dot(a.data(), b.data(), N);
    const double got = rattle_dot(a.data(), N, b.data(), N);
    const double abs_err = std::fabs(got - ref);
    const double rel_err = abs_err / std::max(std::fabs(ref), 1e-30);

    std::printf("N = %zu\n", N);
    std::printf("C++ scalar result: %.17g\n", ref);
    std::printf("Rattle AVX2 result: %.17g\n", got);
    std::printf("abs_err = %.3e, rel_err = %.3e\n", abs_err, rel_err);

    if (rel_err > 1e-12) {
        std::fprintf(stderr, "ERROR: relative error %.3e exceeds 1e-12\n", rel_err);
        dlclose(handle);
        return 2;
    }

    constexpr int WARMUP = 100;
    constexpr int SAMPLES = 101;
    constexpr int ITERS_PER_SAMPLE = 200;

    const double cpp_ns = benchmark_median_ns_per_elem(
        [&]() { return cpp_scalar_dot(a.data(), b.data(), N); },
        N, WARMUP, SAMPLES, ITERS_PER_SAMPLE);

    const double rattle_ns = benchmark_median_ns_per_elem(
        [&]() { return rattle_dot(a.data(), N, b.data(), N); },
        N, WARMUP, SAMPLES, ITERS_PER_SAMPLE);

    const double speedup = cpp_ns / rattle_ns;
    const double cpp_gflops = 2.0 / cpp_ns;
    const double rattle_gflops = 2.0 / rattle_ns;

    std::printf("\nBenchmark (median over %d samples x %d iters):\n", SAMPLES, ITERS_PER_SAMPLE);
    std::printf("  C++ scalar (-O3 -march=native): %.4f ns/elem (%.2f GFLOP/s)\n", cpp_ns, cpp_gflops);
    std::printf("  Rattle AVX2+FMA (verified):     %.4f ns/elem (%.2f GFLOP/s)\n", rattle_ns, rattle_gflops);
    std::printf("  Speedup (Rattle / C++ scalar):  %.2fx\n", speedup);

    dlclose(handle);
    return 0;
}
