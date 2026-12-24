# RAJAPerf `STREAM_DOT` Rattle AVX2+FMA Benchmark

Verified 2x-unrolled 4-wide AVX2+FMA `f64` dot-product kernel (`rajaperf_stream_dot_f64`) compiled with Rattle (`bazel-bin/librajaperf_rattle.so`) compared against a `-O3 -march=native` C++ scalar dot-product baseline over `N = 65536` `double` elements.

## Environment

- **CPU**: AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, AVX2 + FMA + AVX-512)
- **Compiler**: `g++ (GCC) 16.2.1 20260810`
- **Kernel**: `rattle_opt/src/lib.rt` (`rajaperf_stream_dot_f64`)

## Benchmark Command

Run from `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 bench/bench.cpp -ldl -o /tmp/bench_rajaperf
/tmp/bench_rajaperf
```

## Accuracy (`N = 65536`)

- **C++ scalar result**: `-607.68338691685119`
- **Rattle AVX2+FMA result**: `-607.6833869168529`
- **Absolute error**: `1.705e-12`
- **Relative error**: `2.806e-15` (within floating-point reassociation tolerance `< 1e-12`)

## Throughput & Speedup

Median over 101 samples x 200 iterations (`N = 65536` doubles, 2 FLOPs/elem):

| Implementation | Median (ns/elem) | Throughput (GFLOP/s) | Speedup |
| --- | ---: | ---: | ---: |
| C++ scalar (`-O3 -march=native`) | 0.5804 | 3.45 | 1.00x |
| Rattle AVX2+FMA (`rajaperf_stream_dot_f64`) | 0.1188 | 16.84 | **4.89x** |

## C++ AVX2 Backport

A self-contained C++17 AVX2+FMA backport of the 2-accumulator `f64x4` kernel is provided in `rattle_opt/backport/rajaperf_dot_backport.hpp` (tested and benchmarked by `rattle_opt/backport/test_backport.cpp`).

> **Note**: Rattle formal proofs (totalness, bounds safety, and arithmetic specifications) cover **only** the Rattle kernel in `rattle_opt/src/lib.rt`, not this C++ backport.

### Build & Run

Run from `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 backport/test_backport.cpp -o /tmp/test_rajaperf_backport
/tmp/test_rajaperf_backport
```

### Accuracy (`N = 65536`)

- **C++ scalar result**: `-607.68338691685119`
- **C++ AVX2+FMA backport result**: `-607.6833869168529` (bit-identical to the Rattle AVX2+FMA kernel)
- **Absolute error**: `1.705e-12`
- **Relative error**: `2.806e-15` (within floating-point reassociation tolerance `< 1e-12`)

### Throughput & Speedup

Median over 101 samples x 200 iterations (`N = 65536` doubles, 2 FLOPs/elem):

| Implementation | Median (ns/elem) | Throughput (GFLOP/s) | Speedup |
| --- | ---: | ---: | ---: |
| C++ scalar (`-O3 -march=native`) | 0.5884 | 3.40 | 1.00x |
| C++ AVX2+FMA backport (`stream_dot_f64_avx2`) | 0.1277 | 15.66 | **4.61x** |
