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
