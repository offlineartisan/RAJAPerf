# RAJAPerf `STREAM_DOT` Target Sheet

## Target Kernel

- **Location**: `src/stream/DOT-Seq.cpp:46` (`DOT::runSeqVariant`, `Base_Seq`, `tune_idx == 0`), with `DOT_BODY` defined in `src/stream/DOT.hpp:25-26`.
- **Operation**: Double-precision (`Real_type` = `double`) dot product:
  ```cpp
  Real_type dot = m_dot_init;
  for (Index_type i = ibegin; i < iend; ++i) {
    dot += a[i] * b[i];
  }
  ```
- **Rattle Implementation**: `rattle_opt/src/lib.rt` (`rajaperf_stream_dot_f64`), exported as `extern "C"` in `bazel-bin/librajaperf_rattle.so`.
- **C++17 Backport**: `rattle_opt/backport/rajaperf_dot_backport.hpp` (`rajaperf_backport::stream_dot_f64_avx2`).

## Regime C Reassociation Contract

- **Numerical Regime**: **Regime C** (floating-point reassociation permitted within IEEE-754 rounding tolerance).
- **Reduction Tree**: The kernel reassociates the scalar left-to-right sum into **8 parallel `f64` lanes** via 2x-unrolled 4-wide AVX2+FMA accumulators (`acc0`, `acc1`), followed by:
  1. Vector combine `acc = acc0 + acc1`,
  2. 4-wide AVX2+FMA cleanup loop for `4 <= rem < 8`,
  3. Pairwise horizontal reduction `(lanes[0] + lanes[1]) + (lanes[2] + lanes[3])`,
  4. Scalar FMA tail loop for `rem < 4`.
- **Expected Accuracy**: Reassociation + FMA contraction produces a small floating-point difference relative to strict left-to-right scalar accumulation (`rel_err = 2.806e-15`, `abs_err = 1.705e-12` at `N = 65536`, well within `< 1e-12`).
- **Special Values**: Preserves IEEE-754 `±0.0`, `±Inf`, and `NaN` propagation across vector and scalar tail lanes.

## Honest Baseline Caveat

- Both `bench/bench.cpp` and `backport/test_backport.cpp` compile the C++ scalar baseline with `-O3 -march=native` (**without** `-ffast-math`).
- Without `-ffast-math`, GCC must preserve strict left-to-right IEEE-754 `double` addition associativity, which prevents auto-vectorization of the scalar reduction loop (`sum += a[i] * b[i]`).
- Consequently, the reported `4.89x` (Rattle) / `4.61x` (C++ AVX2 backport) speedups compare an **explicitly reassociated 8-lane AVX2+FMA reduction** against a **strict IEEE-754 sequential scalar reduction**, not against an `-ffast-math` auto-vectorized baseline.
- Both harnesses use `__attribute__((noinline))` on the timed functions, `volatile double sink`, and `asm volatile("" : : : "memory")` inside the iteration loop to prevent dead-code elimination (DCE) and loop hoisting.

## `dsp_core` Reuse

- `rattle_opt/src/lib.rt` is built directly on proved building blocks from `@rattle_dsp_proofs//dsp_core`:
  - `dsp_core::fir_mac_f64x4` — 4-wide `f64x4` fused multiply-accumulate for the 2x-unrolled main loop and 4-wide cleanup loop.
  - `dsp_core::add64` — pairwise horizontal reduction of the 4 final lanes.
  - `dsp_core::fir_mac64` — scalar FMA for the `< 4` element tail.
- Formal Rattle proofs (`#![total]`, `requires { length a.now ≡ length b.now }`, bounds safety, and arithmetic specifications) cover **only** `rattle_opt/src/lib.rt`, not the C++17 backport in `rattle_opt/backport/rajaperf_dot_backport.hpp`.
