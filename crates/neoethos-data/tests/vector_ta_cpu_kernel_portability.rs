//! Runs the vector-ta indicators that write output with hand-written SIMD on
//! every CPU kernel this machine supports, through both the single-series and
//! the batch entry points (discovery uses the batch one).
//!
//! vector-ta 0.2.9 used `_mm_stream_sd`, an AMD-only SSE4a instruction, so
//! Intel machines died with SIGILL: in trendflex on every series with AVX2 and
//! from 131072 bars with AVX-512, and in single-series pwma with both.

use vector_ta::indicators::moving_averages::pwma::{
    PwmaBatchRange, PwmaInput, PwmaParams, pwma_batch_with_kernel, pwma_with_kernel,
};
use vector_ta::indicators::moving_averages::trendflex::{
    TrendFlexBatchRange, TrendFlexInput, TrendFlexParams, trendflex_batch_with_kernel,
    trendflex_with_kernel,
};
use vector_ta::utilities::enums::Kernel;
use vector_ta::utilities::helpers::runtime_supports_kernel;

/// Above the 131072 bars where the AVX-512 trendflex path switched stores.
const BARS: usize = 140_000;

fn prices() -> Vec<f64> {
    (0..BARS)
        .map(|i| 1.10 + 0.01 * (i as f64 * 0.013).sin() + 0.002 * (i as f64 * 0.37).cos())
        .collect()
}

fn assert_matches(name: &str, expected: &[f64], actual: &[f64]) {
    assert_eq!(expected.len(), actual.len(), "{name}: length");
    for (i, (e, a)) in expected.iter().zip(actual).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{name} bar {i}: {a} where scalar has no value");
        } else {
            assert!(
                (e - a).abs() <= 1e-9 * e.abs().max(1.0),
                "{name} bar {i}: {a} vs scalar {e}"
            );
        }
    }
}

#[test]
fn simd_kernels_run_on_this_cpu_and_match_scalar() {
    let data = prices();
    let trendflex = |kernel| {
        let input = TrendFlexInput::from_slice(&data, TrendFlexParams::default());
        trendflex_with_kernel(&input, kernel).unwrap().values
    };
    let pwma = |kernel| {
        let input = PwmaInput::from_slice(&data, PwmaParams::default());
        pwma_with_kernel(&input, kernel).unwrap().values
    };
    let trendflex_batch = |kernel| {
        let range = TrendFlexBatchRange {
            period: (20, 20, 0),
        };
        trendflex_batch_with_kernel(&data, &range, kernel)
            .unwrap()
            .values
    };
    let pwma_batch = |kernel| {
        let range = PwmaBatchRange { period: (5, 5, 0) };
        pwma_batch_with_kernel(&data, &range, kernel)
            .unwrap()
            .values
    };

    let scalar = [
        trendflex(Kernel::Scalar),
        pwma(Kernel::Scalar),
        trendflex_batch(Kernel::ScalarBatch),
        pwma_batch(Kernel::ScalarBatch),
    ];
    for (single, batch) in [
        (Kernel::Avx2, Kernel::Avx2Batch),
        (Kernel::Avx512, Kernel::Avx512Batch),
    ] {
        if !runtime_supports_kernel(single) {
            continue;
        }
        let simd = [
            trendflex(single),
            pwma(single),
            trendflex_batch(batch),
            pwma_batch(batch),
        ];
        for (index, name) in ["trendflex", "pwma", "trendflex batch", "pwma batch"]
            .iter()
            .enumerate()
        {
            assert_matches(&format!("{name} {single:?}"), &scalar[index], &simd[index]);
        }
    }
}
