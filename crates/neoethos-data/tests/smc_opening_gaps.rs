//! NDOG/NWOG: the first open of a new day or week against the close just before
//! it, with weeks starting on Sunday.

use neoethos_data::core::features::{FeatureCellValidity, FeatureColumnF64};
use neoethos_data::{Ohlcv, compute_smc_feature_columns_f64};

/// Each bar spans the previous close by ±10, so every true range is 20.
fn bars(timestamp: Vec<i64>, open: Vec<f64>, close: Vec<f64>) -> Ohlcv {
    let previous = |row: usize| close[row.saturating_sub(1)];
    let high = (0..close.len()).map(|row| previous(row) + 10.0).collect();
    let low = (0..close.len()).map(|row| previous(row) - 10.0).collect();
    Ohlcv {
        timestamp: Some(timestamp),
        open,
        high,
        low,
        close,
        volume: None,
    }
}

fn column(columns: &[FeatureColumnF64], name: &str) -> (Vec<f64>, Vec<FeatureCellValidity>) {
    let column = columns.iter().find(|c| c.name == name).expect(name);
    (column.values.clone(), column.validity.clone())
}

#[test]
fn gaps_use_the_prior_close_and_the_new_year_keeps_the_week() {
    // Thu 2020-12-31 22:00 and 23:00, Fri 2021-01-01 00:00 and 01:00,
    // Mon 2021-01-04 00:00 UTC.
    let input = bars(
        vec![
            1_609_452_000_000,
            1_609_455_600_000,
            1_609_459_200_000,
            1_609_462_800_000,
            1_609_718_400_000,
        ],
        vec![100.0, 102.0, 105.0, 106.0, 108.0],
        vec![100.0, 103.0, 106.0, 109.0, 108.0],
    );
    let columns = compute_smc_feature_columns_f64(&input).unwrap();
    let (ndog, ndog_validity) = column(&columns, "smc_ndog");
    let (nwog, nwog_validity) = column(&columns, "smc_nwog");
    assert_eq!(ndog_validity[0], FeatureCellValidity::Warmup);
    assert_eq!(nwog_validity[0], FeatureCellValidity::Warmup);
    assert_eq!(ndog[1..], [0.0, 0.1, 0.0, -0.05]);
    assert_eq!(nwog[1..], [0.0, 0.0, 0.0, -0.05]);
}

#[test]
fn a_utc_week_opens_with_the_sunday_weekend_gap() {
    // Fri 2021-01-08 21:00, Sun 2021-01-10 22:00, Mon 2021-01-11 00:00 UTC.
    let input = bars(
        vec![1_610_139_600_000, 1_610_316_000_000, 1_610_323_200_000],
        vec![100.0, 104.0, 104.0],
        vec![100.0, 104.0, 104.0],
    );
    let columns = compute_smc_feature_columns_f64(&input).unwrap();
    let (nwog, _) = column(&columns, "smc_nwog");
    assert_eq!(nwog[1..], [0.2, 0.0]);
}
