//! Causality sweep over every single-timeframe feature producer.
//!
//! A feature is causal when its value at row `i` does not change once later
//! bars are appended. Each producer is run on the full frame and on several
//! prefixes of it, and every shared row must be identical. A column that fails
//! here reads the future (centered windows, repainted pivots, whole-series
//! normalisation) and must not reach search, training or evaluation.
//!
//! The fixture is real EURUSD H1 data, 2019-01-02 to 2019-06-26.

use neoethos_data::{
    Ohlcv, compute_classic_ta_columns_sized, compute_footprint_feature_columns,
    compute_quant_feature_columns, compute_regime_feature_columns_f64,
    compute_session_feature_columns, compute_smc_feature_columns,
    resolved_indicator_compute_policy,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

const FIXTURE: &str = include_str!("../test_fixtures/eurusd_h1_3000bars.csv");
// Several cuts close to the end: a centred window rewrites only the last few
// rows, and only when a pivot happens to sit next to the cut.
const PREFIXES: &[usize] = &[
    1500, 2200, 2600, 2700, 2763, 2817, 2858, 2891, 2912, 2933, 2954, 2971, 2983, 2992, 2996, 2999,
];

type Columns = Vec<(String, Vec<f64>)>;

fn fixture() -> Ohlcv {
    let (mut t, mut o, mut h, mut l, mut c, mut v) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for line in FIXTURE.lines().skip(1) {
        let mut f = line.split(',');
        let mut next = || f.next().expect("six fixture fields");
        t.push(next().parse::<i64>().expect("timestamp"));
        o.push(next().parse::<f64>().expect("open"));
        h.push(next().parse::<f64>().expect("high"));
        l.push(next().parse::<f64>().expect("low"));
        c.push(next().parse::<f64>().expect("close"));
        v.push(next().parse::<f64>().expect("volume"));
    }
    Ohlcv {
        timestamp: Some(t),
        open: o,
        high: h,
        low: l,
        close: c,
        volume: Some(v),
    }
}

fn prefix(source: &Ohlcv, rows: usize) -> Ohlcv {
    Ohlcv {
        timestamp: source.timestamp.as_ref().map(|x| x[..rows].to_vec()),
        open: source.open[..rows].to_vec(),
        high: source.high[..rows].to_vec(),
        low: source.low[..rows].to_vec(),
        close: source.close[..rows].to_vec(),
        volume: source.volume.as_ref().map(|x| x[..rows].to_vec()),
    }
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn producers(ohlcv: &Ohlcv, budget_rows: usize) -> Vec<(&'static str, Columns)> {
    let classic =
        compute_classic_ta_columns_sized(ohlcv, resolved_indicator_compute_policy(), budget_rows)
            .expect("classic TA columns");
    let regime = compute_regime_feature_columns_f64(ohlcv)
        .expect("regime columns")
        .into_iter()
        .map(|c| (c.name, c.values))
        .collect();
    vec![
        ("classic", classic),
        ("smc", compute_smc_feature_columns(ohlcv)),
        ("quant", compute_quant_feature_columns(ohlcv)),
        ("session", compute_session_feature_columns(ohlcv)),
        ("footprint", compute_footprint_feature_columns(ohlcv)),
        ("regime", regime),
    ]
}

#[test]
fn no_feature_column_changes_when_future_bars_are_appended() {
    let full_frame = fixture();
    let rows = full_frame.close.len();
    let full = producers(&full_frame, rows);

    // column -> (rows rewritten, furthest rewrite behind the cut)
    let mut leaks: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut compared = 0usize;
    let mut missing: BTreeMap<String, usize> = BTreeMap::new();
    let mut short_history: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();

    for &cut in PREFIXES {
        let partial = producers(&prefix(&full_frame, cut), rows);
        for ((family, full_columns), (_, partial_columns)) in full.iter().zip(&partial) {
            let by_name: HashMap<&str, &[f64]> = partial_columns
                .iter()
                .map(|(n, v)| (n.as_str(), v.as_slice()))
                .collect();
            for (name, full_values) in full_columns {
                let key = format!("{family}:{name}");
                let Some(partial_values) = by_name.get(name.as_str()) else {
                    *missing.entry(key).or_default() += 1;
                    continue;
                };
                // An indicator that refuses a short frame emits no value at all.
                // That is a minimum-history requirement, not a read of the future.
                if !partial_values.iter().any(|v| v.is_finite()) {
                    if full_values[..cut].iter().any(|v| v.is_finite()) {
                        short_history.entry(key).or_default().insert(cut);
                    }
                    continue;
                }
                compared += 1;
                let changed: Vec<usize> = (0..cut.min(partial_values.len()))
                    .filter(|&i| !same(full_values[i], partial_values[i]))
                    .collect();
                if let Some(&first) = changed.first() {
                    let entry = leaks.entry(key).or_default();
                    entry.0 = entry.0.max(changed.len());
                    entry.1 = entry.1.max(cut - first);
                }
            }
        }
    }

    for (family, columns) in &full {
        println!("{family}: {} columns", columns.len());
    }
    println!(
        "comparisons: {compared}; names absent from a prefix run: {}",
        missing.len()
    );
    for (name, times) in &missing {
        println!("  ABSENT {name} ({times} cuts)");
    }
    for (name, cuts) in &short_history {
        println!("  NEEDS-MORE-HISTORY {name}: no value at prefixes {cuts:?}");
    }
    for (name, (count, reach)) in &leaks {
        println!("  LEAK {name}: rows_changed={count} max_bars_back={reach}");
    }
    assert!(
        leaks.is_empty(),
        "{} feature columns read future bars",
        leaks.len()
    );
}
