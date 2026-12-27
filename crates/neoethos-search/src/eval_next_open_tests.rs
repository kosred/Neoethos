use super::*;
use neoethos_data::Ohlcv;
use rand::{Rng, SeedableRng, rngs::StdRng};

const HOUR: i64 = 3_600_000;
const PIP: f64 = 0.0001;
/// Between two price steps, so rounding cannot decide whether a bar touched it.
const BRACKET: f64 = 10.03;

/// Hourly bars from a random walk in tenths of a pip. Without `gaps` every bar
/// opens where the one before closed.
fn market(seed: u64, bars: usize, gaps: bool) -> Ohlcv {
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut open, mut high, mut low, mut close) = (vec![], vec![], vec![], vec![]);
    let mut price = 110_000;
    for _ in 0..bars {
        let from = price + if gaps { rng.random_range(-30..=30) } else { 0 };
        let to = from + rng.random_range(-90..=90);
        let top = from.max(to) + rng.random_range(1..=45);
        let bottom = from.min(to) - rng.random_range(1..=45);
        for (column, value) in [
            (&mut open, from),
            (&mut high, top),
            (&mut low, bottom),
            (&mut close, to),
        ] {
            column.push(f64::from(value) / 100_000.0);
        }
        price = to;
    }
    Ohlcv {
        timestamp: Some((0..bars as i64).map(|row| row * HOUR + HOUR).collect()),
        open,
        high,
        low,
        close,
        volume: None,
    }
}

fn policy(hold: usize, fills: Option<NextOpenFills>) -> BacktestSettings {
    BacktestSettings {
        sl_pips: BRACKET,
        tp_pips: BRACKET,
        max_hold_bars: hold,
        pip_value: PIP,
        pip_value_per_lot: 9.2,
        spread_pips: 1.0,
        commission_per_trade: 6.0,
        swap_long_pips_per_day: -0.6,
        swap_short_pips_per_day: 0.1,
        trailing_enabled: false,
        kill_zones_enabled: false,
        risk_based_sizing: false,
        next_open_fills: fills,
        ..BacktestSettings::default()
    }
}

fn trades(
    bars: &Ohlcv,
    rows: std::ops::Range<usize>,
    signals: &[i8],
    hold: usize,
    open: bool,
) -> Vec<Trade> {
    let fills = open.then(|| NextOpenFills::new(bars).expect("fills"));
    let times = &bars.timestamp.as_ref().expect("timestamps")[rows.clone()];
    simulate_trades_core(
        &bars.close[rows.clone()],
        &bars.high[rows.clone()],
        &bars.low[rows.clone()],
        times,
        &signals[rows],
        &policy(hold, fills),
    )
}

/// One trade on the signal of bar 0, written without the engine: enter at the
/// open of bar 1 and check that bar at once, stop first.
fn reference(bars: &Ohlcv, side: f64, hold: usize) -> (usize, TradeExitReason, f64) {
    let entry = bars.open[1] + side * 0.5 * PIP;
    for held in 1..=hold {
        let (against, towards) = if side > 0.0 {
            (bars.low[held], bars.high[held])
        } else {
            (bars.high[held], bars.low[held])
        };
        let (pips, reason) = if side * (against - entry) <= -BRACKET * PIP {
            (-BRACKET, TradeExitReason::Stop)
        } else if side * (towards - entry) >= BRACKET * PIP {
            (BRACKET, TradeExitReason::Target)
        } else if held == hold {
            (
                side * (bars.close[held] - entry) / PIP,
                TradeExitReason::MaxHold,
            )
        } else {
            continue;
        };
        let carry = if side > 0.0 { -0.6 } else { 0.1 } * held as f64 / 24.0;
        return (held, reason, (pips - 0.5 + carry) * 9.2 - 6.0);
    }
    unreachable!("the last bar closes the trade")
}

#[test]
fn a_next_open_trade_matches_a_reference_written_apart_from_the_engine() {
    let mut first_bar_exits = 0;
    for seed in 0..2_000 {
        let bars = market(seed, 8, seed % 2 == 0);
        let side = if seed % 3 == 0 { -1 } else { 1 };
        let hold = 1 + (seed % 6) as usize;
        let mut signals = [0_i8; 8];
        signals[0] = side;
        let got = trades(&bars, 0..8, &signals, hold, true);
        let (held, reason, pnl) = reference(&bars, f64::from(side), hold);
        assert_eq!(got.len(), 1, "seed {seed}");
        assert_eq!(got[0].exit_reason, Some(reason), "seed {seed}");
        assert_eq!(got[0].entry_time, 2 * HOUR, "seed {seed}");
        assert_eq!(got[0].duration_hours, Some(held as f64), "seed {seed}");
        assert!(
            (got[0].pnl - pnl).abs() < 1e-6,
            "seed {seed}: {} {pnl}",
            got[0].pnl
        );
        first_bar_exits += usize::from(held == 1 && reason != TradeExitReason::MaxHold);
    }
    assert!(
        first_bar_exits > 100,
        "only {first_bar_exits} exits in the first bar"
    );
}

/// Where each bar opens at the last close, a fill at the next open is the old
/// fill of a signal known one bar sooner.
#[test]
fn without_gaps_it_is_the_old_fill_one_bar_sooner() {
    let bars = market(7, 4_000, false);
    let mut rng = StdRng::seed_from_u64(8);
    let mut signals = vec![0_i8; 4_000];
    for row in (10..3_980).step_by(8) {
        signals[row] = rng.random_range(-1..=1);
    }
    let mut sooner = signals[1..].to_vec();
    sooner.push(0);
    let new = trades(&bars, 0..4_000, &signals, 6, true);
    let old = trades(&bars, 0..4_000, &sooner, 6, false);
    assert!(new.len() > 200);
    assert_eq!(new.len(), old.len());
    for (new, old) in new.iter().zip(&old) {
        assert!((new.pnl - old.pnl).abs() < 1e-6);
        assert_eq!(new.duration_hours, old.duration_hours);
        assert_eq!(new.exit_reason, old.exit_reason);
    }
}

#[test]
fn a_position_closed_inside_a_bar_reopens_at_the_next_open_at_the_earliest() {
    let bars = market(11, 3_000, true);
    let signals = vec![1_i8; 3_000];
    let got = trades(&bars, 0..3_000, &signals, 6, true);
    assert!(got.len() > 500);
    for pair in got.windows(2) {
        assert!(pair[1].entry_time > pair[0].exit_time.expect("closed"));
    }
}

#[test]
fn a_slice_reads_the_opens_of_its_own_rows() {
    let bars = market(3, 600, true);
    let signals: Vec<i8> = (0..600).map(|row| i8::from(row % 9 == 0)).collect();
    let part = Ohlcv {
        timestamp: Some(bars.timestamp.as_ref().expect("timestamps")[200..500].to_vec()),
        open: bars.open[200..500].to_vec(),
        high: bars.high[200..500].to_vec(),
        low: bars.low[200..500].to_vec(),
        close: bars.close[200..500].to_vec(),
        volume: None,
    };
    let sliced = trades(&bars, 200..500, &signals, 6, true);
    let alone = trades(&part, 0..300, &signals[200..500], 6, true);
    assert!(sliced.len() > 20);
    assert_eq!(format!("{sliced:?}"), format!("{alone:?}"));

    let fills = NextOpenFills::new(&bars).expect("fills");
    let gathered = [HOUR, 5 * HOUR, 6 * HOUR, 590 * HOUR];
    assert_eq!(
        fills.at(&gathered, 4).as_ref(),
        [bars.open[0], bars.open[4], bars.open[5], bars.open[589]]
    );
    let times = bars.timestamp.as_ref().expect("timestamps");
    let bound = fills.for_gathered_rows(times, &[0, 4, 5, 589]);
    assert_eq!(bound.at(&[], 4), fills.at(&gathered, 4));
}

#[test]
#[should_panic(expected = "no bar at")]
fn an_unknown_bar_is_an_error_not_another_price() {
    let fills = NextOpenFills::new(&market(3, 10, true)).expect("fills");
    let _ = fills.at(&[HOUR, 2 * HOUR + 1], 2);
}

#[test]
fn unusable_bars_and_saved_policies_are_refused() {
    let mut bars = market(3, 10, true);
    let fills = NextOpenFills::new(&bars).expect("fills");
    bars.open[4] = f64::NAN;
    assert!(NextOpenFills::new(&bars).is_err());
    bars.timestamp = None;
    assert!(NextOpenFills::new(&bars).is_err());

    let mut evaluation = crate::genetic::EvaluationConfig::default();
    assert!(serde_json::to_string(&evaluation).is_ok());
    evaluation.next_open_fills = Some(fills);
    assert!(serde_json::to_string(&evaluation).is_err());
}
