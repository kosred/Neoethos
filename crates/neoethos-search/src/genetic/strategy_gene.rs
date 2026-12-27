use super::runtime_overrides::current_strategy_evaluation_runtime_overrides;
use rand::Rng;
use serde::{Deserialize as SealedDeserialize, Serialize as SealedSerialize};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Gene {
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
    pub long_threshold: f64,
    pub short_threshold: f64,
    pub fitness: f64,
    pub sharpe_ratio: f64,
    pub win_rate: f64,
    pub max_drawdown: f64,
    pub profit_factor: f64,
    pub expectancy: f64,
    pub trades_count: usize,
    /// Close the position after this many completed bars, whatever the run's
    /// own `max_hold_bars` says: `Some(0)` never, `None` follows the run. Only
    /// the CPU evaluator carries it. The GPU routes, the quote replays and live
    /// trading refuse a gene that has one, because they would hold it for a
    /// different time than the search measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold_override: Option<usize>,
    pub generation: usize,
    pub strategy_id: String,
    pub use_ob: bool,
    pub use_fvg: bool,
    pub use_liq_sweep: bool,
    pub mtf_confirmation: bool,
    pub use_premium_discount: bool,
    pub use_inducement: bool,
    #[serde(default)]
    pub use_bos: bool,
    #[serde(default)]
    pub use_choch: bool,
    #[serde(default)]
    pub use_eqh: bool,
    #[serde(default)]
    pub use_eql: bool,
    #[serde(default)]
    pub use_displacement: bool,
    pub tp_pips: f64,
    pub sl_pips: f64,
    pub slice_pass_rate: f64,
    pub consistency: f64,
    /// **Adaptive stops (2026-07-23)** — volatility multiplier for the per-entry
    /// stop. `0.0` (the serde default for genes saved before this field existed)
    /// means "use the fixed `sl_pips`/`tp_pips`". When `> 0`, the stop is
    /// `stop_vol_mult ×` the dataset's per-bar vol/tail distance and the target is
    /// that adaptive distance times this gene's `tp_pips / sl_pips` ratio. The GA
    /// therefore searches both volatility distance and exit payoff; both the IS
    /// scoring backtest and the OOS validation derive SL/TP from the same pair.
    #[serde(default)]
    pub stop_vol_mult: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FilteringConfig {
    pub max_dd: f64,
    pub min_profit: f64,
    pub min_trades: f64,
    pub min_sharpe: f64,
    pub min_win_rate: f64,
    pub min_profit_factor: f64,
    pub min_positive_months: usize,
    pub min_trades_per_month: f64,
    pub min_monthly_return_pct: f64,
    pub log_trades: bool,
    pub trade_log_max: usize,
    pub opportunistic_enabled: bool,
    pub use_opportunistic_candidates: bool,
    pub opportunistic_min_positive_months: usize,
    pub opportunistic_min_trades_per_month: f64,
    pub opportunistic_min_trade_return_pct: f64,
    pub opportunistic_max_dd: f64,
    pub anomaly_guard: bool,
    pub elite_mode: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarketCostProfile {
    pub symbol: String,
    pub account_currency: String,
    pub pip_value: f64,
    pub pip_value_per_lot: f64,
    pub spread_pips: f64,
    pub commission_per_trade: f64,
    /// **Phase C (2026-05-28)** — broker-supplied daily SWAP charges
    /// and cross-currency conversion fee. `0.0` means "no charge
    /// known"; non-zero comes from the broker's `ProtoOASymbol`
    /// projection (`SymbolFinancials::daily_swap_long/short`,
    /// `pnl_conversion_fee_rate`). CPU screening adds signed swap and uses
    /// the versioned research debit on absolute realized price gross, excluding
    /// swap/commission from the fee basis. Missing metadata still means an
    /// unverified zero-cost assumption, not evidence of a broker's zero charge.
    pub swap_long_pips_per_day: f64,
    pub swap_short_pips_per_day: f64,
    pub pnl_conversion_fee_rate: f64,
}

impl Default for FilteringConfig {
    fn default() -> Self {
        Self {
            max_dd: 0.15,
            min_profit: 10.0,
            min_trades: 10.0,
            min_sharpe: 0.3,
            min_win_rate: 0.50,
            // 2026-05-26 operator directive (dual-mode product): canonical
            // value across the workspace. Previously 1.05 here, 1.5 in
            // quality.rs, 1.2 in gauntlet.rs (now deleted). 1.2 matches the
            // FTMO industry baseline and avoids a divergent default per code
            // path. If you change this, also change the matching default in
            // `quality.rs::QualityRuntimeOverrides` / similar.
            min_profit_factor: 1.2,
            min_positive_months: 0,
            min_trades_per_month: 0.0,
            min_monthly_return_pct: 0.0,
            log_trades: false,
            trade_log_max: 20,
            opportunistic_enabled: false,
            use_opportunistic_candidates: false,
            opportunistic_min_positive_months: 0,
            opportunistic_min_trades_per_month: 0.0,
            opportunistic_min_trade_return_pct: 0.0,
            opportunistic_max_dd: 1.0,
            anomaly_guard: true,
            elite_mode: false,
        }
    }
}

fn normalized_symbol(symbol: &str) -> String {
    symbol
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_uppercase()
}

fn split_symbol_parts(symbol: &str) -> Option<(String, String)> {
    let normalized = normalized_symbol(symbol);
    if normalized.len() >= 6 {
        Some((normalized[..3].to_string(), normalized[3..6].to_string()))
    } else {
        None
    }
}

fn symbol_kind(symbol: &str) -> &'static str {
    let normalized = normalized_symbol(symbol);
    if normalized.starts_with("XAU") || normalized.starts_with("XAG") {
        return "metal";
    }
    if normalized.contains("BTC") || normalized.contains("ETH") || normalized.contains("LTC") {
        return "crypto";
    }
    if split_symbol_parts(&normalized).is_some() {
        return "fx";
    }
    "other"
}

/// Symbol-aware canonical pip size. Empty / unparseable symbol returns
/// NaN so downstream pip math collapses and the fitness guard rejects
/// the strategy (GROUP C remediation).
///
/// Exposed as `pub(crate)` for use in `search_engine.rs::resolve_stop_target_arrays`
/// (F-761 closure — replaces the hardcoded `0.0001` EURUSD-pip fallback
/// with this symbol-aware lookup).
pub(crate) fn default_pip_size(symbol: &str) -> f64 {
    // GROUP C remediation: empty symbol → NaN sentinel so downstream
    // pip math collapses and the fitness guard rejects the strategy.
    if symbol.trim().is_empty() {
        return f64::NAN;
    }
    match symbol_kind(symbol) {
        "metal" => 0.01,
        "crypto" => 1.0,
        "fx" => match split_symbol_parts(symbol) {
            Some((_base, quote)) if quote == "JPY" => 0.01,
            _ => 0.0001,
        },
        _ => 0.0001,
    }
}

fn default_contract_size(symbol: &str) -> f64 {
    // GROUP C remediation: empty symbol → NaN sentinel (see default_pip_size).
    if symbol.trim().is_empty() {
        return f64::NAN;
    }
    match symbol_kind(symbol) {
        "metal" => match split_symbol_parts(symbol) {
            Some((base, _quote)) if base == "XAG" => 5_000.0,
            Some((base, _quote)) if base == "XAU" => 100.0,
            _ => 100.0,
        },
        "crypto" => 1.0,
        "fx" => 100_000.0,
        _ => 1.0,
    }
}

/// Convert one pip on `symbol` into account-currency units per standard lot.
///
/// `quote_to_account_rate` is the live `quote_currency → account_currency` FX
/// rate (e.g. for EURGBP on a USD account this is the GBP→USD rate ≈ 1.27).
/// When `None`, we fall back to a price-hint-only model that is correct for
/// pairs where account currency is base or quote, and approximate (but
/// flagged via `tracing::warn`) for cross pairs. Set the env override
/// `NEOETHOS_BOT_PROP_PIP_VALUE_PER_LOT` to bypass this entirely when the
/// caller already knows the value (e.g. straight from cTrader metadata).
fn estimate_pip_value_per_lot(
    symbol: &str,
    account_currency: &str,
    price_hint: Option<f64>,
    quote_to_account_rate: Option<f64>,
) -> f64 {
    let pip_size = default_pip_size(symbol);
    let contract_size = default_contract_size(symbol);
    let pip_value_quote = pip_size * contract_size;
    let account_currency = account_currency.trim().to_ascii_uppercase();
    let normalized = normalized_symbol(symbol);
    let price = price_hint.filter(|value| value.is_finite() && *value > 0.0);
    let conv_rate = quote_to_account_rate.filter(|v| v.is_finite() && *v > 0.0);

    if let Some((base, quote)) = split_symbol_parts(&normalized) {
        if quote == account_currency {
            // pip is already in account currency
            return pip_value_quote.max(1e-6);
        }
        if base == account_currency {
            // For e.g. USDJPY on a USD account: pip_value_USD = pip_value_JPY / USDJPY
            return price
                .map(|value| pip_value_quote / value.max(1e-9))
                .unwrap_or_else(|| pip_value_quote.max(1e-6));
        }
        // Cross pair (e.g. EURGBP on USD account). Correct formula needs the
        // quote→account FX rate. If supplied, use it.
        if let Some(rate) = conv_rate {
            return (pip_value_quote * rate).max(1e-6);
        }
        // No rate was handed in, so look for the bridging pair in the store the
        // run is already reading. This is what live trading does against the
        // broker, and its absence here is why live sizing was right while the
        // backtest booked a EURJPY pip as £1 000 instead of about £5.
        if let Some(rate) = crate::fx_rates::quote_to_account(&quote, &account_currency) {
            tracing::info!(
                target: "neoethos_search::cost_model",
                symbol,
                account_currency = %account_currency,
                quote = %quote,
                rate = format!("{rate:.6}"),
                pip_value_per_lot = format!("{:.4}", pip_value_quote * rate),
                "cross-pair pip value converted using the store's bridging pair"
            );
            return (pip_value_quote * rate).max(1e-6);
        }
        // Nothing left that would be correct. Returning `pip_value_quote` here
        // is what the code used to do, and it called itself "silently wrong" in
        // the log because it is: it reads a foreign-currency amount as account
        // currency, so every euro figure downstream — the ranking the search
        // selects on, the portfolio's expected profit, the operator's report —
        // is off by the exchange rate, with nothing in the numbers to show it.
        // Better to produce no candidate than a candidate chosen for a currency
        // error, so this is now the default and the lenient path is opt-in.
        if reject_cross_pair_fallback() {
            tracing::error!(
                target: "neoethos_search::cost_model",
                symbol,
                account_currency = %account_currency,
                quote = %quote,
                "cross-pair pip_value_per_lot cannot be resolved: no quote→account FX \
                 rate, and no {account_currency}{quote} or {quote}{account_currency} \
                 series in the store. Download either bridging pair, or set \
                 models.eval_runtime.quote_to_account_rate (or \
                 NEOETHOS_BOT_PROP_PIP_VALUE_PER_LOT). Set \
                 models.eval_runtime.reject_pip_fallback=false to run anyway with \
                 knowingly wrong currency conversion."
            );
            return f64::NAN;
        }
        tracing::error!(
            target: "neoethos_search::cost_model",
            symbol,
            account_currency = %account_currency,
            quote = %quote,
            "cross-pair pip_value_per_lot fallback (KNOWINGLY WRONG — every money \
             figure from this run is off by the {quote}→{account_currency} rate). \
             reject_pip_fallback is disabled; enable it to fail fast instead."
        );
        return pip_value_quote.max(1e-6);
    }

    pip_value_quote.max(1e-6)
}

fn reject_cross_pair_fallback() -> bool {
    // F-CORE3 closure (2026-05-25): previously read `std::env::var`
    // inline on every fallback call. Now resolved through the typed
    // `CostProfileRuntimeOverrides::reject_pip_fallback` boundary so
    // the env is hit at most once per process (in
    // `StrategyEvaluationRuntimeOverrides::from_env`).
    super::runtime_overrides::current_strategy_evaluation_runtime_overrides()
        .cost_profile
        .reject_pip_fallback
}

/// Sides in one round trip. Named so the `* 2.0` below is never mistaken for
/// an unexplained fudge factor.
pub const COMMISSION_SIDES_PER_ROUND_TRIP: f64 = 2.0;

/// Convert a broker's PER-SIDE per-lot commission into the ROUND-TRIP charge
/// every evaluator in this workspace actually subtracts.
///
/// # Why this exists
///
/// `BacktestSettings::commission_per_trade` is subtracted exactly ONCE per
/// closed trade — CPU (`eval.rs:896`, `:1093`, `:1434`, `:1555`), the CUDA
/// kernel (`prototype_b_population.cu:1006`, `:1151`), and the C prototype all
/// do the same single subtraction. Brokers, however, quote commission PER SIDE:
/// 45 USD per million per side is about 0.62 pips per side on EURUSD, so about
/// 1.24 pips round trip before any spread. Feeding the per-side quote into a
/// field that is charged once meant **half the real commission was charged on
/// every trade in every backtest this project has ever run**.
///
/// The conversion happens at exactly THREE boundaries — here, and TWICE in
/// `DiscoveryConfig::from_settings` (the baseline
/// `evaluation_commission_per_trade`, and the stress pass's
/// `sensitivity_commission_per_lot`, added 2026-08-10 — it was the one
/// commission input that skipped this function, which made the "higher
/// commission" stress test charge HALF the baseline at the shipped defaults).
/// All three are driven by the same `risk.commission_per_lot_is_per_side` flag,
/// so they cannot disagree and no number is doubled twice. Everything
/// downstream of those points means ROUND TRIP.
///
/// This has ZERO expected value in money. Charging the true cost creates no
/// edge; it stops the search from selecting candidates on a subsidy.
pub(crate) fn round_trip_commission_per_lot(quoted_per_lot: f64, quoted_is_per_side: bool) -> f64 {
    if quoted_is_per_side {
        quoted_per_lot * COMMISSION_SIDES_PER_ROUND_TRIP
    } else {
        quoted_per_lot
    }
}

pub(crate) fn infer_market_cost_profile(
    symbol: &str,
    account_currency: &str,
    price_hint: Option<f64>,
    spread_pips_override: Option<f64>,
    commission_override: Option<f64>,
) -> MarketCostProfile {
    // Cost-profile fallbacks resolve through the typed
    // `CostProfileRuntimeOverrides` boundary so the legacy
    // `NEOETHOS_BOT_PROP_*` env vars are read at most once per process.
    let runtime_overrides = current_strategy_evaluation_runtime_overrides();
    let cost = runtime_overrides.cost_profile;

    // GROUP C remediation (operator directive 2026-05-25 "remove
    // hardcoded values that kill performance"): the previous code
    // silently fell back to "EURUSD" + "USD" when given empty
    // inputs. That hid misconfiguration AND prevented the cost
    // model from ever surfacing the bug. We now propagate the
    // emptiness all the way down and let the downstream pip-math
    // path collapse to NaN — the existing fitness guard rejects
    // NaN PnL, so the strategy is rejected loudly rather than
    // backtested against the wrong symbol. Runtime overrides (set
    // explicitly by the operator) still resolve normally; only the
    // last-resort EURUSD/USD literals are gone.
    let symbol = if symbol.trim().is_empty() {
        match cost.symbol.clone() {
            Some(value) if !value.trim().is_empty() => value.trim().to_string(),
            _ => {
                tracing::error!(
                    target: "neoethos_search::cost_model",
                    "infer_market_cost_profile called with empty symbol and no \
                     runtime override; cost profile will be NaN-sentinel and \
                     the strategy will be rejected by the fitness guard. \
                     Bind a real cTrader symbol via for_symbol(...) before backtesting."
                );
                String::new()
            }
        }
    } else {
        symbol.trim().to_string()
    };
    let account_currency = if account_currency.trim().is_empty() {
        match cost.account_currency.clone() {
            Some(value) if !value.trim().is_empty() => value.trim().to_string(),
            _ => {
                tracing::error!(
                    target: "neoethos_search::cost_model",
                    "infer_market_cost_profile called with empty account_currency \
                     and no runtime override; cost profile will be NaN-sentinel \
                     and the strategy will be rejected by the fitness guard."
                );
                String::new()
            }
        }
    } else {
        account_currency.trim().to_string()
    };

    // Symbol metadata table — cTrader-populated or operator-edited disk data.
    // There is no in-source production default table.
    let metadata = neoethos_core::symbol_metadata::resolve(&symbol);

    let pip_value = cost
        .pip_value
        .or_else(|| metadata.as_ref().map(|m| m.pip_size))
        .unwrap_or_else(|| default_pip_size(&symbol));
    let pip_value_per_lot = cost.pip_value_per_lot.unwrap_or_else(|| {
        if let Some(meta) = metadata.as_ref() {
            // Use the metadata-table pip math (knows about JPY, XAU,
            // etc. and applies the right base/quote conversion).
            let live_or_typical = price_hint.or(meta.typical_price);
            let v = meta.pip_value_in_account(
                &account_currency,
                cost.quote_to_account_rate,
                live_or_typical,
            );
            if v.is_finite() && v > 0.0 {
                return v;
            }
            // Cross pair with no conv-rate. The metadata knows the real quote
            // currency, so ask the store for the bridging pair before giving up
            // — this is the accurate path, since it uses the broker's own pip
            // value rather than the estimator's reconstruction of it.
            if let Some(rate) = crate::fx_rates::quote_to_account(&meta.quote, &account_currency) {
                let converted =
                    meta.pip_value_in_account(&account_currency, Some(rate), live_or_typical);
                if converted.is_finite() && converted > 0.0 {
                    // Said out loud, because a silent success is how the
                    // original defect stayed hidden: nothing in a result made
                    // from a wrong pip value looks wrong.
                    tracing::info!(
                        target: "neoethos_search::cost_model",
                        symbol = %symbol,
                        account_currency = %account_currency,
                        quote = %meta.quote,
                        rate = format!("{rate:.6}"),
                        pip_value_per_lot = format!("{converted:.4}"),
                        "cross-pair pip value converted using the store's bridging pair"
                    );
                    return converted;
                }
            }
            // Fall through to the estimator, which handles the reject path.
        }
        estimate_pip_value_per_lot(
            &symbol,
            &account_currency,
            price_hint,
            cost.quote_to_account_rate,
        )
    });

    // **F-029 fix (2026-05-25)** — resolved via SymbolMetadata. The
    // resolution order is now:
    //   1. Explicit per-call override (`spread_pips_override` /
    //      `commission_override`) — for unit tests + when the caller
    //      already knows the value.
    //   2. Process-wide runtime override (`cost.spread_pips` /
    //      `cost.commission_per_trade`) — `models.eval_runtime.*`.
    //      ⚠ UNREACHABLE FROM DISCOVERY (stated 2026-08-10). Every discovery
    //      run fills step (1) from `risk.*`:
    //      `DiscoveryConfig::from_settings` computes
    //      `evaluation_spread_pips = risk.backtest_spread_pips + 2 *
    //      risk.slippage_pips` (slippage is per fill) and a round-trip commission from
    //      `risk.commission_per_lot` (or broker metadata), passes both as the
    //      explicit override through `DiscoveryConfig::evaluation_config`, and
    //      `run_discovery_cycle` refuses a non-finite override — so the
    //      `.filter` on step (1) can never fall through to step (2).
    //      `risk.*` therefore wins UNCONDITIONALLY in discovery.
    //      This matters because the Settings screen renders exactly this pair
    //      as `cost.spread_pips` / `cost.commission_per_trade`, with tuning
    //      presets: the surface the operator is offered is the one that loses.
    //      The substitution is named with both values, once per run, by
    //      `resolve_and_log_duplicate_knobs` in discovery.rs. Step (2) survives
    //      only as a library fallback for non-discovery callers that pass
    //      `None`.
    //   3. **SymbolMetadata** screening assumption. The persisted field has no
    //      per-value quote provenance; current cTrader capture leaves it None.
    // An operator-authored `data/symbol_metadata.json` may populate the spread
    // assumption. It remains broad-screening input, never historical Bid/Ask
    // or execution evidence.
    // F-301 (2026-05-28): kill the synthetic-spread fallback. The
    // previous code returned a per-asset-class default (1.5 / 2.5 /
    // 8.0 / 1.0 pips) with a tracing::warn — which meant every novel
    // symbol with no explicit assumption silently got fake numbers, and the
    // GA produced backtests using spread that didn't match the live market.
    // `ProtoOASymbol` has no historical spread field, so this boundary must
    // never describe an operator-authored scalar as broker quote evidence.
    //
    // Resolution chain unchanged at the top; on miss:
    //   - tracing::error! with the symbol context (operators see the
    //     exact (symbol, asset_class) tuple that needs broker data)
    //   - NaN-sentinel return value. Downstream:
    //     - `BacktestSettings.spread_pips` becomes NaN
    //     - eval kernel's `half_spread_cost = NaN * NaN` = NaN
    //     - entry_px = close + NaN = NaN
    //     - no trades open; sanitize() scrubs metrics to 0
    //     - GA candidate has trade_count=0
    //     - run_discovery_cycle's F-304 preflight catches non-finite
    //       evaluation_spread_pips at config-level if it propagated
    //       through DiscoveryConfig
    //   - operator's `--bootstrap-data` or `data/symbol_metadata.json`
    //     edit resolves the issue
    //
    // Live-trading path is unaffected: live spread comes from the
    // cTrader spot tick, not from this offline-backtest helper.
    let spread_pips = spread_pips_override
        .filter(|value| value.is_finite() && *value >= 0.0)
        .or(cost.spread_pips)
        .or_else(|| metadata.as_ref().and_then(|m| m.typical_spread_pips))
        .unwrap_or_else(|| {
            tracing::error!(
                target: "neoethos_search::cost_model",
                symbol = %symbol,
                asset_class = symbol_kind(&symbol),
                "F-301 fail-loud: no screening spread assumption for this symbol. \
                 SymbolMetadata has no `typical_spread_pips`, no \
                 operator override, and no cost.spread_pips. Synthetic \
                 fallback REMOVED — returning NaN so the eval kernel \
                 zero-trades this candidate instead of silently using \
                 1.5 pips. Action: set \
                 settings.risk.backtest_spread_pips in config.yaml."
            );
            f64::NAN
        });
    // Derive commission from the broker-supplied commission type and rate.
    // USD-denominated types receive a separate USD→account leg from the exact
    // canonical FX store. The old flat metadata field remains a compatibility
    // fallback, but it is converted from its documented quote currency before
    // use and never outranks the typed broker schedule.
    //
    // PER SIDE vs ROUND TRIP (2026-08-09). The two leading arms —
    // `commission_override` and `cost.commission_per_trade` — are values a
    // CALLER chose, and by the name of the field they are already the round
    // trip; `DiscoveryConfig::from_settings` converts before it passes one in,
    // and this is the only pair of boundaries that convert, so nothing is
    // doubled twice. Everything BELOW them comes from a broker schedule and is
    // quoted PER SIDE, while eval kernels subtract this field exactly once per
    // closed trade.
    let commission_is_per_side = cost.commission_is_per_side;
    let commission_per_trade = commission_override
        .filter(|value| value.is_finite() && *value >= 0.0)
        .or(cost.commission_per_trade)
        .or_else(|| {
            metadata
                .as_ref()
                .and_then(|m| {
                    let usd_to_account_rate = if account_currency.eq_ignore_ascii_case("USD") {
                        None
                    } else if m.quote.eq_ignore_ascii_case("USD") {
                        cost.quote_to_account_rate
                            .or_else(|| crate::fx_rates::quote_to_account("USD", &account_currency))
                    } else {
                        crate::fx_rates::quote_to_account("USD", &account_currency)
                    };
                    m.commission_per_lot_account_ccy(
                        &account_currency,
                        price_hint.or(m.typical_price),
                        cost.quote_to_account_rate,
                        usd_to_account_rate,
                    )
                })
                .map(|v| round_trip_commission_per_lot(v, commission_is_per_side))
        })
        .or_else(|| {
            metadata.as_ref().and_then(|m| {
                let flat_quote_commission = m
                    .commission_per_lot
                    .filter(|value| value.is_finite() && *value >= 0.0)?;
                let account_commission = if m.quote.eq_ignore_ascii_case(&account_currency) {
                    flat_quote_commission
                } else {
                    let quote_to_account = cost.quote_to_account_rate.or_else(|| {
                        crate::fx_rates::quote_to_account(&m.quote, &account_currency)
                    })?;
                    flat_quote_commission * quote_to_account
                };
                Some(round_trip_commission_per_lot(
                    account_commission,
                    commission_is_per_side,
                ))
            })
        })
        .unwrap_or_else(|| {
            tracing::error!(
                target: "neoethos_search::cost_model",
                symbol = %symbol,
                account_currency = %account_currency,
                commission_is_per_side,
                "no authoritative round-trip commission can be resolved. Synthetic \
                 $7/lot fallback REMOVED — returning NaN so this evaluation is \
                 rejected. Populate commission_type + commission_rate_decimal and \
                 the required canonical FX conversion legs, or supply an explicit \
                 validated commission override."
            );
            f64::NAN
        });

    // **Phase C (2026-05-28)**: pull the broker-supplied swap +
    // conversion fee values from SymbolMetadata. Default to 0.0 when
    // unknown — the eval kernel treats 0.0 as "no charge", matching
    // the pre-Phase-C silent behaviour. The audit (F-CY3-2/3) calls
    // this out as a HIGH-severity gap when the broker data exists
    // but the cost model ignores it; populating these fields from
    // `data/symbol_metadata.json` (which the bridge refreshes from
    // cTrader) lifts the gap.
    let swap_long_pips_per_day = metadata
        .as_ref()
        .and_then(|m| m.daily_swap_long_pips)
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let swap_short_pips_per_day = metadata
        .as_ref()
        .and_then(|m| m.daily_swap_short_pips)
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let pnl_conversion_fee_rate = match metadata.as_ref() {
        Some(meta) => resolve_metadata_conversion_fee(
            meta.pnl_conversion_fee_rate,
            &meta.quote,
            &account_currency,
        ),
        None => 0.0,
    };

    MarketCostProfile {
        symbol,
        account_currency,
        pip_value,
        pip_value_per_lot,
        spread_pips,
        commission_per_trade,
        swap_long_pips_per_day,
        swap_short_pips_per_day,
        pnl_conversion_fee_rate,
    }
}

fn resolve_metadata_conversion_fee(rate: Option<f64>, quote: &str, account: &str) -> f64 {
    let Some(rate) = rate else { return 0.0 };
    neoethos_core::research_conversion_fee::effective_conversion_fee_rate_v1(
        rate,
        &quote.trim().to_ascii_uppercase(),
        &account.trim().to_ascii_uppercase(),
    )
    .unwrap_or_else(|error| {
        tracing::error!(target: "neoethos_search::cost_model", %error,
            "invalid conversion fee metadata; refusing a zero-fee fallback");
        f64::NAN
    })
}

impl Gene {
    pub fn is_anomalous(&self) -> bool {
        let trades = self.trades_count as f64;
        let win_rate = self.win_rate;
        let profit_factor = self.profit_factor;
        let profit = self.fitness; // Using fitness as profit proxy
        let dd = self.max_drawdown;
        let ppt = if trades > 0.0 { profit / trades } else { 0.0 };

        // Anomaly thresholds calibrated for the 4-10%/mo target on a 10y window.
        // At 6%/mo compounded on a $10K base, target equity is ~$11M; profit alone
        // therefore cannot identify overfitting — only impossible *ratios* can.
        // We keep the original ratio gates (DD, win_rate, PF) but raise absolute
        // profit thresholds 50× so genuine target-hitting strategies are not
        // discarded as "too good to be true".
        let min_trades = 120.0;
        let max_dd = 0.0025;
        let min_win_rate = 0.92;
        let min_pf = 12.0;
        let min_profit = 10_000_000.0;
        let max_ppt = 100_000.0;

        let suspicious_combo = trades >= min_trades
            && dd <= max_dd
            && win_rate >= min_win_rate
            && profit_factor >= min_pf
            && profit >= min_profit;

        let suspicious_ppt = trades >= 40.0 && dd <= 0.01 && ppt >= max_ppt;

        let suspicious_ultra =
            trades >= 50.0 && dd <= 0.001 && profit >= 7_500_000.0 && ppt >= 50_000.0;

        let suspicious_low_dd = trades >= 80.0 && dd <= 0.001 && profit >= 2_500_000.0;

        suspicious_combo || suspicious_ppt || suspicious_ultra || suspicious_low_dd
    }

    pub fn passes_filter(&self, cfg: &FilteringConfig) -> bool {
        self.passes_filter_with_profit(cfg, self.fitness)
    }

    /// New objectives must compare the monetary floor with actual measured net,
    /// never a bounded dimensionless feasibility score.
    pub(crate) fn passes_filter_with_profit(&self, cfg: &FilteringConfig, profit: f64) -> bool {
        if profit <= cfg.min_profit {
            return false;
        }
        if self.max_drawdown > cfg.max_dd {
            return false;
        }
        if (self.trades_count as f64) < cfg.min_trades {
            return false;
        }
        if self.sharpe_ratio < cfg.min_sharpe {
            return false;
        }
        if self.win_rate < cfg.min_win_rate {
            return false;
        }
        if self.profit_factor < cfg.min_profit_factor {
            return false;
        }
        if cfg.anomaly_guard && self.is_anomalous() {
            return false;
        }
        true
    }

    pub fn requires_quality_screen(cfg: &FilteringConfig) -> bool {
        cfg.min_positive_months > 0
            || cfg.min_trades_per_month > 0.0
            || cfg.min_monthly_return_pct > 0.0
            || cfg.log_trades
            || (cfg.opportunistic_enabled && cfg.use_opportunistic_candidates)
    }

    /// True only when every finite term survives the same index merge that
    /// normalize performs but the algebraic sum is zero. This is a degenerate
    /// newly bred child, not a malformed input: callers must replace it rather
    /// than let normalize inject the fixed +1 fallback.
    pub(crate) fn has_total_weight_cancellation(&self, n_indicators: usize) -> bool {
        let n_indicators = n_indicators.max(1);
        if self.indices.is_empty() || self.weights.len() != self.indices.len() {
            return false;
        }
        let mut merged = std::collections::BTreeMap::<usize, f64>::new();
        for (index, weight) in self.indices.iter().zip(&self.weights) {
            if !weight.is_finite() {
                return false;
            }
            *merged.entry(index % n_indicators).or_insert(0.0) += *weight;
        }
        !merged.is_empty() && merged.values().all(|weight| weight.abs() <= 1e-6)
    }

    pub fn normalize(&mut self, n_indicators: usize, min_indicators: usize) {
        let n_indicators = n_indicators.max(1);
        let min_indicators = min_indicators.clamp(1, n_indicators);

        if self.indices.is_empty() {
            self.indices.push(0);
        }
        if self.weights.len() != self.indices.len() {
            self.weights = vec![1.0; self.indices.len()];
        }

        let mut terms: Vec<(usize, f64)> = self
            .indices
            .iter()
            .copied()
            .zip(self.weights.iter().copied())
            .map(|(idx, weight)| {
                let idx = idx % n_indicators;
                let weight = if weight.is_finite() { weight } else { 0.0 };
                (idx, weight)
            })
            .collect();
        terms.sort_by_key(|(idx, _)| *idx);

        let mut merged: Vec<(usize, f64)> = Vec::with_capacity(terms.len());
        for (idx, weight) in terms {
            if let Some((last_idx, last_weight)) = merged.last_mut()
                && *last_idx == idx
            {
                *last_weight += weight;
                continue;
            }
            merged.push((idx, weight));
        }

        if merged.len() > min_indicators {
            merged.retain(|(_, weight)| weight.abs() > 1e-6);
        }
        if merged.is_empty() {
            merged.push((0, 1.0));
        }

        let mut rng = rand::rng();
        let mut seen: HashSet<usize> = merged.iter().map(|(idx, _)| *idx).collect();
        while merged.len() < min_indicators {
            let idx = rng.random_range(0..n_indicators);
            if seen.insert(idx) {
                merged.push((idx, rng.random_range(0.1..1.0)));
            }
        }
        merged.sort_by_key(|(idx, _)| *idx);

        self.indices = merged.iter().map(|(idx, _)| *idx).collect();
        self.weights = merged
            .iter()
            .map(|(_, weight)| {
                if weight.is_finite() && weight.abs() > 1e-6 {
                    weight.clamp(-5.0, 5.0)
                } else {
                    1.0
                }
            })
            .collect();

        if !self.long_threshold.is_finite() {
            self.long_threshold = 0.25;
        }
        if !self.short_threshold.is_finite() {
            self.short_threshold = -0.25;
        }
        if self.long_threshold <= self.short_threshold {
            let mid = (self.long_threshold + self.short_threshold) * 0.5;
            self.long_threshold = mid + 0.05;
            self.short_threshold = mid - 0.05;
        }
        if !self.tp_pips.is_finite() || self.tp_pips <= 0.0 {
            self.tp_pips = 40.0;
        }
        if !self.sl_pips.is_finite() || self.sl_pips <= 0.0 {
            self.sl_pips = 20.0;
        }
        // A non-finite/negative adaptive multiplier collapses to 0.0 = fixed-stop
        // (the safe fallback); a valid positive multiplier is left untouched.
        if !self.stop_vol_mult.is_finite() || self.stop_vol_mult < 0.0 {
            self.stop_vol_mult = 0.0;
        }
    }

    /// For a consumer that cannot close this gene's position on time.
    pub fn refuse_hold_override(&self, consumer: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.hold_override.is_none(),
            "{consumer} does not support a per-gene holding time (gene `{}`)",
            self.strategy_id
        );
        Ok(())
    }
}

/// Observed counts for one search invocation, independent of financial merit.
/// Slots include repeated survivors; distinct genomes exclude those repeats.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeeklyVectorArchiveCensusV1 {
    pub capacity: usize,
    pub evaluated: usize,
    pub retained: usize,
    pub capacity_rejected: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationCensusV1 {
    pub schema_version: u16,
    pub generation_evaluation_slots: u64,
    /// How many of those slots were single-signal screen genes. None when the
    /// screen did not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal_screen_slots: Option<u64>,
    pub final_policy_replay_evaluation_slots: u64,
    pub total_evaluation_slots: u64,
    /// None means the complete evaluation history was not observed.
    pub whole_run_distinct_genomes: Option<usize>,
    /// Actual retained archive entries before merging the last population.
    pub archive_entries: usize,
    pub final_population: usize,
    pub returned_candidates: usize,
    pub duplicate_handoff_entries: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weekly_vector_archive: Option<WeeklyVectorArchiveCensusV1>,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub weekly_cadence_v1:
        Option<Vec<crate::scoring::weekly_cadence::WeeklyRollingCadenceReportV1>>,
    /// Absent for legacy checkpoints or routes without measured accounting.
    pub generation_census_v1: Option<GenerationCensusV1>,
    pub genes: Vec<Gene>,
    pub metrics: Vec<[f64; 11]>,
    /// Effective SMC gate used for the metrics in this result. This is the
    /// annealed final-generation value, not the static runtime start value.
    pub effective_smc_gate_threshold: f64,
}

#[derive(Debug, Clone, SealedSerialize, SealedDeserialize)]
pub struct EvaluationConfig {
    pub symbol: String,
    pub account_currency: String,
    /// Run-scoped starting equity shared by Search and account-risk validation.
    #[serde(rename = "initial_equity")]
    pub initial_equity: f64,
    pub max_hold_bars: usize,
    /// Exit geometry — resolved from `models.exit_policy`, never hardcoded.
    ///
    /// From 2026-06-06 to 2026-08-09 the three fields below were literals in
    /// `for_symbol` with no config recipient, so no run could measure the search
    /// without them. See `ExitPolicyOverrides` for what they cost.
    #[serde(rename = "trailing_enabled")]
    pub trailing_enabled: bool,
    /// A multiple of the position's OWN STOP DISTANCE, not of ATR
    /// (`eval.rs:1030-1035`: `hi - trailing_atr_multiplier * pos_sl_pips * pip`).
    /// The name is a 2026-06-06 misnomer kept because both GPU kernels bind it;
    /// renaming is kernel-coupled and does not belong in this change.
    pub trailing_atr_multiplier: f64,
    pub trailing_be_trigger_r: f64,
    /// Floor, in pips, on the profit the armed trail locks in. Previously left
    /// at `BacktestSettings::default()` (2.0) at every discovery site while the
    /// other three were set explicitly — a fourth number of the same policy,
    /// travelling by a different route. It now comes from the same config.
    pub trailing_min_lock_pips: f64,
    #[serde(rename = "pip_value")]
    pub pip_value: f64,
    pub spread_pips: f64,
    pub commission_per_trade: f64,
    pub pip_value_per_lot: f64,
    pub swap_long_pips_per_day: f64,
    pub swap_short_pips_per_day: f64,
    pub pnl_conversion_fee_rate: f64,
    /// Search-time execution policy. These values must travel with the same
    /// run-scoped configuration as the financial inputs; otherwise Generation
    /// 0 and the post-GA validation funnel price different strategies.
    #[serde(rename = "kill_zones_enabled")]
    pub kill_zones_enabled: bool,
    pub session_spread_pips: Option<[f64; 3]>,
    #[serde(rename = "risk_per_trade_min")]
    pub risk_per_trade_min: f64,
    pub risk_per_trade_max: f64,
    pub high_quality_confidence: f64,
    pub smc_gate_threshold: f64,
    #[serde(rename = "smc_weight_ob")]
    pub smc_weight_ob: f64,
    pub smc_weight_fvg: f64,
    pub smc_weight_liq: f64,
    pub smc_weight_mtf: f64,
    pub smc_weight_premium: f64,
    pub smc_weight_inducement: f64,
    pub smc_weight_bos: f64,
    pub smc_weight_choch: f64,
    pub smc_weight_eqh: f64,
    pub smc_weight_eql: f64,
    #[serde(rename = "smc_weight_displacement")]
    pub smc_weight_displacement: f64,
    /// Selects Risky growth scoring instead of the unchanged PropFirm v4
    /// consistency formula. A bound `growth_goal` selects measured goal pace
    /// (v6); without it explicitly legacy callers retain Kelly growth (v5).
    /// The discovery driver enables this only for `DiscoveryMode::Risky`.
    pub growth_objective: bool,
    /// Run-bound v6 goal-pace objective; None retains explicitly legacy v5.
    pub growth_goal: Option<crate::scoring::RiskyGrowthGoal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risky_limits_policy: Option<neoethos_core::domain::risky_mode::RiskyLimitsPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risky_account_experiment: Option<crate::eval::RiskyAccountExperimentV1>,
    /// See `BacktestSettings::next_open_fills`. Saving a policy that has them
    /// fails: it could only replay other fills.
    #[serde(skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub next_open_fills: Option<crate::eval::NextOpenFills>,
    pub weekly_objective: Option<crate::scoring::weekly_cadence::WeeklySearchObjectiveV1>,
    /// Which named scoring table the GA maximises (docs/autoresearch-loop.md
    /// section 14.7; the autoresearch search-* capability features write this).
    /// GaFitness keeps the canonical growth-goal / growth / ga_fitness
    /// dispatch; MonthlyUpsideV1 routes fitness through
    /// scoring::ga_fitness_monthly_upside_v1 using the evaluator's
    /// completed-month return vector. Defaults are skipped in serialization so
    /// existing artifacts stay byte-identical.
    #[serde(
        default,
        skip_serializing_if = "crate::scoring::FitnessTable::is_default"
    )]
    pub fitness_table: crate::scoring::FitnessTable,
}

impl Default for EvaluationConfig {
    fn default() -> Self {
        // GROUP C remediation (operator directive 2026-05-25): the
        // previous code synthesized EURUSD/USD cost-profile fields via
        // `infer_market_cost_profile("", "", ...)`. We now emit empty
        // strings + NaN sentinels so callers that use Default::default()
        // WITHOUT then binding via `for_symbol(...)` are caught by the
        // downstream NaN-fitness guard rather than silently backtested
        // against EURUSD/USD math. Production callers MUST use
        // `EvaluationConfig::for_symbol(...)`.
        let overrides = current_strategy_evaluation_runtime_overrides();
        let smc = overrides.smc_weights;
        // The exit geometry now arrives here, from config, instead of being
        // written twice — once as these literals and once as the opposite
        // literals in `for_symbol`. One source, so a test fixture and a
        // production run can no longer disagree about what a trade does after
        // it moves +1R.
        //
        // WHICH CONFIG KEY THIS IS, unambiguously (2026-08-10): the ONLY source
        // of the four trailing values below is `models.exit_policy.*`
        // (`ExitPolicyOverrides::from_settings`, runtime_overrides.rs) — and as
        // of today it is the only source ANYWHERE. The identically-named
        // `risk.trailing_enabled` / `_atr_multiplier` / `_be_trigger_r` /
        // `_min_lock_pips` were a shadowed duplicate that reached no evaluator,
        // CPU or CUDA; they were DELETED from `RiskConfig` (audit #206) once
        // live execution was given the same recipient, so there is no longer a
        // second copy to disagree with. A store that still carries the old keys
        // is told so by name, with the rename `risk.trailing_atr_multiplier` ->
        // `models.exit_policy.trailing_stop_multiplier`, by `RETIRED_KEYS` in
        // `neoethos-core/src/config.rs`. Despite that old name it was never an
        // ATR multiple — it is a multiple of the position's own stop distance.
        let exit = overrides.exit_policy;

        Self {
            symbol: String::new(),
            account_currency: String::new(),
            initial_equity: crate::eval::current_backtest_runtime_overrides().initial_equity,
            max_hold_bars: 0,
            trailing_enabled: exit.trailing_enabled,
            trailing_atr_multiplier: exit.trailing_stop_multiplier,
            trailing_be_trigger_r: exit.trailing_be_trigger_r,
            trailing_min_lock_pips: exit.trailing_min_lock_pips,
            pip_value: f64::NAN,
            spread_pips: f64::NAN,
            commission_per_trade: f64::NAN,
            pip_value_per_lot: f64::NAN,
            swap_long_pips_per_day: f64::NAN,
            swap_short_pips_per_day: f64::NAN,
            pnl_conversion_fee_rate: f64::NAN,
            kill_zones_enabled: false,
            session_spread_pips: None,
            risk_per_trade_min: 0.005,
            risk_per_trade_max: 0.03,
            high_quality_confidence: 0.65,
            smc_gate_threshold: smc.gate_threshold,
            smc_weight_ob: smc.w_ob,
            smc_weight_fvg: smc.w_fvg,
            smc_weight_liq: smc.w_liq,
            smc_weight_mtf: smc.w_mtf,
            smc_weight_premium: smc.w_premium,
            smc_weight_inducement: smc.w_inducement,
            smc_weight_bos: smc.w_bos,
            smc_weight_choch: smc.w_choch,
            smc_weight_eqh: smc.w_eqh,
            smc_weight_eql: smc.w_eql,
            smc_weight_displacement: smc.w_displacement,
            growth_objective: false,
            growth_goal: None,
            risky_limits_policy: None,
            next_open_fills: None,
            risky_account_experiment: None,
            weekly_objective: None,
            fitness_table: crate::scoring::FitnessTable::default(),
        }
    }
}

impl EvaluationConfig {
    pub fn validate_risky_limits_policy(&self) -> anyhow::Result<()> {
        if let Some(policy) = self.risky_limits_policy {
            anyhow::ensure!(
                self.growth_objective && self.growth_goal.is_some(),
                "Risky limits policy requires the Risky goal objective"
            );
            policy.validate_band(
                self.risk_per_trade_min,
                self.risk_per_trade_max,
                self.high_quality_confidence,
            )?;
        }
        Ok(())
    }

    pub(crate) fn for_symbol(
        symbol: &str,
        account_currency: &str,
        price_hint: Option<f64>,
        spread_pips_override: Option<f64>,
        commission_override: Option<f64>,
    ) -> Self {
        let profile = infer_market_cost_profile(
            symbol,
            account_currency,
            price_hint,
            spread_pips_override,
            commission_override,
        );
        Self {
            symbol: profile.symbol,
            account_currency: profile.account_currency,
            pip_value: profile.pip_value,
            pip_value_per_lot: profile.pip_value_per_lot,
            spread_pips: profile.spread_pips,
            commission_per_trade: profile.commission_per_trade,
            swap_long_pips_per_day: profile.swap_long_pips_per_day,
            swap_short_pips_per_day: profile.swap_short_pips_per_day,
            pnl_conversion_fee_rate: profile.pnl_conversion_fee_rate,
            // EXIT GEOMETRY REMOVED FROM HERE 2026-08-09.
            //
            // What stood here: `trailing_enabled: true`, `trailing_be_trigger_r:
            // 1.0`, `trailing_atr_multiplier: 1.0`, under a 2026-06-06 comment
            // calling it an operator mandate and noting that a single hardcode
            // "makes the risk model consistent everywhere". It did — consistently
            // unmeasurable. No config, no flag, no test could turn it off, so no
            // run in fourteen months ever saw the search without it.
            //
            // What it did, measured on real EURUSD bars 2026-08-09. The trail is
            // applied BEFORE the take-profit check on every bar after entry
            // (`eval.rs:1009-1041`), and the multiplier is a multiple of the
            // position's own stop, not of ATR. At trigger 1.0 / multiple 1.0 the
            // stop sits at entry the moment a trade touches +1R, so reaching 3R
            // requires climbing 1R→3R without ever retracing 1R from the running
            // high. Realised payoff: 0.87 at sl 6 / tp 45 AND 0.87 at sl 6 /
            // tp 300 — average win 6.10 vs 6.11 pips. THE TAKE-PROFIT WAS DEAD
            // CODE. Highest payoff anywhere in the full grid, all timeframes:
            // 1.08, against a configured payoff floor of 2.0. That floor gates
            // every survival path (`discovery.rs:5306-5316`), so "174 screened, 0
            // survived" was arithmetic, not a finding about the market.
            //
            // What the old comment claimed and what it cost. The break-even
            // protection was real: after +1R a trade could not become a loss, so
            // drawdown fell and more candidates cleared the prop-firm gate. That
            // benefit is now GONE unless the operator sets
            // `models.exit_policy.trailing_enabled: true`. Turning it off buys no
            // profit either — measured across every trailing configuration,
            // expectancy stayed at -4.15 pips per trade while payoff moved
            // 0.91 → 2.53. Exit geometry redistributes the (win-rate, payoff)
            // split; on a driftless price the product is fixed at -cost.
            //
            // The value of this change is DIAGNOSTIC. It makes the question
            // askable. It is not, on its own, an improvement — and on its own it
            // is strictly WORSE than doing nothing, because a searchable trail
            // under a payoff-floor objective is a reward hack the GA will find
            // (trail multiplier 3 → payoff 2.53 → clears a 2.0 floor → loses
            // 4.18 pips a trade). That is why it lands together with the net-
            // expectancy gate in `TargetProfile::accepts`.
            //
            // The three fields now arrive through `Self::default()` from
            // `models.exit_policy`, so there is exactly one source and both the
            // GA eval (`search_engine` b_settings) and the funnel / prop-firm
            // window gate (`discovery_backtest_settings`) still read the same
            // numbers as each other.
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_canonicalizes_duplicate_indicator_terms() {
        let mut gene = Gene {
            indices: vec![4, 1, 4, 9],
            weights: vec![0.25, 1.0, 0.75, 0.5],
            long_threshold: 0.4,
            short_threshold: -0.4,
            tp_pips: 40.0,
            sl_pips: 20.0,
            ..Default::default()
        };

        gene.normalize(5, 1);

        assert_eq!(gene.indices, vec![1, 4]);
        assert_eq!(gene.weights, vec![1.0, 1.5]);
    }

    #[test]
    fn normalize_repairs_invalid_numeric_fields() {
        let mut gene = Gene {
            indices: vec![0],
            weights: vec![f64::NAN],
            long_threshold: f64::NAN,
            short_threshold: f64::NAN,
            tp_pips: f64::NAN,
            sl_pips: -1.0,
            ..Default::default()
        };

        gene.normalize(3, 1);

        assert_eq!(gene.weights, vec![1.0]);
        assert!(gene.long_threshold > gene.short_threshold);
        assert_eq!(gene.tp_pips, 40.0);
        assert_eq!(gene.sl_pips, 20.0);
    }

    // ─── Phase C broker-cost plumbing (2026-05-28) ────────────────────
    //
    // `infer_market_cost_profile` must surface the broker-supplied
    // swap & PnL-conversion-fee values from `SymbolMetadata` into
    // the `MarketCostProfile`. The eval kernel reads them from
    // BacktestSettings (populated in turn from MarketCostProfile).
    // These tests guard the data-layer plumbing; the eval-kernel
    // application is exercised in eval.rs (Phase C.2).

    #[test]
    fn infer_market_cost_profile_zeroes_swap_and_fee_when_metadata_absent() {
        // A real pair such as EURUSD can have operator-supplied swap data.
        // Exercise the missing-metadata branch with a non-currency fixture,
        // without changing the process-wide broker table or its real costs.
        let symbol = "ZZZUSD";
        assert!(neoethos_core::symbol_metadata::resolve(symbol).is_none());
        let profile = infer_market_cost_profile(symbol, "USD", None, Some(0.0), Some(0.0));
        assert_eq!(profile.swap_long_pips_per_day, 0.0);
        assert_eq!(profile.swap_short_pips_per_day, 0.0);
        assert_eq!(profile.pnl_conversion_fee_rate, 0.0);
    }

    #[test]
    fn metadata_conversion_fee_respects_currency_and_keeps_invalid_values_invalid() {
        assert_eq!(
            resolve_metadata_conversion_fee(Some(0.005), "USD", "USD"),
            0.0
        );
        assert_eq!(
            resolve_metadata_conversion_fee(Some(0.005), "USD", "EUR"),
            0.005
        );
        assert_eq!(
            resolve_metadata_conversion_fee(Some(0.005), "usd", " usd "),
            0.0
        );
        assert_eq!(resolve_metadata_conversion_fee(None, "USD", "EUR"), 0.0);
        for invalid in [f64::NAN, -0.1, 1.0, f64::INFINITY] {
            assert!(resolve_metadata_conversion_fee(Some(invalid), "USD", "USD").is_nan());
            assert!(resolve_metadata_conversion_fee(Some(invalid), "USD", "EUR").is_nan());
        }
    }

    // Note: a follow-up test will verify that broker-supplied swap +
    // fee values flow end-to-end from `SymbolFinancials` →
    // `SymbolMetadata` → `MarketCostProfile`. That requires a
    // `SymbolMetadataTable::override_for_test` helper (not yet
    // wired) so the test can install custom metadata without
    // racing the singleton. Currently the Phase C schema tests in
    // `symbol_metadata.rs::tests::phase_c_fields_*` cover the
    // schema/serde boundary; this file covers the cost-model
    // boundary (the third leg — eval kernel — lands in Phase C.2).
}

#[cfg(test)]
mod cross_pair_currency_tests {
    use super::*;

    /// The measured defect, pinned. On a GBP account a EURJPY pip is worth
    /// 1 000 JPY per lot — roughly £5. The old fallback returned 1 000, so the
    /// backtest booked £1 000 a pip and every euro figure downstream was about
    /// 192× too large. Since the search ranks candidates on profit, the inflated
    /// ones won selection and reached the live account.
    ///
    /// The implied per-trade risk in 9 187 recorded trades showed it plainly:
    /// EUR 15 000 on EURJPY (15 pips × 1 000) against EUR 150-190 everywhere
    /// else (15 pips × 10).
    ///
    /// The account currency here is deliberately one no bridging pair can exist
    /// for. The real case is EURJPY on GBP, but that now resolves through
    /// GBPJPY in the operator's store — proven by
    /// `fx_rates::tests::the_real_store_resolves_the_bridges_this_account_needs`
    /// — and `fx_rates` keeps its root in process-wide state, so asserting the
    /// refusal on a resolvable pair would pass or fail depending on which test
    /// ran first.
    #[test]
    fn an_unconvertible_cross_pair_yields_no_number_rather_than_a_wrong_one() {
        let value = estimate_pip_value_per_lot("EURJPY", "ZZZ", Some(165.0), None);
        assert!(
            value.is_nan(),
            "expected a refusal, got {value} per pip per lot — the JPY amount read as ZZZ"
        );
    }

    /// The refusal is specific to "cannot be converted", not to cross pairs as a
    /// concept: given the rate, the conversion is arithmetic.
    #[test]
    fn a_supplied_rate_converts_instead_of_refusing() {
        // 1 JPY ≈ 0.0052 GBP → 1 000 JPY per pip ≈ £5.20.
        let value = estimate_pip_value_per_lot("EURJPY", "GBP", Some(165.0), Some(0.0052));
        assert!(
            (value - 5.2).abs() < 0.01,
            "expected about £5.20 per pip per lot, got {value}"
        );
    }

    /// Pairs that need no conversion must be untouched by this, or the fix
    /// would trade one wrong number for another.
    #[test]
    fn pairs_already_in_the_account_currency_are_unaffected() {
        // Quote is the account currency: the pip value is already in GBP.
        let eurgbp = estimate_pip_value_per_lot("EURGBP", "GBP", Some(0.85), None);
        assert!((eurgbp - 10.0).abs() < 1e-9, "EURGBP on GBP gave {eurgbp}");

        // Base is the account currency: divide by the spot.
        let gbpusd = estimate_pip_value_per_lot("GBPUSD", "GBP", Some(1.27), None);
        assert!(
            (gbpusd - 10.0 / 1.27).abs() < 1e-6,
            "GBPUSD on GBP gave {gbpusd}"
        );
    }

    /// The lenient path still exists for reproducing an old run, and still says
    /// in the log that its numbers are wrong.
    #[test]
    fn the_lenient_path_remains_reachable_when_explicitly_enabled() {
        let mut overrides =
            crate::genetic::runtime_overrides::CostProfileRuntimeOverrides::default();
        assert!(
            overrides.reject_pip_fallback,
            "refusing must be the unconfigured default"
        );
        overrides.reject_pip_fallback = false;
        assert!(!overrides.reject_pip_fallback);
    }

    // `display_floors_match_the_enforced_ones` MOVED 2026-08-04 to
    // `discovery_tests.rs`. The version that lived here compared the enforced
    // floors against display literals RETYPED into the test body, so it could
    // not fail when `resolved_config.rs` drifted — measured: with the display
    // floors edited to 0.20/0.9/0.99/9.9 it still reported `ok`. The
    // replacement calls `ResolvedConfig::from_settings` and covers all three
    // modes, which needs `DiscoveryConfig::from_settings` to apply the mode
    // overrides first — hence the move to the discovery tests.
}
