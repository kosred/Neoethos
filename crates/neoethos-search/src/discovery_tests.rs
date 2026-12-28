// GROUP F remediation 2026-05-25: the synthetic 10-bar alternating
// signal + ramp generators were retired in favour of the canonical
// real-data fixture in `neoethos_data::test_fixtures`. The fixture
// is a 100-bar EURUSD M1 sample seeded from a real cTrader Open API
// capture, which gives sample-based tests more realistic warm-up (longest
// indicator window is Hurst-100) and uniform behaviour across the
// workspace. Explicitly labelled synthetic fixtures below cover temporal
// geometry that needs more than those 100 captured bars. See task #224.
use super::*;

// Task #66's ENV_VAR_TEST_LOCK / env_var_test_lock() helper was removed in the
// 2026-06-03 config-consolidation: the discovery tests no longer mutate
// process-global NEOETHOS_BOT_DISCOVERY_* env vars (mode + runtime knobs + the
// prop-firm gate are all config-driven now), so there is nothing to serialise.

use crate::FilteringConfig;

/// GROUP F: route the discovery tests through the canonical EURUSD
/// M1 fixture from `neoethos_data::test_fixtures` instead of the
/// 10-bar synthetic ramp. The fixture's 100-bar window satisfies
/// every indicator warm-up the discovery pipeline runs.
fn sample_feature_frame() -> FeatureFrame {
    neoethos_data::test_fixtures::ctrader_sample_feature_frame()
}

fn sample_ohlcv() -> Ohlcv {
    neoethos_data::test_fixtures::ctrader_sample_ohlcv()
}

fn sample_run_input<'a>(
    features: &'a FeatureFrame,
    ohlcv: &'a Ohlcv,
) -> CanonicalSearchRunInputV2<'a> {
    let anchor = features.provenance().bindings()[0]
        .dataset_identity()
        .clone();
    let receipt = CanonicalSearchInputReceiptV2::from_feature_frame(&anchor, features)
        .expect("canonical search test receipt");
    CanonicalSearchRunInputV2::new_for_test_values(receipt, features, ohlcv)
        .expect("receipt-bound canonical search test input")
}

/// Build the only CPU admission a unit test may use without pretending that
/// this host has completed a physical CUDA inventory. The admission is bound
/// to the exact canonical receipt carried by `features`; production entrypoints
/// still use the real fail-closed device probe.
fn explicit_cpu_research_admission(
    features: &FeatureFrame,
) -> crate::SealedStrictDiscoveryDeviceAdmissionV1 {
    let anchor = features.provenance().bindings()[0]
        .dataset_identity()
        .clone();
    let receipt = CanonicalSearchInputReceiptV2::from_feature_frame(&anchor, features)
        .expect("canonical explicit-CPU discovery-test receipt");
    let assumption_source_sha256 = "a".repeat(64);
    let contract = crate::CanonicalTrendbarResearchExecutionContractV3::new(
        receipt,
        crate::CanonicalTrendbarResearchCostAssumptionsV2 {
            symbol: "EURUSD",
            account_currency: "USD",
            assumption_source_id: "neoethos.test.discovery.explicit-cpu.v1",
            assumption_source_sha256: &assumption_source_sha256,
            pip_size: 0.0001,
            pip_value_per_lot: 10.0,
            full_spread_pips_assumption: 1.2,
            slippage_pips_per_fill_assumption: 0.1,
            commission_account_per_lot_per_fill_assumption: 3.5,
            swap_long_pips_per_day: -0.2,
            swap_short_pips_per_day: -0.1,
            pnl_conversion_fee_rate: 0.0,
        },
    )
    .expect("valid explicit-CPU discovery-test contract");
    crate::SealedStrictDiscoveryDeviceAdmissionV1::from_explicit_canonical_cpu_research_v1(
        &contract,
    )
    .expect("sealed explicit-CPU discovery-test admission")
}

fn sample_search_input_receipt() -> CanonicalSearchInputReceiptV2 {
    let features = sample_feature_frame();
    let anchor = features.provenance().bindings()[0]
        .dataset_identity()
        .clone();
    CanonicalSearchInputReceiptV2::from_feature_frame(&anchor, &features)
        .expect("canonical search test receipt")
}

fn sample_discovery_selection_scope() -> CanonicalSearchArtifactScopeV2 {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    CanonicalSearchArtifactScopeV2::from_run_input(
        CanonicalSearchWindowRoleV1::DiscoveryInput,
        &input,
    )
    .expect("canonical full discovery test scope")
}

fn sample_split_search_scopes() -> (
    CanonicalSearchInputReceiptV2,
    CanonicalSearchArtifactScopeV2,
    CanonicalSearchArtifactScopeV2,
) {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    // Retain explicitly legacy two-way diagnostics for compatibility/refusal tests.
    let selection_scope = CanonicalSearchArtifactScopeV2::from_run_input_range(
        CanonicalSearchWindowRoleV1::InSample,
        &input,
        0..80,
    )
    .unwrap();
    let holdout_scope = CanonicalSearchArtifactScopeV2::from_run_input_range(
        CanonicalSearchWindowRoleV1::Holdout,
        &input,
        80..100,
    )
    .unwrap();
    (input.receipt().clone(), selection_scope, holdout_scope)
}

fn sample_split_search_values() -> (
    CanonicalSearchInputReceiptV2,
    CanonicalSearchArtifactScopeV2,
    CanonicalSearchArtifactScopeV2,
    FeatureFrame,
    Ohlcv,
) {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    // Existing two-way diagnostic fixtures are not final-tested V6 exports.
    let selection_scope = CanonicalSearchArtifactScopeV2::from_run_input_range(
        CanonicalSearchWindowRoleV1::InSample,
        &input,
        0..80,
    )
    .unwrap();
    let holdout =
        ScopedDiscoveryInput::owned_range(&input, CanonicalSearchWindowRoleV1::Holdout, 80..100)
            .unwrap();
    (
        input.receipt().clone(),
        selection_scope,
        holdout.scope().clone(),
        holdout.features().clone(),
        holdout.ohlcv().clone(),
    )
}

#[test]
fn holdout_split_stores_exact_contiguous_80_10_10_scopes_and_values() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    let timestamps = ohlcv
        .timestamp
        .as_deref()
        .expect("canonical fixture timestamps");

    assert_eq!(input.ohlcv().len(), 100, "fixture must remain 100 rows");

    let windows = CanonicalDiscoveryRunInputs::with_holdout(&input)
        .expect("100 rows must produce an exact 80/10/10 split");
    let selection = windows.selection();
    let calibration = windows
        .calibration()
        .expect("separate selection calibration");
    let calibration_window = calibration.scope().evaluated_window();
    let holdout = windows
        .holdout()
        .expect("split discovery input must store holdout evidence");
    let selection_window = selection.scope().evaluated_window();
    let holdout_window = holdout.scope().evaluated_window();

    assert_eq!(
        selection_window.role(),
        CanonicalSearchWindowRoleV1::InSample
    );
    assert_eq!(
        (selection_window.row_start(), selection_window.row_end()),
        (0, 80)
    );
    assert_eq!(selection_window.timestamp_start_ms(), timestamps[0]);
    assert_eq!(selection_window.timestamp_end_ms(), timestamps[79]);
    assert_eq!(holdout_window.role(), CanonicalSearchWindowRoleV1::Holdout);
    assert_eq!(
        (holdout_window.row_start(), holdout_window.row_end()),
        (90, 100)
    );
    assert_eq!(holdout_window.timestamp_start_ms(), timestamps[90]);
    assert_eq!(holdout_window.timestamp_end_ms(), timestamps[99]);

    assert_eq!(selection.scope().receipt(), input.receipt());
    assert_eq!(holdout.scope().receipt(), input.receipt());
    assert_eq!(selection.features().timestamps, features.timestamps[0..80]);
    assert_eq!(
        selection.ohlcv().timestamp.as_deref(),
        Some(&timestamps[0..80])
    );
    assert_eq!(
        calibration_window.role(),
        CanonicalSearchWindowRoleV1::SelectionValidation
    );
    assert_eq!(
        (calibration_window.row_start(), calibration_window.row_end()),
        (80, 90)
    );
    assert_eq!(
        calibration.features().timestamps,
        features.timestamps[80..90]
    );
    assert_eq!(calibration.scope().receipt(), input.receipt());
    assert_eq!(calibration.ohlcv().close, ohlcv.close[80..90]);
    assert_eq!(selection.ohlcv().close, ohlcv.close[..80]);
    assert_eq!(holdout.ohlcv().close, ohlcv.close[90..]);
    assert_eq!(holdout.features().timestamps, features.timestamps[90..100]);
    assert_eq!(
        holdout.ohlcv().timestamp.as_deref(),
        Some(&timestamps[90..100])
    );
}

#[test]
fn holdout_free_input_stores_exact_full_discovery_scope() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    let timestamps = ohlcv
        .timestamp
        .as_deref()
        .expect("canonical fixture timestamps");

    let windows = CanonicalDiscoveryRunInputs::entire(&input)
        .expect("validated canonical input must produce a full discovery scope");
    let selection = windows.selection();
    let window = selection.scope().evaluated_window();

    assert!(windows.holdout().is_none());
    assert_eq!(window.role(), CanonicalSearchWindowRoleV1::DiscoveryInput);
    assert_eq!((window.row_start(), window.row_end()), (0, 100));
    assert_eq!(window.timestamp_start_ms(), timestamps[0]);
    assert_eq!(window.timestamp_end_ms(), timestamps[99]);
    assert_eq!(selection.scope().receipt(), input.receipt());
    assert_eq!(selection.features().timestamps, features.timestamps);
    assert_eq!(selection.ohlcv().timestamp.as_deref(), Some(timestamps));
}

#[test]
fn odd_tail_partition_never_duplicates_or_invents_rows() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    let windows = CanonicalDiscoveryRunInputs::with_holdout_at(&input, 81).unwrap();
    let calibration = windows.calibration().unwrap();
    let final_tail = windows.holdout().unwrap();
    assert_eq!(windows.selection().ohlcv().len(), 81);
    assert_eq!(calibration.ohlcv().len(), 9);
    assert_eq!(final_tail.ohlcv().len(), 10);
    let reassembled = [windows.selection(), calibration, final_tail]
        .into_iter()
        .flat_map(|window| window.ohlcv().close.iter().copied())
        .collect::<Vec<_>>();
    assert!(exact_f64_slice(&reassembled, &ohlcv.close));
    assert!(CanonicalDiscoveryRunInputs::with_holdout_at(&input, 99).is_err());
}

#[test]
fn calibration_and_final_roles_and_timestamp_boundaries_cannot_be_substituted() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    let windows = CanonicalDiscoveryRunInputs::with_holdout(&input).unwrap();
    let selection = windows.selection().scope();
    let calibration = windows.calibration().unwrap().scope();
    let final_tail = windows.holdout().unwrap().scope();
    validate_discovery_scope_pair(&input, selection, Some(calibration), Some(final_tail)).unwrap();
    assert!(
        validate_discovery_scope_pair(&input, selection, Some(final_tail), Some(calibration))
            .is_err()
    );
    assert!(validate_discovery_scope_pair(&input, selection, None, Some(final_tail)).is_err());
    let mislabeled = CanonicalSearchArtifactScopeV2::from_run_input_range(
        CanonicalSearchWindowRoleV1::Holdout,
        &input,
        80..90,
    )
    .unwrap();
    assert!(
        validate_discovery_scope_pair(&input, selection, Some(&mislabeled), Some(final_tail))
            .is_err()
    );
    let mut wire = serde_json::to_value(calibration).unwrap();
    wire["evaluated_window"]["timestamp_end_ms"] = serde_json::json!(features.timestamps[89] - 1);
    let changed: CanonicalSearchArtifactScopeV2 = serde_json::from_value(wire).unwrap();
    assert!(
        validate_discovery_scope_pair(&input, selection, Some(&changed), Some(final_tail)).is_err()
    );
}

#[test]
fn changing_final_prices_does_not_change_selection_or_calibration_values() {
    // Values are explicitly changed in a test fixture, not fabricated production data.
    // The unchanged feature artifact here isolates only the OHLCV partition seam;
    // causality of feature production is covered by Data's separate alignment tests.
    let features = sample_feature_frame();
    let original = sample_ohlcv();
    let mut changed = original.clone();
    for row in 90..100 {
        changed.open[row] *= 2.0;
        changed.high[row] *= 2.0;
        changed.low[row] *= 2.0;
        changed.close[row] *= 2.0;
    }
    let first = sample_run_input(&features, &original);
    let second = sample_run_input(&features, &changed);
    let before = CanonicalDiscoveryRunInputs::with_holdout(&first).unwrap();
    let after = CanonicalDiscoveryRunInputs::with_holdout(&second).unwrap();
    assert!(exact_f64_slice(
        &before.selection().ohlcv().close,
        &after.selection().ohlcv().close
    ));
    assert!(exact_f64_slice(
        &before.calibration().unwrap().ohlcv().close,
        &after.calibration().unwrap().ohlcv().close
    ));
    assert!(!exact_f64_slice(
        &before.holdout().unwrap().ohlcv().close,
        &after.holdout().unwrap().ohlcv().close
    ));
}

#[test]
fn holdout_scope_pair_refuses_swapped_roles() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    let wrong_selection = CanonicalSearchArtifactScopeV2::from_run_input_range(
        CanonicalSearchWindowRoleV1::Holdout,
        &input,
        0..80,
    )
    .expect("valid range");
    let wrong_holdout = CanonicalSearchArtifactScopeV2::from_run_input_range(
        CanonicalSearchWindowRoleV1::InSample,
        &input,
        80..100,
    )
    .expect("valid range");

    let error = validate_discovery_scope_pair(&input, &wrong_selection, None, Some(&wrong_holdout))
        .expect_err("swapped selection/holdout roles must be refused");

    assert!(
        error.to_string().contains("role"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn holdout_scope_pair_refuses_gap_and_overlap() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    let holdout = CanonicalSearchArtifactScopeV2::from_run_input_range(
        CanonicalSearchWindowRoleV1::Holdout,
        &input,
        90..100,
    )
    .expect("valid holdout range");
    let calibration = CanonicalSearchArtifactScopeV2::from_run_input_range(
        CanonicalSearchWindowRoleV1::SelectionValidation,
        &input,
        80..90,
    )
    .unwrap();

    for (name, selection_range) in [("gap", 0..79), ("overlap", 0..81)] {
        let selection = CanonicalSearchArtifactScopeV2::from_run_input_range(
            CanonicalSearchWindowRoleV1::InSample,
            &input,
            selection_range,
        )
        .expect("valid selection range");
        let error =
            validate_discovery_scope_pair(&input, &selection, Some(&calibration), Some(&holdout))
                .expect_err("non-contiguous selection/holdout scopes must be refused");
        assert!(
            error.to_string().contains("contiguous"),
            "{name} produced unexpected error: {error:#}"
        );
    }
}

#[test]
fn holdout_constructor_refuses_empty_or_too_short_windows() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);

    let empty_selection = CanonicalDiscoveryRunInputs::with_holdout_at(&input, 0)
        .expect_err("empty in-sample window must be refused");
    assert!(
        empty_selection.to_string().contains("empty"),
        "unexpected error: {empty_selection:#}"
    );

    let too_short = CanonicalDiscoveryRunInputs::with_holdout_at(&input, 63)
        .expect_err("fewer than 64 in-sample rows must be refused");
    assert!(
        too_short.to_string().contains("at least 64"),
        "unexpected error: {too_short:#}"
    );

    let empty_holdout = CanonicalDiscoveryRunInputs::with_holdout_at(&input, 100)
        .expect_err("missing holdout suffix must be refused");
    assert!(
        empty_holdout.to_string().contains("holdout")
            && empty_holdout.to_string().contains("empty"),
        "unexpected error: {empty_holdout:#}"
    );
}

fn profitable_gene(strategy_id: &str) -> Gene {
    Gene {
        strategy_id: strategy_id.to_string(),
        indices: vec![0],
        weights: vec![1.0],
        long_threshold: 0.5,
        short_threshold: -0.5,
        fitness: 150.0,
        sharpe_ratio: 1.4,
        win_rate: 0.61,
        max_drawdown: 0.04,
        profit_factor: 1.3,
        trades_count: 10,
        consistency: 0.8,
        // A test helper called `profitable_gene` must carry executable exit
        // geometry too. Leaving these at Default::default() (= 0) only made
        // the archived summary look profitable; a real replay quite correctly
        // rejected it before broker-truth validation.
        tp_pips: 40.0,
        sl_pips: 20.0,
        ..Gene::default()
    }
}

fn temp_path(name: &str) -> std::path::PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system time should be after epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("forex-discovery-{name}-{unique}.json"))
}

#[test]
fn empty_portfolio_is_an_explicit_error() {
    let result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: Vec::new(),
        candidates: vec![Gene::default()],
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: Vec::new(),
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };

    let err = ensure_non_empty_portfolio(&result, "EURUSD M1")
        .expect_err("expected empty discovery portfolio to fail");
    let msg = err.to_string();
    // F-343: the message is now an actionable diagnosis. With no funnel
    // profile captured it still names the context + candidate count.
    assert!(msg.contains("no strategies"), "unexpected error: {msg}");
    assert!(msg.contains("EURUSD M1"), "unexpected error: {msg}");
    assert!(msg.contains("1 candidate"), "unexpected error: {msg}");
}

#[test]
fn non_empty_portfolio_is_accepted() {
    let result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![Gene::default()],
        candidates: vec![Gene::default()],
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: Vec::new(),
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };

    ensure_non_empty_portfolio(&result, "EURUSD M1").expect("expected non-empty portfolio to pass");
}

#[test]
fn candidate_truncation_honors_small_explicit_limits() {
    assert_eq!(candidate_truncation_limit(2, 500), 2);
    assert_eq!(candidate_truncation_limit(0, 500), 500);
    assert_eq!(candidate_truncation_limit(500, 2), 2);
    assert_eq!(candidate_truncation_limit(5, 0), 0);
}

#[test]
fn automatic_post_ga_validation_covers_the_returned_archive_not_configured_population() {
    assert_eq!(DiscoveryConfig::default().candidate_count, 0);
    let mut settings = neoethos_core::Settings::default();
    settings.models.prop_search_val_candidates = 0;
    for population in [16, 200, 3206] {
        settings.models.prop_search_population = population;
        let config = DiscoveryConfig::from_settings(&settings);
        assert_eq!(config.candidate_count, 0);
        assert_eq!(
            candidate_truncation_limit(config.candidate_count, 50_000),
            50_000
        );
    }
    settings.models.prop_search_val_candidates = 7;
    let config = DiscoveryConfig::from_settings(&settings);
    assert_eq!(
        candidate_truncation_limit(config.candidate_count, 50_000),
        7
    );
}

fn finalization_milestone_config() -> DiscoveryConfig {
    DiscoveryConfig {
        evaluation_symbol: "EURUSD".to_string(),
        evaluation_account_currency: "USD".to_string(),
        evaluation_spread_pips: 0.0,
        evaluation_commission_per_trade: 0.0,
        mode: DiscoveryMode::Risky,
        // This test isolates milestone ordering and the broker-truth boundary;
        // cost-band, candidate-level stress and the luck test (which refuses a
        // span this short) have their own tests.
        cost_band_pips: None,
        min_deflated_sharpe: 0.0,
        // This ordering/authority fixture must not write trial returns into the
        // repository or user cache; persisted-ledger behavior has separate tests.
        discovery_ledger_enabled: false,
        candidate_count: 2,
        portfolio_size: 2,
        corr_threshold: 0.9,
        min_trades_per_day: 1.0,
        filtering: FilteringConfig {
            min_profit: 1.0,
            min_trades: 1.0,
            min_sharpe: 0.1,
            min_win_rate: 0.5,
            min_profit_factor: 1.01,
            max_dd: 0.2,
            anomaly_guard: false,
            elite_mode: false,
            ..FilteringConfig::default()
        },
        ..DiscoveryConfig::default()
    }
}

fn run_finalization_milestone_fixture(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    config: &DiscoveryConfig,
    candidate_count: usize,
    weekly_objective: Option<crate::scoring::weekly_cadence::WeeklySearchObjectiveV1>,
    fitnesses: Option<(f64, f64)>,
) -> (Result<DiscoveryResult>, Vec<DiscoveryProgress>) {
    let mut config = config.clone();
    config.candidate_count = candidate_count;
    // `profitable_gene` is also a compact artifact fixture and intentionally
    // uses broad +/-0.5 thresholds. The canonical EURUSD sample's first
    // feature is `close_minus_open`, whose real magnitude is much smaller, so
    // those artifact-only thresholds produce no signals at all. Pin this
    // finalization fixtures to two otherwise-identical genes that cross zero.
    // Both must reach candidate WF before any portfolio/correlation selection.
    let mut alpha_1 = profitable_gene("alpha-1");
    alpha_1.long_threshold = 0.0;
    alpha_1.short_threshold = 0.0;
    alpha_1.tp_pips = 1.0;
    alpha_1.sl_pips = 20.0;
    if let Some((fitness_1, _)) = fitnesses {
        alpha_1.fitness = fitness_1;
    }
    let mut alpha_2 = profitable_gene("alpha-2");
    alpha_2.long_threshold = 0.0;
    alpha_2.short_threshold = 0.0;
    alpha_2.tp_pips = 1.0;
    alpha_2.sl_pips = 20.0;
    if let Some((_, fitness_2)) = fitnesses {
        alpha_2.fitness = fitness_2;
    }
    let candidates = vec![alpha_1, alpha_2];
    let mut signal_config =
        config.evaluation_config_with_smc_gate(ohlcv.close.last().copied(), 0.75);
    signal_config.weekly_objective = weekly_objective;
    let (candidate_signals, candidate_confidences): (Vec<_>, Vec<_>) = candidates
        .iter()
        .map(|gene| {
            signals_and_confidence_for_gene_full(features, ohlcv, gene, &signal_config)
                .expect("milestone fixture signal synthesis")
        })
        .unzip();
    assert!(
        candidate_signals
            .iter()
            .all(|signals| signals.iter().any(|signal| *signal != 0)),
        "milestone genes must reach the min-trades screen"
    );
    assert_eq!(
        candidate_signals[0], candidate_signals[1],
        "the milestone fixtures must give both genes identical signals"
    );
    // This direct-finalization fixture has no preceding GA. Supply measured
    // metrics from these exact genes/values/settings, paired in the same order,
    // and the timestamps of that same window rather than invented GA scores.
    let resolver = GeneEvalSettingsResolver::for_slice(
        &config,
        candidates.iter(),
        &ohlcv.high,
        &ohlcv.low,
        &ohlcv.close,
    )
    .expect("milestone fixture evaluation settings");
    let (months, days) = month_day_indices(&features.timestamps);
    let candidate_metrics = candidates
        .iter()
        .zip(candidate_signals.iter().zip(&candidate_confidences))
        .map(|(gene, (signals, confidences))| {
            crate::eval::evaluate_strategy_with_confidence_and_ledger_core(
                &ohlcv.close,
                &ohlcv.high,
                &ohlcv.low,
                signals,
                confidences,
                &months,
                &days,
                &features.timestamps,
                &resolver.settings_for_gene(gene),
                None,
                None,
            )
            .expect("milestone fixture measured candidate metrics")
            .0
        })
        .collect();
    drop(resolver);
    let mut progress_events = Vec::new();
    let input = sample_run_input(features, ohlcv);
    let selection_scope = CanonicalSearchArtifactScopeV2::from_run_input(
        CanonicalSearchWindowRoleV1::DiscoveryInput,
        &input,
    )
    .expect("canonical full discovery test scope");
    let strict_device_admission = explicit_cpu_research_admission(features);
    let population_execution_run =
        crate::population_execution_evidence_v1::begin_exact_population_execution_run_v1(
            strict_device_admission,
            &selection_scope,
            features,
            ohlcv,
        )
        .expect("seal milestone fixture population evidence");

    let mut funnel = crate::funnel_profile::FunnelProfile::new("EURUSD", "M1");
    let result = finalize_candidates_with_progress(
        candidates,
        candidate_metrics,
        &signal_config,
        &features.timestamps,
        features,
        ohlcv,
        input.receipt(),
        &selection_scope,
        None,
        None,
        None,
        "fnv64:0123456789abcdef",
        &config,
        0.75,
        features.names.clone(),
        &population_execution_run,
        &mut funnel,
        |event| progress_events.push(event),
    );
    (result, progress_events)
}

#[test]
fn weekly_finalizer_cap_preserves_incoming_ga_order_and_original_index() {
    use crate::scoring::weekly_cadence::{
        WeeklyCadenceContractV1, WeeklySearchLimitsV1, WeeklySearchObjectiveV1,
    };
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let config = finalization_milestone_config();
    let start = *features.timestamps.first().expect("fixture timestamps");
    let end = *features.timestamps.last().expect("fixture timestamps");
    let cadence = WeeklyCadenceContractV1::new(start, end, 21.0).unwrap();
    let limits = WeeklySearchLimitsV1 {
        initial_equity: 10_000.0,
        per_trade_risk_band: (0.005, 0.01),
        max_drawdown: 0.10,
        max_daily_drawdown: 0.05,
        min_trades_per_month: 0.0,
        min_net_profit: 0.0,
        min_net_expectancy: 0.0,
        min_win_rate: 0.0,
        min_profit_factor: 0.0,
    };
    let objective = WeeklySearchObjectiveV1::current(cadence, limits);
    let (result, _events) = run_finalization_milestone_fixture(
        &features,
        &ohlcv,
        &config,
        1,
        Some(objective),
        Some((-1.70425, -0.2146797)),
    );
    let result = result.expect("weekly finalizer fixture");
    assert_eq!(result.candidates.len(), 1);
    assert_eq!(
        result.candidates[0].strategy_id, "alpha-1",
        "weekly order must survive the cap instead of raw-fitness re-sort"
    );
}

fn assert_pre_walkforward_milestones(progress_events: &[DiscoveryProgress]) {
    let ranked = progress_events
        .iter()
        .position(|event| {
            matches!(
                event,
                DiscoveryProgress::CandidatesRanked { candidate_count, truncated_to }
                    if *candidate_count == 2 && *truncated_to == 2
            )
        })
        .expect("both candidates must be ranked");
    let filtered = progress_events.iter().position(|event| matches!(
        event,
        DiscoveryProgress::CandidatesFiltered { passed_filters, evaluated_candidates, min_trades_required }
            if *passed_filters == 2 && *evaluated_candidates == 2 && *min_trades_required == 1
    )).expect("both candidates must reach the min-trades screen");
    let quality = progress_events.iter().position(|event| matches!(
        event,
        DiscoveryProgress::QualityScreened { strict_passed, opportunistic_passed, evaluated_candidates, .. }
            if *evaluated_candidates == 2 && *strict_passed + *opportunistic_passed == 2
    )).expect("both candidates must pass quality screening");
    let walkforward = progress_events
        .iter()
        .position(|event| {
            matches!(
                event,
                DiscoveryProgress::StageAdvanced {
                    stage: "candidate_walkforward",
                    ..
                }
            )
        })
        .expect("candidate WF must be reached before portfolio selection");
    assert!(ranked < filtered && filtered < quality && quality < walkforward);
}

#[test]
fn finalize_candidates_with_no_wf_windows_returns_only_nonexportable_diagnostics() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let config = finalization_milestone_config();
    assert_eq!(ohlcv.close.len(), 100);
    assert_eq!(config.walkforward_splits, 20);
    assert_eq!(config.embargo_minutes, 120);
    assert!(ohlcv.close.len() / config.walkforward_splits < 80);

    let (result, progress_events) = run_finalization_milestone_fixture(
        &features,
        &ohlcv,
        &config,
        config.candidate_count,
        None,
        None,
    );
    let result = result.expect("no eligible WF window yields non-exportable diagnostics");
    assert_pre_walkforward_milestones(&progress_events);
    assert!(result.validation_gates.fallback_mode);
    assert!(!result.validation_gates.walkforward_passed);
    assert!(!result.validation_gates.cpcv_passed);
    assert!(!result.validation_gates.is_portfolio_export_ready());
    assert!(result.canonical_backtest_artifacts.is_empty());
    assert!(result.walkforward_validation_artifacts.is_empty());
    assert!(result.forward_test_validation_artifacts.is_empty());
    assert!(result.prop_firm_validation_artifacts.is_empty());
    let census = result
        .funnel_profile
        .as_ref()
        .and_then(|funnel| funnel.candidate_census.as_ref())
        .expect("diagnostic result must retain its actual coverage");
    assert_eq!(census.quality_evaluated, 2);
    assert_eq!(census.walkforward_tested, 0);
    assert_eq!(census.walkforward_passed, 0);
    assert_eq!(census.walkforward_failed, 0);
    assert_eq!(census.walkforward_not_tested, 2);
    assert_eq!(census.portfolio_selected, 0);
    assert!(progress_events.iter().any(|event| matches!(
        event,
        DiscoveryProgress::PortfolioSelected {
            portfolio_size: 0,
            rejected_by_correlation: 0,
            target_portfolio: 2
        }
    )));
    let path = temp_path("no-wf-diagnostic-must-not-export");
    let error = save_portfolio_json(&path, &result)
        .expect_err("diagnostic fallback must not export as a validated portfolio");
    assert!(error.to_string().contains("walkforward_passed"));
    assert!(!path.exists());
}

#[test]
fn finalize_candidates_emits_selection_milestones_before_broker_truth_refusal() {
    // These 600 rows are SYNTHETIC, UNVERIFIED test values, not a larger broker
    // capture. The existing fixture constructor explicitly marks that identity.
    // They only make a real temporal validation window eligible; no historical
    // financial-authority context is installed by the fixture's CPU admission.
    let n = 600;
    let timestamps = neoethos_data::test_fixtures::canonical_test_timestamps(n);
    let close = (0..n)
        .map(|row| 1.1000 + row as f64 * 0.00005)
        .collect::<Vec<_>>();
    let ohlcv = Ohlcv {
        timestamp: Some(timestamps.clone()),
        open: close.iter().map(|price| price - 0.00005).collect(),
        high: close.iter().map(|price| price + 0.0002).collect(),
        low: close.iter().map(|price| price - 0.0001).collect(),
        close,
        volume: Some(vec![1.0; n]),
    };
    let data =
        ndarray::Array2::from_shape_fn((n, 1), |(row, _)| ohlcv.close[row] - ohlcv.open[row]);
    let features = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
        timestamps.clone(),
        vec!["synthetic_close_minus_open".to_string()],
        data,
    )
    .expect("explicitly unverified synthetic temporal fixture");
    let expected_identity = neoethos_data::CanonicalDatasetIdentity::external(
        "embedded-ctrader-fixture-unverified",
        "EURUSD",
        neoethos_data::CanonicalTimeframe::M1,
        neoethos_data::BarTimestampConvention::BarOpen,
    )
    .expect("unverified fixture identity");
    assert_eq!(
        features.provenance().bindings()[0].dataset_identity(),
        &expected_identity
    );
    assert_eq!(
        features.provenance().bindings()[0].manifest_schema_id(),
        "neoethos.embedded-test-fixture.v1"
    );
    let config = DiscoveryConfig {
        walkforward_splits: 1,
        ..finalization_milestone_config()
    };
    assert_eq!(config.embargo_minutes, 120);
    assert!(
        timestamps
            .windows(2)
            .all(|pair| pair[1] - pair[0] == 60_000)
    );
    let window = n / config.walkforward_splits;
    let train_end = (window as f64 * 0.70) as usize;
    let embargo = embargo_bars_from_timestamps(&timestamps, config.embargo_minutes);
    let test_start = train_end + embargo;
    assert_eq!(
        (window, train_end, embargo, test_start),
        (600, 420, 120, 540)
    );
    assert_eq!(n - test_start, 60);
    assert!(window >= 80 && train_end >= 40 && n - test_start >= 40);

    let (result, progress_events) = run_finalization_milestone_fixture(
        &features,
        &ohlcv,
        &config,
        config.candidate_count,
        None,
        None,
    );
    let error =
        result.expect_err("eligible financial validation must require exact broker evidence");
    assert!(
        error
            .to_string()
            .contains(neoethos_core::BROKER_FINANCIAL_TRUTH_UNAVAILABLE_V1),
        "unexpected finalization error: {error:#}"
    );
    assert_pre_walkforward_milestones(&progress_events);
    assert!(
        !progress_events
            .iter()
            .any(|event| matches!(event, DiscoveryProgress::PortfolioSelected { .. })),
        "broker-truth refusal during candidate WF must precede portfolio selection"
    );
    assert!(
        !progress_events
            .iter()
            .any(|event| matches!(event, DiscoveryProgress::Completed { .. })),
        "broker-truth refusal must not emit a successful completion milestone"
    );
}

#[test]
fn portfolio_export_requires_validation_gates() {
    let result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![profitable_gene("alpha-1")],
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };
    let path = temp_path("portfolio-gates");

    let err = save_portfolio_json(&path, &result)
        .expect_err("portfolio export must fail before validation gates pass");
    assert!(err.to_string().contains("walkforward_passed"));
    assert!(!path.exists());
}

#[test]
fn portfolio_export_blocked_when_only_prop_firm_window_passed() {
    // MANDATORY-OOS regression guard (operator directive 2026-06-30): the
    // prop-firm window is an ADDITIONAL requirement, never a bypass. A
    // portfolio that cleared the window but NOT walkforward+CPCV (the exact
    // shape of the AUDUSD 20-straight-losses incident) must never export.
    let mut result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![profitable_gene("alpha-1")],
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };
    result.validation_gates.prop_firm_window_passed = true;
    result.validation_gates.prop_firm_window_count = 50;
    result.validation_gates.prop_firm_window_pass_rate = 0.72;
    let path = temp_path("portfolio-prop-firm-export");

    let err = save_portfolio_json(&path, &result)
        .expect_err("prop-firm window alone must NOT unlock export (mandatory OOS)");
    assert!(err.to_string().contains("walkforward_passed"));
    assert!(!path.exists());
}

#[test]
fn prop_firm_gate_config_overrides_populate_discovery_config() {
    // Config-driven gate params: set models.discovery_runtime.prop_firm_gate
    // (carried on DiscoveryConfig.prop_firm_gate_params) instead of the retired
    // NEOETHOS_BOT_DISCOVERY_PROP_FIRM_* env vars. No env, no lock needed.
    let cfg = DiscoveryConfig {
        mode: DiscoveryMode::PropFirm,
        prop_firm_gate_params: neoethos_core::config::PropFirmGateConfig {
            pass_rate: 0.42,
            n_windows: 17,
            window_days: 21,
            profit_target_pct: Some(0.08),
            ..Default::default()
        },
        ..Default::default()
    }
    .apply_mode_overrides();
    let pf = cfg
        .prop_firm_gate
        .expect("explicit PropFirm mode must auto-enable its gate");
    assert_eq!(pf.n_windows, 17);
    assert_eq!(pf.window_days, 21);
    assert!((pf.pass_rate - 0.42).abs() < 1e-9);
    assert!(pf.rules.require_profit_target);
    assert!((pf.rules.min_profit_target_pct - 0.08).abs() < 1e-9);
}

#[test]
fn prop_firm_gate_auto_enables_when_prop_firm_is_selected() {
    // An explicit PropFirm selection retains the baseline without overrides
    // to models.discovery_runtime.prop_firm_gate.
    let cfg = DiscoveryConfig {
        mode: DiscoveryMode::PropFirm,
        ..Default::default()
    }
    .apply_mode_overrides();
    let pf = cfg.prop_firm_gate.expect("explicit PropFirm selection");
    // FTMO baseline: 5%/10%/10%/5 days, 60-day window
    assert_eq!(pf.window_days, 60);
    assert_eq!(pf.n_windows, 0); // sentinel — auto-tuned at runtime
    assert!((pf.pass_rate - 0.0).abs() < 1e-9); // ranking-only by default
    // Task #66 follow-up — these constants come from
    // `PropFirmConstraints::FTMO_STANDARD` which is declared as `f32`
    // (per the prop_firm.rs domain module). Casting through `as f64`
    // introduces ~1.5e-9 rounding for values like 0.10 that aren't
    // exactly representable in f32. The previous 1e-9 tolerance
    // happened to pass for 0.05 (~7e-10 error) but failed for 0.10
    // (~1.5e-9 error). 1e-6 is well within "FTMO didn't change the
    // rules on us" semantics and survives the f32 round-trip.
    assert!((pf.rules.max_daily_loss_pct - 0.05).abs() < 1e-6);
    assert!((pf.rules.max_overall_drawdown_pct - 0.10).abs() < 1e-6);
    // 2026-06-06 RE-CALIBRATED: the discovery default per-window profit target is now the
    // operator's bar (8%/60-day window = >=4%/month), NOT the full FTMO 10% — see
    // derive_prop_firm_gate. (max_daily_loss / max_dd stay at the FTMO 5%/10% guards.)
    assert!((pf.rules.min_profit_target_pct - 0.08).abs() < 1e-6);
    assert!(pf.rules.require_profit_target);
    // Permissive filter floors should be applied automatically.
    assert!(!cfg.filtering.anomaly_guard);
    assert!(cfg.filtering.min_sharpe < 0.0);
}

#[test]
fn prop_firm_gate_disabled_in_strict_mode() {
    // Config-driven mode: select the regime via the DiscoveryConfig.mode
    // field (models.discovery_mode = "strict") instead of the retired
    // NEOETHOS_BOT_DISCOVERY_MODE env var.
    let cfg = DiscoveryConfig {
        mode: DiscoveryMode::Strict,
        ..Default::default()
    }
    .apply_mode_overrides();
    assert!(
        cfg.prop_firm_gate.is_none(),
        "strict mode must NOT auto-enable the prop-firm gate"
    );
    // Production filter floors stay intact.
    assert!(cfg.filtering.anomaly_guard);
}

#[test]
fn auto_tune_n_windows_scales_with_history() {
    // Empty / degenerate input falls back to a usable default.
    assert_eq!(auto_tune_n_windows(&[], 60), 50);
    assert_eq!(auto_tune_n_windows(&[1, 2, 3], 0), 50);

    // A two-year history with 60-day windows: 730/60 ≈ 12 spans → 36
    // windows, but the floor pushes us to 20 minimum.
    let day_ms: i64 = 86_400_000;
    let two_years: Vec<i64> = (0..730).map(|d| d * day_ms).collect();
    assert_eq!(auto_tune_n_windows(&two_years, 60), 36);

    // A five-year history → 30 spans × 3 = 90 windows.
    let five_years: Vec<i64> = (0..1_825).map(|d| d * day_ms).collect();
    assert_eq!(auto_tune_n_windows(&five_years, 60), 90);

    // A twenty-year history → would compute to 360 but caps at 200.
    let twenty_years: Vec<i64> = (0..7_300).map(|d| d * day_ms).collect();
    assert_eq!(auto_tune_n_windows(&twenty_years, 60), 200);
}

#[test]
fn holdout_portfolio_export_uses_effective_names_and_stored_selection_scope() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let input = sample_run_input(&features, &ohlcv);
    let windows = CanonicalDiscoveryRunInputs::with_holdout(&input)
        .expect("canonical fixture must produce exact holdout scopes");
    let selection_scope = windows.selection().scope().clone();
    let holdout_scope = windows
        .holdout()
        .expect("split must contain holdout scope")
        .scope()
        .clone();
    let mut result = DiscoveryResult {
        search_input_receipt: input.receipt().clone(),
        selection_scope: selection_scope.clone(),
        calibration_scope: windows.calibration().map(|window| window.scope().clone()),
        holdout_scope: Some(holdout_scope.clone()),
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![profitable_gene("alpha-1")],
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["filtered_signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };
    result.validation_gates.walkforward_passed = true;
    result.validation_gates.cpcv_passed = true;
    let path = temp_path("portfolio-export");

    save_portfolio_json(&path, &result)
        .expect("portfolio export should pass once validation gates are true");
    let exported = std::fs::read_to_string(&path).expect("portfolio export should exist");
    assert!(exported.contains("filtered_signal"));
    let envelope: CanonicalSearchArtifactEnvelopeV2<Vec<serde_json::Value>> =
        CanonicalSearchArtifactEnvelopeV2::from_json_bytes(exported.as_bytes())
            .expect("portfolio export must be a strict receipt-bound envelope");
    assert_eq!(envelope.artifact_kind(), "neoethos.search-portfolio.v1");
    assert_eq!(envelope.search_config_hash(), result.search_config_hash);
    assert_eq!(
        result
            .selection_scope()
            .expect("valid stored selection scope"),
        &selection_scope
    );
    assert_eq!(
        result.holdout_scope().expect("valid stored holdout scope"),
        Some(&holdout_scope)
    );
    assert_eq!(
        envelope.scope(),
        result
            .selection_scope()
            .expect("valid stored selection scope")
    );
    assert_eq!(
        envelope.scope().evaluated_window().role(),
        CanonicalSearchWindowRoleV1::InSample
    );
    envelope
        .scope()
        .validate_against_receipt(&result.search_input_receipt)
        .expect("portfolio envelope must retain the exact discovery receipt");

    let mut swapped = result.clone();
    swapped.selection_scope = holdout_scope;
    swapped.holdout_scope = Some(selection_scope);
    let invalid_path = temp_path("portfolio-export-swapped-holdout-scopes");
    let error = save_portfolio_json(&invalid_path, &swapped)
        .expect_err("writer must refuse public literals with swapped stored scope roles");
    assert!(
        error.to_string().contains("role"),
        "unexpected swapped-scope error: {error:#}"
    );
    assert!(!invalid_path.exists());

    let _ = std::fs::remove_file(path);
}

#[test]
fn discovery_profile_exports_validation_gate_status() {
    let mut result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![profitable_gene("alpha-1")],
        candidates: vec![profitable_gene("alpha-1")],
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };
    result.validation_gates.walkforward_passed = true;
    result.validation_gates.cpcv_passed = true;
    result.validation_gates.canonical_backtest_artifacts = 1;
    result.validation_gates.walkforward_validation_artifacts = 1;
    result.validation_gates.cpcv_fold_count = 3;
    result.validation_gates.cpcv_profitable_fold_ratio = 1.0;

    let profile = build_discovery_profile(&DiscoveryConfig::default(), &result);

    assert!(profile.walkforward_passed);
    assert!(profile.cpcv_passed);
    assert_eq!(profile.canonical_backtest_artifacts_observed, 1);
    assert_eq!(profile.walkforward_validation_artifacts_observed, 1);
    assert_eq!(profile.cpcv_fold_count, 3);
    assert_eq!(profile.cpcv_profitable_fold_ratio, 1.0);
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system time should be after epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("forex-discovery-{name}-{unique}"))
}

fn sample_canonical_backtest_artifact(gene: &Gene) -> CanonicalBacktestArtifactFile {
    CanonicalBacktestArtifactFile::new(
        sample_discovery_selection_scope(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        gene,
        BacktestMetrics::from_metric_array([0.0; 11]),
    )
    .expect("strict canonical fixture")
}

fn sample_walkforward_summary() -> WalkforwardSummary {
    WalkforwardSummary {
        walk_forward_splits: 1,
        avg_pnl: 1.0,
        avg_win_rate: 0.5,
        avg_max_dd: 0.1,
        avg_max_consec_losses: 0.0,
        avg_daily_min_dd: 0.0,
        avg_max_daily_loss: 0.0,
        any_daily_loss_breach: false,
        any_consistency_violation: false,
        any_trade_limit_violation: false,
        all_min_trading_days_ok: true,
        splits: Vec::new(),
    }
}

const STRICT_VALIDATION_SEARCH_CONFIG_HASH: &str = "fnv64:0123456789abcdef";

fn strict_forward_test_summary(
    net_profit: f64,
    trade_count: usize,
) -> crate::validation::ForwardTestSummary {
    let mut metrics = [0.0_f64; 11];
    metrics[0] = net_profit;
    metrics[8] = trade_count as f64;
    crate::validation::ForwardTestSummary {
        bars: 20,
        metrics: BacktestMetrics::from_metric_array(metrics),
        span_days: 1.0,
    }
}

fn strict_prop_firm_summary(
    all_rules_passed: bool,
) -> crate::validation::PropFirmRiskValidationSummary {
    crate::validation::PropFirmRiskValidationSummary {
        rules: PropFirmRiskRules::default(),
        trades_observed: 1,
        trading_days_observed: 1,
        max_daily_loss_pct_observed: 0.0,
        max_overall_drawdown_pct_observed: 0.0,
        largest_profit_share_observed: 0.0,
        max_trades_per_day_observed: 1,
        net_return_pct: 0.01,
        daily_loss_breach: false,
        overall_drawdown_breach: false,
        consistency_violation: false,
        trade_limit_violation: false,
        min_trading_days_ok: true,
        profit_target_met: true,
        all_rules_passed,
    }
}

#[test]
fn validation_v2_envelopes_bind_selection_holdout_config_and_exact_gene() {
    let (_receipt, selection_scope, holdout_scope) = sample_split_search_scopes();
    let gene = profitable_gene("strict-alpha");

    let canonical = CanonicalBacktestArtifactFile::new(
        selection_scope.clone(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &gene,
        BacktestMetrics::from_metric_array([0.0; 11]),
    )
    .expect("canonical v2 envelope");
    let walkforward = WalkforwardValidationArtifactFile::new(
        selection_scope.clone(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &gene,
        sample_walkforward_summary(),
    )
    .expect("walkforward v2 envelope");
    let forward = ForwardTestValidationArtifactFile::new(
        holdout_scope.clone(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &gene,
        strict_forward_test_summary(5.0, 1),
    )
    .expect("forward-test v2 envelope");
    let prop = PropFirmRiskValidationArtifactFile::new(
        holdout_scope.clone(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &gene,
        strict_prop_firm_summary(true),
    )
    .expect("prop-firm v2 envelope");

    for artifact in [canonical.scope(), walkforward.scope()] {
        assert_eq!(artifact, &selection_scope);
    }
    for artifact in [forward.scope(), prop.scope()] {
        assert_eq!(artifact, &holdout_scope);
    }
    for config_hash in [
        canonical.search_config_hash(),
        walkforward.search_config_hash(),
        forward.search_config_hash(),
        prop.search_config_hash(),
    ] {
        assert_eq!(config_hash, STRICT_VALIDATION_SEARCH_CONFIG_HASH);
    }

    let expected_gene_hash = crate::artifact_io::stable_json_hash(&gene).expect("exact gene hash");
    for identity in [
        canonical.strategy_identity(),
        walkforward.strategy_identity(),
        forward.strategy_identity(),
        prop.strategy_identity(),
    ] {
        assert_eq!(identity.strategy_id(), gene.strategy_id);
        assert_eq!(identity.exact_gene_hash(), expected_gene_hash);
    }

    canonical
        .validate_against(
            &selection_scope,
            STRICT_VALIDATION_SEARCH_CONFIG_HASH,
            &gene,
        )
        .expect("canonical exact authority must validate");
    walkforward
        .validate_against(
            &selection_scope,
            STRICT_VALIDATION_SEARCH_CONFIG_HASH,
            &gene,
        )
        .expect("walkforward exact authority must validate");
    forward
        .validate_against(&holdout_scope, STRICT_VALIDATION_SEARCH_CONFIG_HASH, &gene)
        .expect("forward-test exact authority must validate");
    prop.validate_against(&holdout_scope, STRICT_VALIDATION_SEARCH_CONFIG_HASH, &gene)
        .expect("prop-firm exact authority must validate");
}

#[test]
fn validation_v2_refuses_role_config_and_strategy_substitution() {
    let (_receipt, selection_scope, holdout_scope) = sample_split_search_scopes();
    let gene = profitable_gene("strict-alpha");
    let other_gene = profitable_gene("strict-beta");
    let artifact = CanonicalBacktestArtifactFile::new(
        selection_scope.clone(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &gene,
        BacktestMetrics::from_metric_array([0.0; 11]),
    )
    .expect("canonical v2 envelope");

    assert!(
        CanonicalBacktestArtifactFile::new(
            holdout_scope.clone(),
            STRICT_VALIDATION_SEARCH_CONFIG_HASH,
            &gene,
            BacktestMetrics::from_metric_array([0.0; 11]),
        )
        .is_err(),
        "canonical evidence must never accept a holdout role"
    );
    assert!(
        ForwardTestValidationArtifactFile::new(
            selection_scope.clone(),
            STRICT_VALIDATION_SEARCH_CONFIG_HASH,
            &gene,
            strict_forward_test_summary(5.0, 1),
        )
        .is_err(),
        "forward evidence must never accept a selection role"
    );
    assert!(
        artifact
            .validate_against(&holdout_scope, STRICT_VALIDATION_SEARCH_CONFIG_HASH, &gene,)
            .is_err(),
        "scope substitution must fail"
    );
    assert!(
        artifact
            .validate_against(&selection_scope, "fnv64:fedcba9876543210", &gene)
            .is_err(),
        "search-config substitution must fail"
    );
    assert!(
        artifact
            .validate_against(
                &selection_scope,
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                &other_gene,
            )
            .is_err(),
        "strategy substitution must fail"
    );
}

#[test]
fn a_failed_census_does_not_stop_the_run_but_a_cancel_does() {
    use crate::population_execution_evidence_v1::ExactPopulationExecutionErrorV1 as Execution;
    let ordinary = anyhow::anyhow!("too few rows").context("fold census");
    assert!(super::census_unavailable(ordinary).is_ok());
    let cancel = anyhow::anyhow!("__DISCOVERY_CANCELLED__ in a fold");
    assert!(super::census_unavailable(cancel).is_err());
    let broken = anyhow::Error::new(Execution::authority_for_tests()).context("fold census");
    assert!(super::census_unavailable(broken).is_err());
}

#[test]
fn an_unmeasured_pbo_is_not_shown_as_passed() {
    let mut gates = DiscoveryValidationGates::pending();
    (gates.pbo_candidates, gates.trials_tested) = (7, 100);
    assert!(gates.pbo_passed);
    assert_eq!(gates.pbo_summary(), "not measured (pool 7, 100 ranked)");
    (gates.pbo, gates.pbo_candidates) = (Some(0.0), 8);
    assert_eq!(gates.pbo_summary(), "0.00 passed (pool 8, 100 ranked)");
    (gates.pbo, gates.pbo_passed) = (Some(0.625), false);
    assert!(gates.pbo_summary().contains("failed"));
}

#[test]
fn validation_v2_wire_rejects_unknown_fields_and_legacy_weak_scope() {
    let (_receipt, selection_scope, _holdout_scope) = sample_split_search_scopes();
    let gene = profitable_gene("strict-alpha");
    let artifact = CanonicalBacktestArtifactFile::new(
        selection_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &gene,
        BacktestMetrics::from_metric_array([0.0; 11]),
    )
    .expect("canonical v2 envelope");
    let bytes = artifact.to_json_bytes().expect("strict v2 bytes");
    let text = std::str::from_utf8(&bytes).expect("JSON must be UTF-8");
    assert!(text.contains("search_config_hash"));
    assert!(text.contains("exact_gene_hash"));
    assert!(!text.contains("dataset_hash"));
    assert!(!text.contains("evaluation_config_hash"));
    assert!(!text.contains("temporal_scope"));

    let mut unknown_outer: serde_json::Value =
        serde_json::from_slice(&bytes).expect("parse v2 envelope fixture");
    unknown_outer["legacy_dataset_hash"] = serde_json::json!("weak");
    let unknown_outer = serde_json::to_vec(&unknown_outer).expect("serialize unknown outer");
    assert!(CanonicalBacktestArtifactFile::from_json_bytes(&unknown_outer).is_err());

    let mut unknown_payload: serde_json::Value =
        serde_json::from_slice(&bytes).expect("parse v2 envelope fixture");
    unknown_payload["payload"]["legacy_eval_hash"] = serde_json::json!("weak");
    let unknown_payload = serde_json::to_vec(&unknown_payload).expect("serialize unknown payload");
    assert!(CanonicalBacktestArtifactFile::from_json_bytes(&unknown_payload).is_err());

    let legacy = serde_json::json!({
        "artifact_kind": "canonical_strategy_backtest_artifact",
        "artifact_schema_version": 1,
        "scope": {
            "dataset_hash": "weak-dataset",
            "evaluation_config_hash": "weak-config",
            "strategy_hash": "weak-strategy",
            "temporal_scope": {
                "temporal_contract_hash": "t",
                "timestamp_policy_hash": "ts",
                "feature_availability_policy_hash": "fa",
                "label_policy_hash": "lp"
            }
        },
        "metrics": BacktestMetrics::from_metric_array([0.0; 11])
    });
    let error = CanonicalBacktestArtifactFile::from_json_bytes(
        &serde_json::to_vec(&legacy).expect("serialize legacy fixture"),
    )
    .expect_err("legacy weak v1 must fail closed");
    let message = error.to_string();
    assert!(
        message.contains("missing canonical backtest metric payload schema version")
            && message.contains("unversioned metric artifacts cannot be loaded"),
        "unexpected strict wire refusal: {message}"
    );
}

fn strict_split_validation_result(portfolio: Vec<Gene>) -> DiscoveryResult {
    let (receipt, selection_scope, holdout_scope) = sample_split_search_scopes();
    let canonical_backtest_artifacts = portfolio
        .iter()
        .map(|gene| {
            CanonicalBacktestArtifactFile::new(
                selection_scope.clone(),
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                gene,
                BacktestMetrics::from_metric_array([0.0; 11]),
            )
            .expect("canonical v2 fixture")
        })
        .collect();
    let walkforward_validation_artifacts = portfolio
        .iter()
        .map(|gene| {
            WalkforwardValidationArtifactFile::new(
                selection_scope.clone(),
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                gene,
                sample_walkforward_summary(),
            )
            .expect("walkforward v2 fixture")
        })
        .collect();
    let forward_test_validation_artifacts = portfolio
        .iter()
        .map(|gene| {
            ForwardTestValidationArtifactFile::new(
                holdout_scope.clone(),
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                gene,
                strict_forward_test_summary(5.0, 1),
            )
            .expect("forward-test v2 fixture")
        })
        .collect();
    let prop_firm_validation_artifacts = portfolio
        .iter()
        .map(|gene| {
            PropFirmRiskValidationArtifactFile::new(
                holdout_scope.clone(),
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                gene,
                strict_prop_firm_summary(true),
            )
            .expect("prop-firm v2 fixture")
        })
        .collect();
    let mut validation_gates = DiscoveryValidationGates::pending();
    validation_gates.walkforward_passed = true;
    validation_gates.cpcv_passed = true;
    DiscoveryResult {
        search_input_receipt: receipt,
        selection_scope,
        calibration_scope: None,
        holdout_scope: Some(holdout_scope),
        search_config_hash: STRICT_VALIDATION_SEARCH_CONFIG_HASH.to_owned(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio,
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_owned()],
        validation_gates,
        canonical_backtest_artifacts,
        walkforward_validation_artifacts,
        forward_test_validation_artifacts,
        prop_firm_validation_artifacts,
        funnel_profile: None,
        effective_smc_gate_threshold: f64::NAN,
    }
}

#[test]
fn publication_roundtrip_rejects_nonfinite_ranked_archive_without_reindexing() {
    fn gene_artifact_record_exact_test(expected: &Gene, actual: &Gene) -> bool {
        let scalars = |gene: &Gene| {
            [
                gene.long_threshold,
                gene.short_threshold,
                gene.fitness,
                gene.sharpe_ratio,
                gene.win_rate,
                gene.max_drawdown,
                gene.profit_factor,
                gene.expectancy,
                gene.tp_pips,
                gene.sl_pips,
                gene.slice_pass_rate,
                gene.consistency,
                gene.stop_vol_mult,
            ]
        };
        expected.strategy_id == actual.strategy_id
            && expected.indices == actual.indices
            && expected.weights.len() == actual.weights.len()
            && expected
                .weights
                .iter()
                .zip(actual.weights.iter())
                .all(|(left, right)| left.to_bits() == right.to_bits())
            && scalars(expected)
                .iter()
                .zip(scalars(actual).iter())
                .all(|(left, right)| left.to_bits() == right.to_bits())
    }
    fn archive_gene(id: &str) -> Gene {
        let mut gene = Gene::default();
        gene.strategy_id = id.to_owned();
        gene.fitness = 1.0;
        gene.long_threshold = 0.5;
        gene.short_threshold = -0.5;
        gene.indices = vec![0];
        gene.weights = vec![1.0];
        gene.tp_pips = 20.0;
        gene.sl_pips = 10.0;
        gene
    }
    let mut result = strict_split_validation_result(Vec::new());
    result.effective_smc_gate_threshold = 0.0;
    result.candidates = vec![archive_gene("archive-finite"), archive_gene("archive-nan")];
    result.candidates[1].fitness = f64::NAN;
    let expected_ids: Vec<String> = result
        .candidates
        .iter()
        .map(|gene| gene.strategy_id.clone())
        .collect();
    let error = validate_discovery_result_publication_v1(&result)
        .expect_err("nonfinite archived candidate must fail closed before publication");
    let message = error.to_string();
    assert!(
        message.contains("DiscoveryResult.candidates") && message.contains("nonfinite"),
        "unexpected publication refusal: {message}"
    );
    assert!(
        message.contains("#1 archive-nan"),
        "reject attribution must name the exact archive index: {message}"
    );
    assert_eq!(
        result
            .candidates
            .iter()
            .map(|gene| gene.strategy_id.clone())
            .collect::<Vec<_>>(),
        expected_ids,
        "publication validation must not drop or reindex archived candidates"
    );
    let null_serialization = serde_json::to_vec(&result).expect("serialize synthetic archive");
    assert!(
        String::from_utf8_lossy(&null_serialization).contains("\"fitness\":null"),
        "the regression must reproduce the null f64 serialization failure"
    );
    assert!(
        serde_json::from_slice::<DiscoveryResult>(&null_serialization).is_err(),
        "strict decoder must reject the synthetic null artifact"
    );

    result.candidates[1].fitness = 2.0;
    validate_discovery_result_publication_v1(&result)
        .expect("finite synthetic ranked archive must pass the production boundary guard");
    let encoded = serde_json::to_vec(&result).expect("serialize finite archive");
    let decoded: DiscoveryResult =
        serde_json::from_slice(&encoded).expect("strict decode finite archive");
    assert_eq!(decoded.candidates.len(), 2);
    assert_eq!(decoded.portfolio.len(), result.portfolio.len());
    for (expected, actual) in result.candidates.iter().zip(decoded.candidates.iter()) {
        assert!(
            gene_artifact_record_exact_test(expected, actual),
            "roundtrip changed candidate identity, indices or artifact metrics"
        );
    }
    for (expected, actual) in result.portfolio.iter().zip(decoded.portfolio.iter()) {
        assert!(
            gene_artifact_record_exact_test(expected, actual),
            "roundtrip changed portfolio identity, indices or artifact metrics"
        );
    }

    // JSON null cannot distinguish NaN from +/-Inf. The real bankruptcy path
    // returns NEG_INFINITY fitness; exercise that sentinel plus the other
    // nonfinite scalar/weight encodings at the same publication boundary.
    let nonfinite_cases: Vec<(&str, fn(&mut Gene))> = vec![
        ("archive-neg-inf-fitness", |gene| {
            gene.fitness = f64::NEG_INFINITY
        }),
        ("archive-pos-inf-fitness", |gene| {
            gene.fitness = f64::INFINITY
        }),
        ("archive-nan-fitness", |gene| gene.fitness = f64::NAN),
        ("archive-inf-scalar", |gene| {
            gene.sharpe_ratio = f64::INFINITY
        }),
        ("archive-nan-scalar", |gene| gene.expectancy = f64::NAN),
        ("archive-inf-weight", |gene| gene.weights[0] = f64::INFINITY),
        ("archive-nan-weight", |gene| gene.weights[0] = f64::NAN),
    ];
    for (label, mutate) in nonfinite_cases {
        let mut result = strict_split_validation_result(Vec::new());
        result.effective_smc_gate_threshold = 0.0;
        let mut bad = archive_gene(label);
        // The observed archived sentinel genes carried max_drawdown=1.0.
        bad.max_drawdown = 1.0;
        mutate(&mut bad);
        let preserved_fitness_bits = bad.fitness.to_bits();
        result.candidates = vec![archive_gene("archive-finite"), bad];
        let error = validate_discovery_result_publication_v1(&result)
            .expect_err("nonfinite archived candidate must fail closed before publication");
        let message = error.to_string();
        assert!(
            message.contains("DiscoveryResult.candidates")
                && message.contains("nonfinite")
                && message.contains(label),
            "unexpected publication refusal for {label}: {message}"
        );
        assert_eq!(
            result.candidates[0].strategy_id, "archive-finite",
            "finite candidate identity/order must be preserved"
        );
        assert_eq!(
            result.candidates[1].fitness.to_bits(),
            preserved_fitness_bits,
            "publication validation must not rewrite the sentinel"
        );
        if label == "archive-neg-inf-fitness" {
            assert!(
                result.candidates[1].fitness.is_infinite()
                    && result.candidates[1].fitness.is_sign_negative(),
                "the expected -Inf bankruptcy sentinel must stay -Inf, never become 0"
            );
        }
        let encoded = serde_json::to_vec(&result).expect("serialize synthetic nonfinite archive");
        assert!(
            serde_json::from_slice::<DiscoveryResult>(&encoded).is_err(),
            "strict decoder must reject null from {label}"
        );
    }
}

#[test]
fn legacy_validation_snapshot_refuses_without_quote_validated_outer_holdout() {
    let root = temp_dir("legacy-validation-snapshot-refusal");
    let result = strict_split_validation_result(vec![profitable_gene("strict-alpha")]);

    let error = crate::save_discovery_validation_snapshot(&root, &result)
        .expect_err("legacy V2 evidence must never mint a promotion snapshot");
    assert!(
        error
            .to_string()
            .contains("explicit sealed quote-validated outer holdout"),
        "unexpected snapshot refusal: {error:#}"
    );
    assert!(
        !root.exists(),
        "authority validation must finish before creating a snapshot directory"
    );
}

#[test]
fn validation_snapshot_relative_path_validation_rejects_unsafe_values() {
    for unsafe_path in [
        std::path::Path::new("../escape.json"),
        std::path::Path::new("nested/../../escape.json"),
        std::path::Path::new("."),
        std::path::Path::new(""),
        std::path::Path::new("/absolute.json"),
        std::path::Path::new(r"C:\\absolute.json"),
    ] {
        assert!(
            crate::validation_snapshot::validate_snapshot_relative_path(unsafe_path).is_err(),
            "unsafe snapshot path must refuse: {}",
            unsafe_path.display()
        );
    }
    crate::validation_snapshot::validate_snapshot_relative_path(std::path::Path::new(
        "canonical/fnv64-0123456789abcdef.json",
    ))
    .expect("normal safe relative member path");
}
#[cfg(unix)]
#[test]
fn validation_snapshot_member_resolution_refuses_symlink_traversal() {
    use std::os::unix::fs::symlink;

    let root = temp_dir("strict-validation-snapshot-symlink");
    let generation = root.join("generation");
    std::fs::create_dir_all(&generation).unwrap();
    let outside = root.join("outside.json");
    std::fs::write(&outside, b"{}\n").unwrap();
    symlink(&outside, generation.join("member.json")).unwrap();

    let error = crate::validation_snapshot::resolve_snapshot_member_without_symlinks(
        &generation,
        std::path::Path::new("member.json"),
    )
    .expect_err("snapshot members may not traverse a symlink");
    assert!(error.to_string().contains("symlink"), "{error:#}");

    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn orchestration_and_cli_publish_only_complete_snapshots_including_every_streaming_batch() {
    let orchestration = include_str!("orchestration.rs");
    assert_eq!(
        orchestration
            .match_indices("save_discovery_validation_snapshot(")
            .count(),
        1,
        "batch orchestration must have one canonical snapshot writer"
    );
    for superseded in [
        "save_canonical_backtest_artifacts(",
        "save_walkforward_validation_artifacts(",
        "save_forward_test_validation_artifacts(",
        "save_prop_firm_validation_artifacts(",
        "save_promotion_summary_json(",
    ] {
        assert!(
            !orchestration.contains(superseded),
            "orchestration must not publish parallel authority via {superseded}"
        );
    }

    let cli = include_str!("../../neoethos-cli/src/main.rs");
    let streaming_loop = cli
        .find("for (cursor, batch_result) in &extra")
        .expect("streaming extra-batch loop");
    let run_level_publication = cli[streaming_loop..]
        .find("StreamingRunPortfolio {")
        .map(|offset| streaming_loop + offset)
        .expect("run-level streaming publication");
    let streaming_persistence = &cli[streaming_loop..run_level_publication];
    assert!(
        streaming_persistence.contains("save_discovery_validation_snapshot"),
        "every extra surviving batch needs its own strict snapshot before run-level publication"
    );
    assert!(
        cli.contains("StreamingPromotionAuthorityV1::PerBatchLocalOnly"),
        "canonical index remapping changes exact gene hashes, so the run artifact must name the batch-local-only authority boundary"
    );
    assert!(
        cli.match_indices("save_discovery_validation_snapshot")
            .count()
            >= 2,
        "CLI must snapshot both the primary and every extra result"
    );
}

#[test]
fn validation_set_refuses_extra_strategy_before_hash_pass_or_write() {
    let alpha = profitable_gene("strict-alpha");
    let beta = profitable_gene("strict-beta");
    let mut result = strict_split_validation_result(vec![alpha]);
    result.canonical_backtest_artifacts.push(
        CanonicalBacktestArtifactFile::new(
            result.selection_scope().expect("selection scope").clone(),
            STRICT_VALIDATION_SEARCH_CONFIG_HASH,
            &beta,
            BacktestMetrics::from_metric_array([0.0; 11]),
        )
        .expect("extra canonical fixture"),
    );

    let hash_error = discovery_per_kind_evidence_hashes(&result)
        .expect_err("hashing must validate exact final-strategy coverage first");
    assert!(hash_error.to_string().contains("extra"), "{hash_error:#}");

    let evidence_error = live_validation_evidence_from_discovery(&result)
        .expect_err("pass/fail aggregation must validate exact bindings first");
    assert!(
        evidence_error.to_string().contains("extra"),
        "{evidence_error:#}"
    );

    let dir = temp_dir("strict-extra-strategy");
    let write_error = save_canonical_backtest_artifacts(&dir, &result)
        .expect_err("writer must validate the whole set before writing");
    assert!(write_error.to_string().contains("extra"), "{write_error:#}");
    assert!(
        !dir.exists(),
        "invalid evidence must create no output directory"
    );
}

#[test]
fn validation_hashes_are_independent_of_parallel_artifact_completion_order() {
    let alpha = profitable_gene("strict-alpha");
    let beta = profitable_gene("strict-beta");
    let ordered = strict_split_validation_result(vec![alpha, beta]);
    let mut reversed = ordered.clone();
    reversed.canonical_backtest_artifacts.reverse();
    reversed.walkforward_validation_artifacts.reverse();
    reversed.forward_test_validation_artifacts.reverse();
    reversed.prop_firm_validation_artifacts.reverse();

    let ordered_hashes =
        discovery_per_kind_evidence_hashes(&ordered).expect("ordered exact evidence hashes");
    let reversed_hashes =
        discovery_per_kind_evidence_hashes(&reversed).expect("reversed exact evidence hashes");
    assert_eq!(ordered_hashes, reversed_hashes);
}

#[test]
fn final_portfolio_prunes_selection_artifacts_by_exact_strategy_identity() {
    let alpha = profitable_gene("strict-alpha");
    let beta = profitable_gene("strict-beta");
    let result = strict_split_validation_result(vec![alpha.clone(), beta]);
    let mut canonical = result.canonical_backtest_artifacts;
    let mut walkforward = result.walkforward_validation_artifacts;

    retain_selection_validation_artifacts_for_final_portfolio(
        std::slice::from_ref(&alpha),
        &mut canonical,
        &mut walkforward,
    )
    .expect("selection artifacts must prune to the final portfolio");

    assert_eq!(canonical.len(), 1);
    assert_eq!(walkforward.len(), 1);
    assert_eq!(
        canonical[0].strategy_identity().strategy_id(),
        alpha.strategy_id
    );
    assert_eq!(
        walkforward[0].strategy_identity().strategy_id(),
        alpha.strategy_id
    );
}

#[test]
fn complete_promotion_evidence_requires_one_artifact_per_kind_and_strategy() {
    let alpha = profitable_gene("strict-alpha");
    let mut result = strict_split_validation_result(vec![alpha]);
    result.prop_firm_validation_artifacts.clear();

    let error = result
        .validate_complete_promotion_evidence()
        .expect_err("missing prop evidence must fail closed for promotion");
    assert!(error.to_string().contains("prop_firm"), "{error:#}");
    assert!(error.to_string().contains("missing"), "{error:#}");
}

#[test]
fn promotion_summary_v3_refuses_legacy_evidence_without_sealed_quote_holdout() {
    let alpha = profitable_gene("strict-alpha");
    let result = strict_split_validation_result(vec![alpha]);
    let path = temp_path("strict-promotion-summary-v3");

    let error = save_promotion_summary_json(&path, &result)
        .expect_err("legacy diagnostics must not mint promotion authority");
    assert!(
        error
            .to_string()
            .contains("explicit sealed quote-validated outer holdout"),
        "unexpected promotion refusal: {error:#}"
    );
    assert!(!path.exists(), "refused promotion must not create a file");
}

#[test]
fn promotion_summary_v3_validates_everything_before_creating_a_file() {
    let alpha = profitable_gene("strict-alpha");
    let mut result = strict_split_validation_result(vec![alpha]);
    result.forward_test_validation_artifacts.clear();
    let path = temp_path("strict-promotion-summary-missing-forward");

    let error = save_promotion_summary_json(&path, &result)
        .expect_err("incomplete composite evidence must fail closed");
    assert!(error.to_string().contains("forward_test"), "{error:#}");
    assert!(
        !path.exists(),
        "invalid promotion authority must not be written"
    );
}

fn sample_walkforward_validation_artifact(gene: &Gene) -> WalkforwardValidationArtifactFile {
    WalkforwardValidationArtifactFile::new(
        sample_discovery_selection_scope(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        gene,
        sample_walkforward_summary(),
    )
    .expect("strict walk-forward fixture")
}

#[test]
fn save_canonical_backtest_artifacts_writes_one_file_per_strategy() {
    let dir = temp_dir("canonical-backtests");
    let alpha_1 = profitable_gene("alpha-1");
    let alpha_2 = profitable_gene("alpha-2");
    let result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![alpha_1.clone(), alpha_2.clone()],
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: vec![
            sample_canonical_backtest_artifact(&alpha_1),
            sample_canonical_backtest_artifact(&alpha_2),
        ],
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };

    let written = save_canonical_backtest_artifacts(&dir, &result)
        .expect("canonical backtest artifacts should persist");
    assert_eq!(written, 2);

    let entries: Vec<_> = std::fs::read_dir(&dir)
        .expect("backtest dir should exist")
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .collect();
    assert_eq!(entries.len(), 2);
    for entry in &entries {
        let payload = std::fs::read_to_string(entry.path()).expect("artifact readable");
        assert!(payload.contains(crate::validation::CANONICAL_BACKTEST_ARTIFACT_KIND));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_walkforward_validation_artifacts_writes_one_file_per_strategy() {
    let dir = temp_dir("walkforward-validations");
    let alpha = profitable_gene("alpha-1");
    let result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![alpha.clone()],
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: vec![sample_walkforward_validation_artifact(&alpha)],
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };

    let written = save_walkforward_validation_artifacts(&dir, &result)
        .expect("walk-forward validation artifacts should persist");
    assert_eq!(written, 1);

    let entries: Vec<_> = std::fs::read_dir(&dir)
        .expect("walkforward dir should exist")
        .filter_map(|entry| entry.ok())
        .collect();
    assert_eq!(entries.len(), 1);
    let payload = std::fs::read_to_string(entries[0].path()).expect("artifact readable");
    assert!(payload.contains(crate::validation::WALKFORWARD_VALIDATION_ARTIFACT_KIND));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_canonical_backtest_artifacts_skips_when_empty() {
    let dir = temp_dir("canonical-backtests-empty");
    let result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: Vec::new(),
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: Vec::new(),
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };

    let written = save_canonical_backtest_artifacts(&dir, &result)
        .expect("empty canonical backtest list should be a no-op");
    assert_eq!(written, 0);
    assert!(!dir.exists());
}

#[test]
fn artifact_filename_strips_invalid_characters() {
    let name = artifact_filename_for_strategy_hash("fnv64:abc123", 0);
    assert!(!name.contains(':'));
    assert!(name.ends_with(".json"));
    assert!(name.contains("abc123"));
}

#[test]
fn discovery_runtime_overrides_defaults_match_legacy_env_defaults() {
    let defaults = DiscoveryRuntimeOverrides::default();
    // 240, not the legacy 50. The three copies of this number had drifted
    // (code 50 / root yaml 240 / desktop yaml 50) and the run artifact did not
    // record which one it had used, so "the indicator pool" meant two
    // different searches. All three now agree; see
    // `docs/pending-edits-forbidden-territory.md` §2.
    assert_eq!(defaults.prefilter_top_k, 240);
    assert!((defaults.prefilter_insample_frac - 1.0).abs() < 1e-9);
    assert_eq!(defaults.prefilter_min_per_timeframe, 6);
    assert!((defaults.funnel_stage1_pct - 0.25).abs() < 1e-9);
}

#[test]
fn prefilter_ranking_stops_where_the_search_training_rows_stop() {
    let fit = |insample: f64, stage1: f64, window: Stage1Window| {
        DiscoveryRuntimeOverrides {
            prefilter_insample_frac: insample,
            funnel_stage1_pct: stage1,
            stage1_window: window,
            ..DiscoveryRuntimeOverrides::default()
        }
        .prefilter_fit_frac()
    };
    // Shipped values: the ranking used to read the whole selection window.
    assert_eq!(fit(1.0, 0.25, Stage1Window::Earliest), 0.25);
    // A tighter configured bound still wins.
    assert_eq!(fit(0.2, 0.25, Stage1Window::Earliest), 0.2);
    // Full-window research training keeps the full window.
    assert_eq!(fit(1.0, 1.0, Stage1Window::Earliest), 1.0);
    // A leading prefix cannot follow a most-recent slice; unchanged there.
    assert_eq!(fit(1.0, 0.25, Stage1Window::MostRecent), 1.0);
    // So a run that would rank refuses that slice unless it is the whole window.
    let refused = |stage1: f64, window: Stage1Window| {
        ensure_ranking_can_follow_stage1(&stage1_row_range(1_000, stage1, window)).is_err()
    };
    assert!(refused(0.25, Stage1Window::MostRecent));
    assert!(!refused(1.0, Stage1Window::MostRecent));
    assert!(!refused(0.25, Stage1Window::Earliest));
}

#[test]
fn discovery_runtime_overrides_clamp_invalid_values() {
    let overrides = DiscoveryRuntimeOverrides {
        risky_survival_only: false,
        risky_account_experiment_v3: false,
        risky_minimum_weekly_entries: false,
        risky_weekly_entries_report_only: false,
        risky_lot_constraints: None,
        weekly_cadence: false,
        prefilter_top_k: 0,
        prefilter_insample_frac: f64::NAN,
        prefilter_min_per_timeframe: 6,
        funnel_stage1_pct: 5.0,
        stage1_window: Stage1Window::Earliest,
        // Tests opt-out of the 10y minimum: synthetic fixtures don't carry
        // 10 years of bars. The pre-flight check honours min_history_years == 0
        // as the explicit "skip" sentinel (see ensure_sufficient_history).
        min_history_years: 0,
        prefilter_direction_only_ranking: false,
        prefilter_over_error_ranking: false,
        prefilter_purge_prefixes: Vec::new(),
        label_cost_symmetric: false,
    };
    // Stale-test fix (2026-07-02): the insample-frac fallback moved 0.80 → 0.70
    // in the resolver; the assertions now track the CURRENT fallback.
    assert!((overrides.resolved_prefilter_insample_frac() - 0.70).abs() < 1e-9);
    assert!((overrides.resolved_funnel_stage1_pct() - 1.0).abs() < 1e-9);

    let too_small = DiscoveryRuntimeOverrides {
        risky_survival_only: false,
        risky_account_experiment_v3: false,
        risky_minimum_weekly_entries: false,
        risky_weekly_entries_report_only: false,
        risky_lot_constraints: None,
        weekly_cadence: false,
        prefilter_top_k: 0,
        prefilter_insample_frac: 0.0,
        prefilter_min_per_timeframe: 6,
        funnel_stage1_pct: 0.0001,
        stage1_window: Stage1Window::Earliest,
        min_history_years: 0,
        prefilter_direction_only_ranking: false,
        prefilter_over_error_ranking: false,
        prefilter_purge_prefixes: Vec::new(),
        label_cost_symmetric: false,
    };
    assert!((too_small.resolved_prefilter_insample_frac() - 0.70).abs() < 1e-9);
    assert!((too_small.resolved_funnel_stage1_pct() - 0.01).abs() < 1e-9);
}

#[test]
fn label_cost_symmetric_flows_from_settings_into_runtime_overrides() {
    // Default: OFF everywhere.
    let mut settings = neoethos_core::Settings::default();
    assert!(!settings.models.discovery_runtime.label_cost_symmetric);
    assert!(
        !DiscoveryRuntimeOverrides::from_settings(&settings).label_cost_symmetric,
        "the knob must default to off so legacy runs are untouched"
    );
    // Opt-in: survives the operator's config into the search runtime.
    settings.models.discovery_runtime.label_cost_symmetric = true;
    assert!(
        DiscoveryRuntimeOverrides::from_settings(&settings).label_cost_symmetric,
        "models.discovery_runtime.label_cost_symmetric=true must reach the prefilter"
    );
}

#[test]
fn default_discovery_config_does_not_read_environment() {
    // Sanity guard: the default config should be deterministic regardless
    // of the legacy env vars set by other test runners.
    let cfg = DiscoveryConfig::default();
    assert_eq!(
        cfg.runtime_overrides,
        DiscoveryRuntimeOverrides::default(),
        "default DiscoveryConfig must not pick up legacy env overrides"
    );
}

#[test]
fn discovery_profile_exports_runtime_override_resolution() {
    let mut config = DiscoveryConfig::default();
    config.runtime_overrides = DiscoveryRuntimeOverrides {
        risky_survival_only: false,
        risky_account_experiment_v3: false,
        risky_minimum_weekly_entries: false,
        risky_weekly_entries_report_only: false,
        risky_lot_constraints: None,
        weekly_cadence: false,
        prefilter_top_k: 17,
        prefilter_insample_frac: 0.6,
        prefilter_min_per_timeframe: 6,
        funnel_stage1_pct: 0.5,
        stage1_window: Stage1Window::Earliest,
        // Tests opt-out of the 10y minimum (synthetic fixtures, no real data).
        min_history_years: 0,
        prefilter_direction_only_ranking: false,
        prefilter_over_error_ranking: false,
        prefilter_purge_prefixes: Vec::new(),
        label_cost_symmetric: false,
    };
    let result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![profitable_gene("alpha-1")],
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: Vec::new(),
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };

    let profile = build_discovery_profile(&config, &result);
    assert_eq!(profile.prefilter_top_k, 17);
    // The profile records the share the ranking really used: the configured
    // 0.6 stops at the stage-1 training window, 0.5.
    assert!((profile.prefilter_insample_frac - 0.5).abs() < 1e-9);
    assert_eq!(profile.prefilter_min_per_timeframe, 6);
    assert!((profile.funnel_stage1_pct - 0.5).abs() < 1e-9);
}

#[test]
fn timeframe_group_classifies_multitimeframe_prefixes() {
    // Higher-TF columns are emitted as "{TF}_{indicator}" by
    // prepare_multitimeframe_features_with_options.
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("H1_rsi_14"),
        Some("H1")
    );
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("H4_ema_20"),
        Some("H4")
    );
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("M15_macd_signal"),
        Some("M15")
    );
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("D1_atr"),
        Some("D1")
    );
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("MN1_close"),
        Some("MN1")
    );
    // Base-TF + regime columns are unprefixed → no group.
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("rsi_14"),
        None
    );
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("macd_signal"),
        None
    );
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("ema_20"),
        None
    );
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("regime_trend_strength"),
        None
    );
    // Uppercase base heads that are NOT timeframe labels must not match.
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("MA_20"),
        None
    ); // letters then non-digit
    assert_eq!(
        crate::prefilter_schema_v1::timeframe_group_v1("MACD_x"),
        None
    ); // 4 chars, too long
}

/// Closes whose one-bar return alternates sign, with no intrabar range.
fn alternating_close_ohlcv(n: usize) -> (Vec<i64>, Ohlcv) {
    let mut close = vec![100.0f64; n];
    for i in 1..n {
        let dir = if (i - 1) % 2 == 0 { 1.0 } else { -1.0 };
        close[i] = close[i - 1] * (1.0 + 0.01 * dir);
    }
    let timestamps = neoethos_data::test_fixtures::canonical_test_timestamps(n);
    let ohlcv = Ohlcv {
        timestamp: Some(timestamps.clone()),
        open: close.clone(),
        high: close.clone(),
        low: close.clone(),
        close: close.clone(),
        volume: Some(vec![1.0; n]),
    };
    (timestamps, ohlcv)
}

/// A correlation prefilter over the whole span, without purge or audit.
fn plain_prefilter_spec(top_k: usize, min_per_tf: usize) -> PrefilterSpec {
    PrefilterSpec {
        top_k,
        insample_frac: 1.0,
        min_per_tf,
        max_hold_bars: 8,
        atr_period: 14,
        sl_atr_mult: 1.0,
        rr: 2.0,
        round_trip_cost_px: 0.0,
        score: PrefilterScoreV1::Correlation,
        purge_prefixes: Vec::new(),
        audit_ranking: false,
        cost_symmetric: false,
    }
}

#[test]
fn prefilter_per_timeframe_quota_rescues_multitimeframe_features() {
    // The correlation prefilter ranks by |corr| with the BASE TF's 1-bar
    // forward return. Higher-TF columns are near-constant across base bars →
    // ~0 correlation → the global top-K discards them ALL. This test proves
    // the per-TF quota (min_per_tf > 0) force-keeps each higher-TF group, while
    // min_per_tf == 0 reproduces the legacy base-only behaviour.
    let n = 60usize;
    let (timestamps, ohlcv) = alternating_close_ohlcv(n);

    let names = vec![
        "base_a".to_string(),
        "base_b".to_string(),
        "base_c".to_string(),
        "H1_x".to_string(),
        "H1_y".to_string(),
        "H4_z".to_string(),
    ];
    // base_* track the alternating return sign (high |corr|); H*_* are slowly
    // rising near-constant columns (~0 |corr| vs the zero-mean alternation).
    let data = ndarray::Array2::from_shape_fn((n, names.len()), |(i, j)| {
        let sign = if i % 2 == 0 { 1.0f64 } else { -1.0f64 };
        match j {
            0 | 1 | 2 => sign,
            _ => 1000.0 + (i as f64) * 0.001,
        }
    });
    let frame = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
        timestamps, names, data,
    )
    .expect("valid f64 quota fixture");

    // This fixture's bars are a pure ±1% alternation with no intrabar range, so
    // nothing ever reaches a 2-ATR barrier and the first-passage label is
    // degenerate. The prefilter's degenerate-label guard therefore falls back to
    // the 1-bar forward return, which is exactly the target this test was
    // written against — so the quota assertions below still measure the quota
    // and nothing else. The first-passage target has its own tests.
    let spec = plain_prefilter_spec;

    // Legacy (no quota): top-3 by |corr| are the 3 base columns; no HTF.
    let (legacy, _) =
        prefilter_features(&frame, &ohlcv, &spec(3, 0)).expect("legacy prefilter succeeds");
    assert!(
        !legacy
            .names
            .iter()
            .any(|n| crate::prefilter_schema_v1::timeframe_group_v1(n).is_some()),
        "legacy prefilter should keep only base features, got {:?}",
        legacy.names
    );

    // With quota: each present higher-TF group gets at least 1 representative.
    let (quota, _) =
        prefilter_features(&frame, &ohlcv, &spec(3, 1)).expect("quota prefilter succeeds");
    assert!(
        quota.names.iter().any(|n| n.starts_with("H1_")),
        "quota prefilter must keep an H1_ feature, got {:?}",
        quota.names
    );
    assert!(
        quota.names.iter().any(|n| n.starts_with("H4_")),
        "quota prefilter must keep an H4_ feature, got {:?}",
        quota.names
    );
    // The base top-K survivors are preserved (additive, no regression).
    assert!(
        quota
            .names
            .iter()
            .filter(|n| n.starts_with("base_"))
            .count()
            >= 3
    );
}

/// Five columns that copy the alternating label sign, `probe` exactly and the
/// others less well. `probe` has no value on the last `late_gap` bars.
fn late_gap_frame(timestamps: Vec<i64>, late_gap: usize) -> FeatureFrame {
    let n = timestamps.len();
    let names = ["probe", "base_b", "base_c", "base_d", "base_e"]
        .map(String::from)
        .to_vec();
    let data = ndarray::Array2::from_shape_fn((n, names.len()), |(i, j)| {
        let sign = if i % 2 == 0 { 1.0f64 } else { -1.0 };
        match j {
            0 if i + late_gap >= n => f64::NAN,
            0 => sign,
            // Column j flips every (8 - j)th sign.
            _ if i % (8 - j) == 0 => -sign,
            _ => sign,
        }
    });
    neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(timestamps, names, data)
        .expect("valid f64 late-gap fixture")
}

#[test]
fn prefilter_coverage_gate_ignores_rows_after_the_fit_window() {
    use neoethos_data::core::features::{FeatureCellValidity, FeatureColumnF64};
    // 2,400 bars, fit window = the first 600. 48 late bars without a value
    // leave 98.0% coverage over the whole column, 49 leave 97.96%.
    let passes = |late_gap: usize| {
        let mut validity = vec![FeatureCellValidity::Valid; 2_400];
        validity[2_400 - late_gap..].fill(FeatureCellValidity::NonFinite);
        let values = validity
            .iter()
            .map(|v| if v.is_valid() { 1.0 } else { f64::NAN })
            .collect();
        let column = FeatureColumnF64::new("probe".to_string(), values, validity)
            .expect("valid f64 late-gap column");
        post_warmup_coverage(&column, 600) >= PREFILTER_MIN_POST_WARMUP_COVERAGE
    };
    assert_eq!(passes(48), passes(49));
}

#[test]
fn prefilter_selection_ignores_rows_after_the_fit_window() {
    let (timestamps, ohlcv) = alternating_close_ohlcv(2_400);
    let spec = PrefilterSpec {
        insample_frac: 0.25,
        ..plain_prefilter_spec(3, 0)
    };
    let selected = |late_gap: usize| {
        let frame = late_gap_frame(timestamps.clone(), late_gap);
        let (kept, _) = prefilter_features(&frame, &ohlcv, &spec).expect("prefilter succeeds");
        kept.names
    };
    assert_eq!(selected(48), selected(49));
    assert!(selected(49).iter().any(|name| name == "probe"));
}

#[test]
fn prefilter_label_fallback_ignores_rows_after_the_fit_window() {
    let (timestamps, quiet) = alternating_close_ohlcv(2_400);
    // Same first 600 bars; afterwards `trending` rises 1% per bar, so only
    // its later bars reach a barrier.
    let mut trending = quiet.clone();
    for i in 600..2_400 {
        let close = trending.close[i - 1] * 1.01;
        trending.open[i] = close;
        trending.high[i] = close;
        trending.low[i] = close;
        trending.close[i] = close;
    }
    let spec = PrefilterSpec {
        insample_frac: 0.25,
        sl_atr_mult: 3.0,
        ..plain_prefilter_spec(3, 0)
    };
    let frame = late_gap_frame(timestamps, 0);
    let run = |ohlcv: &Ohlcv| {
        let (kept, census) = prefilter_features(&frame, ohlcv, &spec).expect("prefilter succeeds");
        (census.label_fell_back_to_forward_return, kept.names)
    };
    assert_eq!(run(&quiet), run(&trending));
}

/// Synthetic block fixture for the volatility-decoupling tests: bars
/// alternate between NARROW-range blocks (decided labels, drift sign known)
/// and WIDE-range blocks (vertical labels), so a range/volatility proxy
/// predicts the label's DECIDEDNESS while a drift-sign proxy predicts its
/// DIRECTION among decided rows.
fn volatility_decoupling_fixture() -> (FeatureFrame, Ohlcv) {
    let n = 300usize;
    let narrow = 0.005f64;
    let wide = 0.045f64;
    let drift = 0.004f64;
    // Blocks: [up][wide][down][wide], 75 bars each.
    let block_len = n / 4;
    let mut close = vec![100.0f64; n];
    let mut range = vec![narrow; n];
    for i in 1..n {
        let block = i / block_len;
        let block_drift = match block {
            0 => drift,
            2 => -drift,
            _ => drift, // wide blocks keep a slow drift too
        };
        if block == 1 || block == 3 {
            range[i] = wide;
        }
        close[i] = close[i - 1] + block_drift;
    }
    let timestamps = neoethos_data::test_fixtures::canonical_test_timestamps(n);
    let high: Vec<f64> = close.iter().zip(&range).map(|(c, r)| c + r).collect();
    let low: Vec<f64> = close.iter().zip(&range).map(|(c, r)| c - r).collect();
    let ohlcv = Ohlcv {
        timestamp: Some(timestamps.clone()),
        open: close.clone(),
        high,
        low,
        close: close.clone(),
        volume: Some(vec![1.0; n]),
    };
    let names = vec![
        "vol_proxy".to_string(),
        "dir_signal".to_string(),
        "noise_x".to_string(),
    ];
    let data = ndarray::Array2::from_shape_fn((n, names.len()), |(i, j)| match j {
        0 => range[i],
        1 => {
            if i < n / 2 {
                1.0
            } else {
                -1.0
            }
        }
        _ => ((i * 7) % 5) as f64,
    });
    let frame = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
        timestamps, names, data,
    )
    .expect("valid volatility-decoupling fixture");
    (frame, ohlcv)
}

fn volatility_decoupling_spec(
    top_k: usize,
    direction_only: bool,
    purge: Vec<String>,
) -> PrefilterSpec {
    PrefilterSpec {
        top_k,
        insample_frac: 1.0,
        min_per_tf: 0,
        // The labeller's ATR is a TRUE RANGE mean (high-low plus the gap to
        // the previous close), so a drifting bar's TR is drift + range. With
        // narrow TR 0.009 and sl 3.0 the stop is 0.027: the up barrier decides
        // at bar 9 and the down barrier at bar 6, inside this horizon; the
        // WIDE block (TR 0.049, stop 0.147) and every mixed-ATR boundary bar
        // stay vertical for the full horizon, so every decided row has the
        // narrow range and the direction proxy matches the drift sign.
        max_hold_bars: 10,
        atr_period: 2,
        sl_atr_mult: 3.0,
        rr: 1.5,
        round_trip_cost_px: 0.0,
        score: if direction_only {
            PrefilterScoreV1::DirectionOnly
        } else {
            PrefilterScoreV1::Correlation
        },
        purge_prefixes: purge,
        audit_ranking: true,
        cost_symmetric: false,
    }
}

#[test]
fn direction_only_ranking_scores_direction_on_decided_rows_only() {
    // The knob mechanics: each direction correlation is computed on the
    // rows where that direction label is DECIDED (+1/-1). A direction
    // signal diluted by vertical rows scores higher under direction-only
    // than under the default full-window correlation, and a feature that
    // is constant among decided rows (the range proxy) becomes unrankable
    // under direction-only while staying rankable (near zero) by default.
    let (frame, ohlcv) = volatility_decoupling_fixture();
    let default_spec = volatility_decoupling_spec(2, false, Vec::new());
    let (_, default_census, default_ranking) =
        prefilter_features_with_ranking(&frame, &ohlcv, &default_spec)
            .expect("default ranking succeeds");
    assert!(
        !default_census.label_fell_back_to_forward_return,
        "the fixture must produce decided first-passage labels"
    );
    assert!(
        default_census.label_up >= 50 && default_census.label_down >= 50,
        "both directions must decide in the fixture: up={} down={}",
        default_census.label_up,
        default_census.label_down
    );
    let default_score = |name: &str| {
        default_ranking
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| entry.score)
            .unwrap_or(f64::NAN)
    };
    // Full-window correlation of the direction signal is diluted by the
    // vertical (0-label) rows: roughly sqrt(decided fraction).
    let full = default_score("dir_signal");
    assert!(
        full.is_finite() && (0.4..0.9).contains(&full),
        "default ranking dilutes the direction signal with vertical rows, got {full}"
    );
    // The range proxy stays rankable by default.
    assert!(default_score("vol_proxy").is_finite());

    let direction_only_spec = volatility_decoupling_spec(2, true, Vec::new());
    let (_, direction_census, direction_ranking) =
        prefilter_features_with_ranking(&frame, &ohlcv, &direction_only_spec)
            .expect("direction-only ranking succeeds");
    assert!(
        !direction_census.label_fell_back_to_forward_return,
        "direction-only fixture must keep decided labels"
    );
    let direction_entry = |name: &str| {
        direction_ranking
            .iter()
            .find(|entry| entry.name == name)
            .cloned()
    };
    let dir = direction_entry("dir_signal").expect("dir_signal present");
    assert!(
        dir.score > 0.9,
        "direction-only ranking must score the direction signal near 1.0, got {}",
        dir.score
    );
    assert!(
        dir.score > full + 0.1,
        "direction-only ranking must beat the diluted full-window score ({full})"
    );
    let vol = direction_entry("vol_proxy").expect("vol_proxy present");
    assert!(
        vol.score.abs() < 0.05,
        "direction-only ranking must not manufacture directional content for the range proxy, got {}",
        vol.score
    );
}

#[test]
fn the_over_error_score_prefers_many_rows_to_a_few_lucky_ones() {
    // 1,500 bars that swing: a column that knows a little about every bar,
    // against a daily one with values on the last ten days only.
    let n = 1_500usize;
    let close: Vec<f64> = (0..n)
        .map(|i| 100.0 + (i as f64 / 9.0).sin() + (i as f64 / 23.0).cos())
        .collect();
    let timestamps = neoethos_data::test_fixtures::canonical_test_timestamps(n);
    let ohlcv = Ohlcv {
        timestamp: Some(timestamps.clone()),
        open: close.clone(),
        high: close.iter().map(|c| c + 0.02).collect(),
        low: close.iter().map(|c| c - 0.02).collect(),
        close: close.clone(),
        volume: Some(vec![1.0; n]),
    };
    let ahead = |i: usize| close[(i + 4).min(n - 1)] - close[i];
    let noise = |i: usize| ((i * 7_919) % 1_009) as f64 / 1_009.0 - 0.5;
    let names = ["weak", "lucky", "filler"].map(String::from).to_vec();
    let data = ndarray::Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => ahead(i) + 5.0 * noise(i),
        1 if i < n - 240 => f64::NAN,
        1 => close[(i / 24 * 24 + 26).min(n - 1)] - close[i / 24 * 24 + 2],
        _ => noise(i + 77),
    });
    let frame = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
        timestamps, names, data,
    )
    .expect("fixture");
    let mut spec = volatility_decoupling_spec(1, false, Vec::new());
    let mut table = |score: PrefilterScoreV1| {
        spec.score = score;
        let (kept, _, ranking) =
            prefilter_features_with_ranking(&frame, &ohlcv, &spec).expect("ranking");
        assert_eq!(ranking.iter().filter(|c| c.competitive).count(), 1);
        for column in &ranking {
            assert_eq!(column.kept, kept.names.contains(&column.name));
            assert!(!column.forced && !column.purged);
        }
        ranking
    };
    let (bare, over_error) = (
        table(PrefilterScoreV1::Correlation),
        table(PrefilterScoreV1::OverError),
    );
    assert_eq!(
        (bare[0].name.as_str(), over_error[0].name.as_str()),
        ("lucky", "weak")
    );
    let rows = |name: &str| {
        over_error
            .iter()
            .find(|c| c.name == name)
            .expect("column")
            .rows
    };
    assert!(rows("weak") == n - 10 && rows("lucky") < 240);
}

#[test]
fn volatility_purge_excludes_family_from_ranking_and_kept_set() {
    let (frame, ohlcv) = volatility_decoupling_fixture();
    // Without the purge, all three columns fit inside top-2 and the
    // volatility proxy survives.
    let (kept, _) = prefilter_features(
        &frame,
        &ohlcv,
        &volatility_decoupling_spec(2, false, Vec::new()),
    )
    .expect("unpurged top-2 succeeds");
    assert!(kept.names.iter().any(|n| n == "vol_proxy"));
    // With the family purged the same top-2 must exclude it by name; a
    // purged column is dropped from the ranking and cannot be resurrected
    // by the per-TF quota or the seed-template force-keep.
    let (kept_purged, census) = prefilter_features(
        &frame,
        &ohlcv,
        &volatility_decoupling_spec(2, false, vec!["vol".to_string()]),
    )
    .expect("purged top-2 succeeds");
    assert!(
        !kept_purged.names.iter().any(|n| n == "vol_proxy"),
        "purged volatility family must not survive top-K: {:?}",
        kept_purged.names
    );
    assert_eq!(kept_purged.names.len(), 2);
    assert_eq!(census.columns_kept, 2);
    // Purge entries are FAMILY prefixes matched against the
    // timeframe-stripped column name, so a plain `vol` purges a higher-TF
    // spelling too, while a timeframe-qualified entry matches nothing
    // (documented, not silent).
    let (kept_h1, _) = prefilter_features(
        &frame,
        &ohlcv,
        &volatility_decoupling_spec(2, false, vec!["H1_vol".to_string()]),
    )
    .expect("prefixed purge top-2 succeeds");
    assert!(
        kept_h1.names.iter().any(|n| n == "vol_proxy"),
        "a timeframe-qualified purge entry must not match the base spelling"
    );
}
/// A trending series with real intrabar range must produce DECIDED
/// first-passage labels — otherwise the prefilter's new target carries no
/// information and the degenerate-label guard would silently take the run back
/// to the 1-bar forward return.
#[test]
fn first_passage_labels_decide_on_a_trending_series_and_are_fully_counted() {
    let n = 600usize;
    let mut close = Vec::with_capacity(n);
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    for i in 0..n {
        // Slow uptrend with a small oscillation, and a real high/low range so
        // the ATR is non-degenerate and the upper barrier is reachable.
        let c = 1.1000 + (i as f64) * 0.00005 + 0.0002 * ((i as f64) * 0.3).sin();
        close.push(c);
        high.push(c + 0.0004);
        low.push(c - 0.0004);
    }
    let timestamps = neoethos_data::test_fixtures::canonical_test_timestamps(n);
    let ohlcv = Ohlcv {
        timestamp: Some(timestamps.clone()),
        open: close.clone(),
        high,
        low,
        close,
        volume: Some(vec![1.0; n]),
    };
    let spec = PrefilterSpec {
        top_k: 4,
        insample_frac: 0.8,
        min_per_tf: 0,
        max_hold_bars: 40,
        atr_period: 14,
        sl_atr_mult: 1.0,
        rr: 2.0,
        round_trip_cost_px: 0.0,
        score: PrefilterScoreV1::Correlation,
        purge_prefixes: Vec::new(),
        audit_ranking: false,
        cost_symmetric: false,
    };
    let (labels, census) = first_passage_labels(&ohlcv, &spec);
    assert_eq!(labels.long.len(), n);
    assert_eq!(labels.short.len(), n);
    // Each direction's four buckets, plus the shared undefined count, must cover
    // every bar exactly once. An uncounted bar is a silent drop.
    let counted_long = census.label_up
        + census.label_down
        + census.label_vertical
        + census.label_ambiguous
        + census.label_undefined;
    let counted_short = census.label_short_win
        + census.label_short_loss
        + census.label_vertical_short
        + census.label_ambiguous_short
        + census.label_undefined;
    assert_eq!(
        counted_long, n,
        "long census does not cover every bar ({census:?})"
    );
    assert_eq!(
        counted_short, n,
        "short census does not cover every bar ({census:?})"
    );
    assert!(
        census.label_up > 0,
        "an uptrending series with a reachable 2-ATR target must produce upper-barrier hits, \
         got {census:?}"
    );
    // The SHORT label is a different question and must be answered separately —
    // the defect this replaced ranked features by a long-only label while the GA
    // trades both directions. On an uptrend the short trade mostly stops out.
    assert!(
        census.label_short_loss > 0,
        "the short direction must be labelled at all, got {census:?}"
    );
    assert!(
        census.label_short_loss > census.label_short_win,
        "on an uptrend a short's stop should be reached more often than its target, got \
         {census:?}"
    );
}

/// The cost is charged so that a LOSS costs exactly one stop distance NET.
///
/// The barrier that used to sit at `entry - stop - cost` made a loss rarer than
/// the cost model implies; it belongs at `entry - stop + cost`, i.e. BOTH of a
/// long's barriers move up by the cost, and both of a short's move down.
#[test]
fn the_round_trip_cost_moves_both_barriers_the_same_way() {
    // Flat series: only the cost decides where the barriers sit, so a series
    // that drifts by exactly one stop-plus-cost must resolve, and one that
    // drifts by one stop-minus-cost must not.
    let n = 400usize;
    let close: Vec<f64> = (0..n).map(|i| 1.1000 - (i as f64) * 0.000_01).collect();
    let ohlcv = Ohlcv {
        timestamp: Some((0..n as i64).collect()),
        open: close.clone(),
        high: close.iter().map(|c| c + 0.000_05).collect(),
        low: close.iter().map(|c| c - 0.000_05).collect(),
        close,
        volume: Some(vec![1.0; n]),
    };
    let spec = |cost: f64| PrefilterSpec {
        top_k: 4,
        insample_frac: 0.8,
        min_per_tf: 0,
        max_hold_bars: 60,
        atr_period: 14,
        sl_atr_mult: 1.0,
        rr: 2.0,
        round_trip_cost_px: cost,
        score: PrefilterScoreV1::Correlation,
        purge_prefixes: Vec::new(),
        audit_ranking: false,
        cost_symmetric: false,
    };
    let (_, free) = first_passage_labels(&ohlcv, &spec(0.0));
    let (_, charged) = first_passage_labels(&ohlcv, &spec(0.0005));
    // Charging cost pulls a long's STOP up (closer to a falling price), so on a
    // downtrend the long stops out at least as often as it did for free.
    assert!(
        charged.label_down >= free.label_down,
        "charging the round trip must not make a long's stop HARDER to reach: free={free:?} \
         charged={charged:?}"
    );
}

/// Deterministic drifting series for the label-cost census tests.
///
/// Constant per-bar range + a mild upward drift ⇒ near-constant rolling ATR,
/// so every bar's stop distance is the same and — at rr == 1 — the ONLY
/// asymmetry between the two barriers is the round-trip cost treatment. The
/// drift is small enough to keep the symmetric race near 50/50 (see the
/// census test's tolerances) but keeps the series "trending" rather than
/// white noise. xorshift64*: deterministic, no RNG dependency.
fn label_cost_balance_fixture() -> (Ohlcv, f64) {
    let n = 8000usize;
    let range = 0.0002f64;
    let drift = 0.000_002f64;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_unit = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f64) / (1u64 << 30) as f64 // [0, 2)
    };
    let mut close = vec![1.1000f64; n];
    for i in 1..n {
        close[i] = close[i - 1] + drift + (next_unit() - 1.0) * range;
    }
    let timestamps = neoethos_data::test_fixtures::canonical_test_timestamps(n);
    let high: Vec<f64> = close.iter().map(|c| c + range).collect();
    let low: Vec<f64> = close.iter().map(|c| c - range).collect();
    let ohlcv = Ohlcv {
        timestamp: Some(timestamps),
        open: close.clone(),
        high,
        low,
        close,
        volume: Some(vec![1.0; n]),
    };
    // True range is constant: high-low = 2·range = 0.0004, so ATR = 0.0004 and
    // the stop distance (sl_atr_mult = 1.0) is 0.0004. Cost = 0.00016:
    // legacy puts the loss barrier at 0.0004-0.00016 = 0.00024 (1.2 bar steps)
    // and the take at 0.0004+0.00016 = 0.00056 → ~80/20 decided census (inside
    // the pinned 70-90 window). Symmetric shifts both barriers to 0.00056 →
    // a fair 50/50 race.
    (ohlcv, 0.00016f64)
}

/// THE DEFECT AND THE FIX, in one assertion pair.
///
/// The legacy (default) cost treatment ADDS the round-trip cost to the take
/// distance and SUBTRACTS it from the stop distance. In net-P&L terms that
/// is correct (a win nets exactly the take, a loss exactly the stop), but
/// first passage is a race in PRICE space, so the nearer stop barrier is hit
/// ~80% of the time on a near-driftless series — the label is ~80% losing BY
/// CONSTRUCTION, and the ranking/GA inherit that tilt. That ~80% is
/// EXPECTED behaviour for the default and is pinned here as such, not as a
/// regression.
///
/// With cost_symmetric, the cost is ADDED TO BOTH barrier distances: each
/// side must clear its own distance PLUS the round trip (the same both-ways
/// charge neoethos_models' symmetric label geometry applies), so at rr == 1
/// the decided census is ~50/50 — a fair up/down race.
#[test]
fn label_cost_symmetric_balances_decided_census_while_default_tilts_toward_losses() {
    let (ohlcv, cost) = label_cost_balance_fixture();
    let spec = |symmetric: bool| PrefilterSpec {
        top_k: 4,
        insample_frac: 1.0,
        min_per_tf: 0,
        max_hold_bars: 64,
        atr_period: 14,
        sl_atr_mult: 1.0,
        rr: 1.0,
        round_trip_cost_px: cost,
        score: PrefilterScoreV1::Correlation,
        purge_prefixes: Vec::new(),
        audit_ranking: false,
        cost_symmetric: symmetric,
    };
    let (_, legacy) = first_passage_labels(&ohlcv, &spec(false));
    let (_, symmetric) = first_passage_labels(&ohlcv, &spec(true));

    let decided = legacy.label_up + legacy.label_down;
    assert!(
        decided >= 6000,
        "fixture must mostly decide inside the horizon: {legacy:?}"
    );
    let legacy_down_pct = 100.0 * legacy.label_down as f64 / decided as f64;
    assert!(
        (70.0..=90.0).contains(&legacy_down_pct),
        "legacy cost treatment must tilt the decided census toward losses (~80%), got {legacy_down_pct:.1}% down ({legacy:?})"
    );

    let decided_symmetric = symmetric.label_up + symmetric.label_down;
    assert!(
        decided_symmetric >= 6000,
        "symmetric mode must keep a high decision rate: {symmetric:?}"
    );
    let symmetric_up_pct = 100.0 * symmetric.label_up as f64 / decided_symmetric as f64;
    assert!(
        (45.0..=55.0).contains(&symmetric_up_pct),
        "symmetric cost must balance the decided census (up≈down), got {symmetric_up_pct:.1}% up ({symmetric:?})"
    );

    // The SHORT label mirrors the long: same tilt in legacy mode, same
    // balance in symmetric mode.
    let legacy_short_decided = legacy.label_short_win + legacy.label_short_loss;
    let legacy_short_loss_pct =
        100.0 * legacy.label_short_loss as f64 / legacy_short_decided as f64;
    assert!(
        (70.0..=90.0).contains(&legacy_short_loss_pct),
        "legacy short label must tilt toward losses too, got {legacy_short_loss_pct:.1}% ({legacy:?})"
    );
    let symmetric_short_decided = symmetric.label_short_win + symmetric.label_short_loss;
    let symmetric_short_win_pct =
        100.0 * symmetric.label_short_win as f64 / symmetric_short_decided as f64;
    assert!(
        (45.0..=55.0).contains(&symmetric_short_win_pct),
        "symmetric short label must balance (win≈loss), got {symmetric_short_win_pct:.1}% ({symmetric:?})"
    );
}

/// The opt-in knob must not move a single default-run label: with
/// cost_symmetric == false the produced vectors are byte-identical to the
/// legacy barrier formula, replicated here as an independent oracle
/// (both of a long's barriers shift UP by the cost, both of a short's shift
/// DOWN — the pre-knob math).
#[test]
fn default_label_cost_treatment_is_byte_identical_to_legacy_barrier_math() {
    let (ohlcv, cost) = label_cost_balance_fixture();
    let spec = PrefilterSpec {
        top_k: 4,
        insample_frac: 1.0,
        min_per_tf: 0,
        max_hold_bars: 40,
        atr_period: 14,
        sl_atr_mult: 1.0,
        rr: 1.0,
        round_trip_cost_px: cost,
        score: PrefilterScoreV1::Correlation,
        purge_prefixes: Vec::new(),
        audit_ranking: false,
        cost_symmetric: false,
    };
    let (actual, _) = first_passage_labels(&ohlcv, &spec);

    let n = ohlcv.close.len();
    let atr = rolling_atr_f64(&ohlcv, spec.atr_period);
    let hold = spec.max_hold_bars.max(1);
    let mut long = vec![f64::NAN; n];
    let mut short = vec![f64::NAN; n];
    for i in 0..n {
        let entry = ohlcv.close[i];
        let a = atr[i];
        if !entry.is_finite() || !a.is_finite() || a <= 0.0 || i + 1 >= n {
            long[i] = 0.0;
            short[i] = 0.0;
            continue;
        }
        let take_distance = a;
        let stop_distance = a;
        // Legacy barriers, long and short.
        let long_tp = entry + take_distance + cost;
        let long_sl = entry - stop_distance + cost;
        let short_tp = entry - take_distance - cost;
        let short_sl = entry + stop_distance - cost;
        let horizon_end = (i + hold).min(n - 1);
        for f in (i + 1)..=horizon_end {
            let hi = ohlcv.high[f];
            let lo = ohlcv.low[f];
            let hi_ok = hi.is_finite();
            let lo_ok = lo.is_finite();
            if long[i].is_nan() {
                let both = hi_ok && hi >= long_tp && lo_ok && lo <= long_sl;
                let up = hi_ok && hi >= long_tp;
                let down = lo_ok && lo <= long_sl;
                if both || up || down {
                    long[i] = if both {
                        0.0
                    } else if up {
                        1.0
                    } else {
                        -1.0
                    };
                }
            }
            if short[i].is_nan() {
                let both = lo_ok && lo <= short_tp && hi_ok && hi >= short_sl;
                let win = lo_ok && lo <= short_tp;
                let loss = hi_ok && hi >= short_sl;
                if both || win || loss {
                    short[i] = if both {
                        0.0
                    } else if win {
                        1.0
                    } else {
                        -1.0
                    };
                }
            }
            if !long[i].is_nan() && !short[i].is_nan() {
                break;
            }
        }
        if long[i].is_nan() {
            long[i] = 0.0;
        }
        if short[i].is_nan() {
            short[i] = 0.0;
        }
    }
    let first_diff = actual
        .long
        .iter()
        .zip(long.iter())
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits())
        .map(|(idx, (a, b))| format!("idx {idx} actual {a:?} oracle {b:?}"));
    assert!(
        actual.long == long,
        "default (cost_symmetric=false) long labels must be byte-identical to the legacy math; first diff: {first_diff:?}"
    );
    assert_eq!(
        actual.short, short,
        "default (cost_symmetric=false) short labels must be byte-identical to the legacy math"
    );
}

/// Cheap feature ranking must run once inside the already-separated selection
/// window. Its final label horizon is embargoed so the target cannot look past
/// the fit boundary; expensive CPCV belongs to finalist validation.
#[test]
fn prefilter_uses_one_label_safe_selection_window() {
    let base = PrefilterSpec {
        top_k: 4,
        insample_frac: 0.8,
        min_per_tf: 0,
        max_hold_bars: 40,
        atr_period: 14,
        sl_atr_mult: 1.0,
        rr: 2.0,
        round_trip_cost_px: 0.0,
        score: PrefilterScoreV1::Correlation,
        purge_prefixes: Vec::new(),
        audit_ranking: false,
        cost_symmetric: false,
    };
    let (windows, available) = prefilter_fit_windows(10_000, &base);
    assert_eq!(
        windows.len(),
        1,
        "raw columns must be ranked once before the GA"
    );
    assert_eq!(available, 0, "prefilter does not execute CPCV folds");
    assert_eq!(windows[0].len(), 7_960);
    assert_eq!(windows[0].first(), Some(&0));
    assert_eq!(windows[0].last(), Some(&7_959));
    assert!(
        windows[0].last().copied().unwrap() + base.max_hold_bars < 8_000,
        "the label horizon must end inside the 80% fit boundary"
    );
}

/// The whole point of the f64 pairwise rewrite: a column whose leading rows are
/// NaN must be RANKED on its finite rows, not scored 0.0 and swept aside by a
/// stable-sort tie-break. Here the NaN-prefixed column is the ONLY informative
/// one, so the old code would have discarded it.
#[test]
fn a_nan_prefixed_column_is_ranked_on_its_finite_rows_not_scored_zero() {
    let n = 800usize;
    let timestamps = neoethos_data::test_fixtures::canonical_test_timestamps(n);
    let mut close = Vec::with_capacity(n);
    for i in 0..n {
        // Alternating market legs make the first-passage label genuinely
        // non-constant. The old monotonic ramp produced almost exclusively
        // `+1`, so even a column equal to that label had zero variance and
        // could not be ranked by Pearson correlation.
        close.push(1.1000 + 0.0030 * ((i as f64) * 0.05).sin());
    }
    let ohlcv = Ohlcv {
        timestamp: Some(timestamps.clone()),
        open: close.clone(),
        high: close.iter().map(|c| c + 0.0004).collect(),
        low: close.iter().map(|c| c - 0.0004).collect(),
        close: close.clone(),
        volume: Some(vec![1.0; n]),
    };
    let spec = PrefilterSpec {
        top_k: 1,
        insample_frac: 1.0,
        min_per_tf: 0,
        max_hold_bars: 40,
        atr_period: 14,
        sl_atr_mult: 1.0,
        rr: 2.0,
        round_trip_cost_px: 0.0,
        score: PrefilterScoreV1::Correlation,
        purge_prefixes: Vec::new(),
        audit_ranking: false,
        cost_symmetric: false,
    };
    let (labels, _) = first_passage_labels(&ohlcv, &spec);
    let distinct_finite_labels = labels
        .long
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .map(f64::to_bits)
        .collect::<std::collections::HashSet<_>>();
    assert!(
        distinct_finite_labels.len() > 1,
        "the correlation fixture itself must have a non-constant target"
    );

    // Column 0: the LONG label itself, with the leading-NaN prefix every aligned
    // higher-timeframe column carries. Column 1: pure noise.
    //
    // `.long` is named explicitly because the label is no longer one series. It
    // used to be a single long-only vector, which ranked features by what
    // predicted a one-ATR DECLINE while the GA trades both directions; it is now
    // one series per direction and a column is scored against both, keeping
    // whichever it predicts better. This test copies the long lane, so it still
    // asserts exactly what it always did — a column that IS the target must
    // survive the prefilter — and it can no longer pass by accident on a lane it
    // did not mean to name.
    let names = vec!["H1_informative".to_string(), "base_noise".to_string()];
    let data = ndarray::Array2::from_shape_fn((n, 2), |(i, j)| match j {
        0 => {
            if i < 60 {
                f64::NAN
            } else {
                labels.long[i]
            }
        }
        _ => ((i % 7) as f64) - 3.0,
    });
    let frame = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
        timestamps, names, data,
    )
    .expect("valid f64 non-finite fixture");

    let (kept, census) = prefilter_features(&frame, &ohlcv, &spec).expect("prefilter succeeds");
    assert!(
        !census.label_fell_back_to_forward_return,
        "the fixture must exercise the first-passage target, not the fallback ({census:?})"
    );
    assert!(
        kept.names.iter().any(|n| n == "H1_informative"),
        "the NaN-prefixed informative column must survive the prefilter; the pre-2026-08-09 \
         f32 code scored it exactly 0.0 and dropped it. kept = {:?}, census = {census:?}",
        kept.names
    );
    assert!(
        census.columns_with_nonfinite_rows >= 1,
        "the skipped rows must be COUNTED, not hidden ({census:?})"
    );
}

#[test]
fn compute_discovery_forward_test_artifacts_returns_empty_for_empty_portfolio() {
    let config = DiscoveryConfig::default();
    let (_, _, holdout_scope, features, ohlcv) = sample_split_search_values();
    let artifacts = compute_discovery_forward_test_artifacts(
        &[],
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &config,
    )
    .expect("empty portfolio should produce zero artifacts");
    assert!(artifacts.is_empty());
}

#[test]
fn discovery_validation_artifacts_reject_tails_missing_features_on_both_routes() {
    let config = DiscoveryConfig::default();
    let portfolio = vec![profitable_gene("alpha-1")];
    let (_, _, holdout_scope, mut tail_features, tail_ohlcv) = sample_split_search_values();
    tail_features.names = vec!["unrelated_feature".to_string()];
    for prop_firm in [false, true] {
        let result = if prop_firm {
            compute_discovery_prop_firm_artifacts(
                &portfolio,
                &["signal".to_string()],
                &tail_features,
                &tail_ohlcv,
                &holdout_scope,
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                &config,
                PropFirmRiskRules::default(),
            )
            .map(|_| ())
        } else {
            compute_discovery_forward_test_artifacts(
                &portfolio,
                &["signal".to_string()],
                &tail_features,
                &tail_ohlcv,
                &holdout_scope,
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                &config,
            )
            .map(|_| ())
        };
        let error = result.expect_err("tail without the effective feature must be rejected");
        assert!(
            error
                .to_string()
                .contains("live feature set is missing 'signal'"),
            "prop_firm={prop_firm}: {error:#}"
        );
    }
}

#[test]
fn compute_discovery_forward_test_artifacts_produces_one_artifact_per_strategy() {
    let mut config = DiscoveryConfig::default();
    config.runtime_overrides.prefilter_top_k = 0;
    let portfolio = vec![profitable_gene("alpha-1"), profitable_gene("alpha-2")];
    let (_, _, holdout_scope, features, ohlcv) = sample_split_search_values();
    let artifacts = compute_discovery_forward_test_artifacts(
        &portfolio,
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &config,
    )
    .expect("forward-test artifacts should build for in-band tail");
    assert_eq!(artifacts.len(), portfolio.len());
    for artifact in &artifacts {
        assert!(artifact.summary().bars > 0);
        assert!(!artifact.strategy_identity().exact_gene_hash().is_empty());
        assert_eq!(artifact.scope(), &holdout_scope);
    }
}

#[test]
fn diagnostic_replay_refuses_ambient_adaptive_stops_that_differ_from_the_sealed_policy() {
    let sealed = crate::stop_target::ResolvedAdaptiveStopsPolicyV1::capture_current()
        .expect("capture the process adaptive-stop recipe");
    ensure_adaptive_stops_policy_matches_sealed(&sealed, &sealed)
        .expect("the identical adaptive-stop policy must pass the replay guard");
    let disabled = crate::stop_target::ResolvedAdaptiveStopsPolicyV1::checked_new(
        sealed.settings().clone(),
        !sealed.enabled(),
        sealed.reward_risk_fallback(),
    )
    .expect("a valid policy with the enable flag toggled");
    let error = ensure_adaptive_stops_policy_matches_sealed(&disabled, &sealed)
        .expect_err("an ambient adaptive-stop policy with a different enable flag must be refused");
    assert!(
        error.to_string().contains("adaptive-stop policy differs"),
        "unexpected guard error: {error}"
    );
    let different_rr = crate::stop_target::ResolvedAdaptiveStopsPolicyV1::checked_new(
        sealed.settings().clone(),
        sealed.enabled(),
        sealed.reward_risk_fallback() * 2.0,
    )
    .expect("a valid policy with a different reward/risk fallback");
    let error = ensure_adaptive_stops_policy_matches_sealed(&different_rr, &sealed)
        .expect_err("an ambient adaptive-stop policy with a different fallback must be refused");
    assert!(
        error.to_string().contains("adaptive-stop policy differs"),
        "unexpected guard error: {error}"
    );
}

#[test]
fn replay_config_parity_guard_rejects_a_reconstructed_risk_change() {
    let mut config = DiscoveryConfig::default();
    config.evaluation_spread_pips = 0.5;
    config.evaluation_commission_per_trade = 9.0;
    config.evaluation_symbol = "EURUSD".to_owned();
    config.evaluation_account_currency = "USD".to_owned();
    let price_hint = Some(1.10);
    let final_gate = 0.5;
    let sealed = config.evaluation_config_with_smc_gate(price_hint, final_gate);
    ensure_research_config_matches_sealed_evaluation(&config, price_hint, final_gate, &sealed)
        .expect("the identical configuration must pass the parity guard");
    let mut changed = config.clone();
    changed.initial_balance += 1.0;
    let error =
        ensure_research_config_matches_sealed_evaluation(&changed, price_hint, final_gate, &sealed)
            .expect_err("a changed initial balance must be refused");
    assert!(
        error.to_string().contains("initial_equity"),
        "unexpected guard error: {error}"
    );
    let mut changed_risk = config.clone();
    changed_risk.risk_per_trade_max *= 2.0;
    let error = ensure_research_config_matches_sealed_evaluation(
        &changed_risk,
        price_hint,
        final_gate,
        &sealed,
    )
    .expect_err("a changed risk band must be refused");
    assert!(
        error.to_string().contains("risk_per_trade_max"),
        "unexpected guard error: {error}"
    );
}

#[test]
fn candidate_cost_variant_diagnostic_matches_the_production_frequency_definition() {
    use chrono::{Datelike, TimeZone, Utc};
    let mut config = DiscoveryConfig::default();
    // Default() deliberately carries NaN cost sentinels; this fixture measures
    // cost sensitivity, so resolve them to a finite baseline first.
    config.evaluation_spread_pips = 0.0;
    config.evaluation_commission_per_trade = 0.0;
    config.evaluation_symbol = "EURUSD".to_owned();
    config.evaluation_account_currency = "USD".to_owned();
    let gene = profitable_gene("cost-diagnostic-alpha");
    let ohlcv = sample_ohlcv();
    let timestamps = ohlcv
        .timestamp
        .as_deref()
        .expect("fixture timestamps must be present");
    let signals: Vec<i8> = (0..timestamps.len())
        .map(|index| if index % 2 == 0 { 1 } else { -1 })
        .collect();
    let confidences = vec![0.9_f64; timestamps.len()];
    let resolver = GeneEvalSettingsResolver::for_slice(
        &config,
        std::iter::once(&gene),
        &ohlcv.high,
        &ohlcv.low,
        &ohlcv.close,
    )
    .expect("settings resolver for the diagnostic fixture");
    let mut settings = resolver.settings_for_gene(&gene);
    // The 100-bar fixture barely moves; force bracket exits so the cost
    // difference is measured on actual closed trades instead of open positions.
    settings.max_hold_bars = 5;
    settings.sl_pips = 0.2;
    settings.tp_pips = 0.4;
    let (month_idx, day_idx) = month_day_indices(timestamps);
    let evaluation_span = (timestamps[0], timestamps[timestamps.len() - 1]);
    let analyzer = quality_analyzer_for_config(&config);
    let old_cost = CandidateCostVariantV1 {
        label: "old_unverified".to_owned(),
        round_trip_cost_pips: 2.5,
        round_trip_commission_per_lot: 9.0,
    };
    let broker_cost = CandidateCostVariantV1 {
        label: "broker_verified".to_owned(),
        round_trip_cost_pips: 0.9,
        round_trip_commission_per_lot: 9.0,
    };
    let old_metrics = evaluate_gene_under_cost_variant(
        &gene.strategy_id,
        &signals,
        &confidences,
        &ohlcv,
        timestamps,
        &month_idx,
        &day_idx,
        &settings,
        config.initial_balance,
        evaluation_span,
        &analyzer,
        &old_cost,
    )
    .expect("old-cost evaluation");
    let broker_metrics = evaluate_gene_under_cost_variant(
        &gene.strategy_id,
        &signals,
        &confidences,
        &ohlcv,
        timestamps,
        &month_idx,
        &day_idx,
        &settings,
        config.initial_balance,
        evaluation_span,
        &analyzer,
        &broker_cost,
    )
    .expect("broker-cost evaluation");
    assert!(
        old_metrics.total_trades > 0,
        "the alternating-signal fixture must produce closed trades"
    );
    assert!(
        broker_metrics.profit_per_trade > old_metrics.profit_per_trade,
        "lower verified costs must improve net expectancy per trade: old {}, broker {}",
        old_metrics.profit_per_trade,
        broker_metrics.profit_per_trade
    );
    // Parity with the production frequency definition: the analyzer counts every
    // WEEKDAY in [first bar, last bar] and scales by the configured trading-days
    // convention. Recompute that independently from the fixture calendar.
    let start = Utc.timestamp_millis_opt(evaluation_span.0).unwrap();
    let end = Utc.timestamp_millis_opt(evaluation_span.1).unwrap();
    let days = (end.date_naive() - start.date_naive()).num_days() as u64 + 1;
    let first_weekday = u64::from(start.weekday().num_days_from_monday());
    let weekdays = (days / 7) * 5
        + (0..days % 7)
            .filter(|offset| (first_weekday + offset) % 7 < 5)
            .count() as u64;
    let expected_trades_per_month = broker_metrics.total_trades as f64
        * crate::quality::current_quality_runtime_overrides().trading_days_per_month
        / weekdays as f64;
    assert!(
        (broker_metrics.trades_per_month - expected_trades_per_month).abs() < 1e-9,
        "seam frequency {} must equal the production weekday definition {}",
        broker_metrics.trades_per_month,
        expected_trades_per_month
    );
    let row = candidate_cost_rows(
        &gene.strategy_id,
        crate::artifact_io::stable_json_hash(&gene).expect("gene hash"),
        &broker_metrics,
        &broker_cost,
        evaluation_span,
    );
    assert_eq!(row.variant, "broker_verified");
    assert_eq!(row.metrics.trades, broker_metrics.total_trades);
    assert_eq!(
        row.metrics.trades_per_month,
        broker_metrics.trades_per_month
    );
    assert_eq!(row.window.start_ms, evaluation_span.0);
    assert_eq!(row.window.end_ms, evaluation_span.1);
    assert!(row.exact_gene_hash.starts_with("fnv64:"));
}
#[test]
fn research_only_oos_document_is_labelled_and_carries_one_entry_per_strategy() {
    let mut config = DiscoveryConfig::default();
    config.mode = DiscoveryMode::PropFirm;
    config.runtime_overrides.prefilter_top_k = 0;
    let portfolio = vec![profitable_gene("alpha-1"), profitable_gene("alpha-2")];
    let (_, _, holdout_scope, features, ohlcv) = sample_split_search_values();
    let threshold = config.evaluation_config(None).smc_gate_threshold;
    let prepared = PreparedLockedHoldoutResearch::new(
        &portfolio,
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &config,
        threshold,
    )
    .expect("prepared research-only OOS evaluation");
    let document = prepared
        .research_only_oos_document(PropFirmRiskRules::default())
        .expect("research-only OOS document");
    assert_eq!(
        document["schema"],
        "neoethos.research-only.oos-evaluation.v1"
    );
    assert_eq!(document["artifact_class"], "ResearchOnly");
    assert_eq!(document["promotion_eligibility"], "NotPromotionEligible");
    assert_eq!(document["authorization_issued"], false);
    assert_eq!(document["evaluation_scope"], "individual_strategies");
    assert_eq!(document["combined_portfolio_evaluated"], false);
    assert!(
        document["warning"]
            .as_str()
            .is_some_and(|warning| warning.contains("NOT broker-quote validated"))
    );
    assert!(
        document["holdout_scope"]["receipt_sha256"]
            .as_str()
            .is_some()
    );
    let strategies = document["strategies"].as_array().expect("strategies array");
    assert_eq!(strategies.len(), portfolio.len());
    for strategy in strategies {
        assert!(
            strategy["exact_gene_hash"]
                .as_str()
                .is_some_and(|hash| !hash.is_empty())
        );
        assert!(strategy["forward_test"]["bars"].as_u64().unwrap_or(0) > 0);
        assert!(strategy["prop_firm_rules"]["all_rules_passed"].is_boolean());
        assert!(strategy["monthly_breakdown"].is_array());
        assert!(strategy["logged_trades"].is_array());
        assert_eq!(strategy["goal_windows"]["mode"], "prop_firm");
        assert_eq!(
            strategy["goal_windows"]["rules"]["require_profit_target"],
            true
        );
    }
    let mut risky_config = config.clone();
    risky_config.mode = DiscoveryMode::Risky;
    let risky = PreparedLockedHoldoutResearch::new(
        &portfolio,
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &risky_config,
        threshold,
    )
    .unwrap();
    let goal = risky
        .goal_window_report(
            &portfolio[0],
            &risky.ordered_signals[0],
            &risky.ordered_confidences[0],
        )
        .unwrap();
    assert_eq!(goal["mode"], "risky");
    assert_eq!(goal["window_days"], 180);
    assert_eq!(goal["target_balance"], 50000.0);
    assert!(goal["windows"].is_array());
    assert!(
        goal.get("rules").is_none(),
        "Risky is not graded by prop rules"
    );
    risky_config.runtime_overrides.risky_survival_only = true;
    let risky_v2 = PreparedLockedHoldoutResearch::new(
        &portfolio,
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &risky_config,
        threshold,
    )
    .unwrap()
    .research_only_oos_document(PropFirmRiskRules::default())
    .unwrap();
    assert_eq!(risky_v2["evaluation_policy"], "risky_goal_survival_v2");
    assert!(risky_v2.get("prop_firm_summary_scope").is_none());
    assert!(
        risky_v2["strategies"]
            .as_array()
            .unwrap()
            .iter()
            .all(|strategy| {
                strategy.get("prop_firm_rules").is_none()
                    && strategy["goal_windows"]["mode"] == "risky"
            })
    );
    config.runtime_overrides.risky_survival_only = true;
    let prop_with_risky_flag = PreparedLockedHoldoutResearch::new(
        &portfolio,
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &config,
        threshold,
    )
    .unwrap()
    .research_only_oos_document(PropFirmRiskRules::default())
    .unwrap();
    assert_eq!(
        prop_with_risky_flag, document,
        "Risky flag cannot change PropFirm reports"
    );
}

#[test]
fn save_forward_test_validation_artifacts_writes_one_file_per_strategy() {
    let dir = temp_dir("forward-test-validations");
    let config = DiscoveryConfig::default();
    let portfolio = vec![profitable_gene("alpha-1")];
    let (receipt, selection_scope, holdout_scope, features, ohlcv) = sample_split_search_values();
    let artifacts = compute_discovery_forward_test_artifacts(
        &portfolio,
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &config,
    )
    .expect("forward-test artifacts should build");

    let result = DiscoveryResult {
        search_input_receipt: receipt,
        selection_scope,
        calibration_scope: None,
        holdout_scope: Some(holdout_scope),
        search_config_hash: STRICT_VALIDATION_SEARCH_CONFIG_HASH.to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio,
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: features.names.clone(),
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: artifacts,
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };

    let written = save_forward_test_validation_artifacts(&dir, &result)
        .expect("forward-test artifacts should persist");
    assert_eq!(written, 1);

    let entries: Vec<_> = std::fs::read_dir(&dir)
        .expect("forward-test dir should exist")
        .filter_map(|entry| entry.ok())
        .collect();
    assert_eq!(entries.len(), 1);
    let payload = std::fs::read_to_string(entries[0].path()).expect("artifact readable");
    assert!(payload.contains(crate::validation::FORWARD_TEST_VALIDATION_ARTIFACT_KIND));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn discovery_profile_exports_forward_test_artifact_count() {
    let config = DiscoveryConfig::default();
    let (receipt, selection_scope, holdout_scope) = sample_split_search_scopes();
    let gene = profitable_gene("alpha-1");
    let summary = crate::validation::ForwardTestSummary {
        bars: 20,
        metrics: BacktestMetrics::from_metric_array([0.0; 11]),
        span_days: 0.0,
    };
    let mut result = DiscoveryResult {
        search_input_receipt: receipt,
        selection_scope,
        calibration_scope: None,
        holdout_scope: Some(holdout_scope.clone()),
        search_config_hash: STRICT_VALIDATION_SEARCH_CONFIG_HASH.to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![gene.clone()],
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: vec![
            ForwardTestValidationArtifactFile::new(
                holdout_scope,
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                &gene,
                summary,
            )
            .expect("strict forward-test fixture"),
        ],
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };
    result.validation_gates.walkforward_passed = true;
    result.validation_gates.cpcv_passed = true;

    let profile = build_discovery_profile(&config, &result);
    assert_eq!(profile.forward_test_validation_artifacts_observed, 1);
}

fn forward_test_artifact_with_metrics(
    gene: &Gene,
    holdout_scope: &CanonicalSearchArtifactScopeV2,
    net_profit: f64,
    trade_count: usize,
) -> ForwardTestValidationArtifactFile {
    let mut metrics_array = [0.0_f64; 11];
    metrics_array[0] = net_profit; // net_profit
    metrics_array[8] = trade_count as f64; // trade_count
    let summary = crate::validation::ForwardTestSummary {
        bars: 20,
        metrics: BacktestMetrics::from_metric_array(metrics_array),
        span_days: 0.0,
    };
    ForwardTestValidationArtifactFile::new(
        holdout_scope.clone(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        gene,
        summary,
    )
    .expect("strict forward-test fixture")
}

fn empty_discovery_result_with_gates(
    walkforward_passed: bool,
    cpcv_passed: bool,
) -> DiscoveryResult {
    let mut gates = DiscoveryValidationGates::pending();
    gates.walkforward_passed = walkforward_passed;
    gates.cpcv_passed = cpcv_passed;
    DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: Vec::new(),
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: Vec::new(),
        validation_gates: gates,
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    }
}

#[test]
fn evidence_bridge_mirrors_discovery_validation_gates_with_no_forward_test_artifacts() {
    let result = empty_discovery_result_with_gates(true, true);
    let error = live_validation_evidence_from_discovery(&result)
        .expect_err("live evidence must reject a missing final portfolio/evidence set");
    assert!(error.to_string().contains("missing"), "{error:#}");
}

#[test]
fn legacy_v2_evidence_bridge_refuses_without_sealed_quote_validated_outer_holdout() {
    let result = strict_split_validation_result(vec![
        profitable_gene("strict-alpha"),
        profitable_gene("strict-beta"),
    ]);
    let error = live_validation_evidence_from_discovery(&result)
        .expect_err("legacy V2 validation diagnostics must not authorize live execution");
    assert!(
        error
            .to_string()
            .contains("explicit sealed quote-validated outer holdout"),
        "unexpected live-evidence refusal: {error:#}"
    );
}

#[test]
fn compute_discovery_prop_firm_artifacts_returns_empty_for_empty_portfolio() {
    let config = DiscoveryConfig::default();
    let (_, _, holdout_scope, features, ohlcv) = sample_split_search_values();
    let artifacts = compute_discovery_prop_firm_artifacts(
        &[],
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &config,
        PropFirmRiskRules::default(),
    )
    .expect("empty portfolio should produce zero artifacts");
    assert!(artifacts.is_empty());
}

#[test]
fn compute_discovery_prop_firm_artifacts_produces_one_artifact_per_strategy() {
    let mut config = DiscoveryConfig::default();
    config.runtime_overrides.prefilter_top_k = 0;
    let portfolio = vec![profitable_gene("alpha-1"), profitable_gene("alpha-2")];
    let (_, _, holdout_scope, features, ohlcv) = sample_split_search_values();
    let artifacts = compute_discovery_prop_firm_artifacts(
        &portfolio,
        &features.names,
        &features,
        &ohlcv,
        &holdout_scope,
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &config,
        PropFirmRiskRules::default(),
    )
    .expect("prop-firm artifacts should build");
    assert_eq!(artifacts.len(), portfolio.len());
    for artifact in &artifacts {
        assert!(!artifact.strategy_identity().exact_gene_hash().is_empty());
        assert_eq!(artifact.scope(), &holdout_scope);
    }
}

#[test]
fn save_prop_firm_validation_artifacts_writes_one_file_per_strategy() {
    let dir = temp_dir("prop-firm-validations");
    let (receipt, selection_scope, holdout_scope) = sample_split_search_scopes();
    let alpha = profitable_gene("alpha-1");
    let artifact = PropFirmRiskValidationArtifactFile::new(
        holdout_scope.clone(),
        STRICT_VALIDATION_SEARCH_CONFIG_HASH,
        &alpha,
        strict_prop_firm_summary(true),
    )
    .expect("strict prop-firm fixture");
    let result = DiscoveryResult {
        search_input_receipt: receipt,
        selection_scope,
        calibration_scope: None,
        holdout_scope: Some(holdout_scope),
        search_config_hash: STRICT_VALIDATION_SEARCH_CONFIG_HASH.to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: vec![alpha],
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: vec![artifact],
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    };

    let written = save_prop_firm_validation_artifacts(&dir, &result)
        .expect("prop-firm artifacts should persist");
    assert_eq!(written, 1);

    let entries: Vec<_> = std::fs::read_dir(&dir)
        .expect("prop-firm dir should exist")
        .filter_map(|entry| entry.ok())
        .collect();
    assert_eq!(entries.len(), 1);
    let payload = std::fs::read_to_string(entries[0].path()).expect("artifact readable");
    assert!(payload.contains(crate::validation::PROP_FIRM_RISK_VALIDATION_ARTIFACT_KIND));

    let _ = std::fs::remove_dir_all(&dir);
}

fn populated_discovery_result(
    canonical_count: usize,
    walkforward_count: usize,
    forward_test_count: usize,
    prop_firm_count: usize,
) -> DiscoveryResult {
    let (receipt, selection_scope, holdout_scope) = sample_split_search_scopes();
    let strategy_count = canonical_count
        .max(walkforward_count)
        .max(forward_test_count)
        .max(prop_firm_count)
        .max(1);
    let portfolio = (0..strategy_count)
        .map(|idx| profitable_gene(&format!("strict-{idx}")))
        .collect::<Vec<_>>();
    let canonical_backtest_artifacts = portfolio
        .iter()
        .take(canonical_count)
        .map(|gene| {
            CanonicalBacktestArtifactFile::new(
                selection_scope.clone(),
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                gene,
                BacktestMetrics::from_metric_array([0.0; 11]),
            )
            .expect("strict canonical fixture")
        })
        .collect();
    let walkforward_validation_artifacts = portfolio
        .iter()
        .take(walkforward_count)
        .map(|gene| {
            WalkforwardValidationArtifactFile::new(
                selection_scope.clone(),
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                gene,
                sample_walkforward_summary(),
            )
            .expect("strict walk-forward fixture")
        })
        .collect();
    let forward_test_validation_artifacts = portfolio
        .iter()
        .take(forward_test_count)
        .map(|gene| forward_test_artifact_with_metrics(gene, &holdout_scope, 1.0, 1))
        .collect();
    let prop_firm_validation_artifacts = portfolio
        .iter()
        .take(prop_firm_count)
        .map(|gene| {
            PropFirmRiskValidationArtifactFile::new(
                holdout_scope.clone(),
                STRICT_VALIDATION_SEARCH_CONFIG_HASH,
                gene,
                strict_prop_firm_summary(true),
            )
            .expect("strict prop-firm fixture")
        })
        .collect();
    DiscoveryResult {
        search_input_receipt: receipt,
        selection_scope,
        calibration_scope: None,
        holdout_scope: Some(holdout_scope),
        search_config_hash: STRICT_VALIDATION_SEARCH_CONFIG_HASH.to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio,
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: vec!["signal".to_string()],
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts,
        walkforward_validation_artifacts,
        forward_test_validation_artifacts,
        prop_firm_validation_artifacts,
        funnel_profile: None,

        effective_smc_gate_threshold: f64::NAN,
    }
}

#[test]
fn discovery_validation_evidence_manifest_rejects_missing_live_sim_evidence() {
    let result = populated_discovery_result(1, 1, 1, 1);
    let err = discovery_validation_evidence_manifest(&result)
        .expect_err("manifest must surface missing live-sim evidence");
    assert!(err.to_string().contains("live_execution_simulation_hash"));
}

#[test]
fn discovery_validation_evidence_manifest_rejects_missing_walkforward_evidence() {
    let result = populated_discovery_result(1, 0, 1, 1);
    let err = discovery_validation_evidence_manifest(&result)
        .expect_err("manifest must surface missing walkforward evidence");
    assert!(err.to_string().contains("walkforward_validation_hash"));
}

#[test]
fn discovery_per_kind_evidence_hashes_returns_some_only_for_present_kinds() {
    let result = populated_discovery_result(1, 0, 1, 1);
    let hashes = discovery_per_kind_evidence_hashes(&result)
        .expect("per-kind hash extraction should succeed");
    assert!(hashes.canonical_backtest.is_some());
    assert!(hashes.walkforward.is_none());
    assert!(hashes.forward_test.is_some());
    assert!(hashes.prop_firm.is_some());
    assert!(hashes.live_execution_simulation.is_none());
}

#[test]
fn discovery_per_kind_evidence_hashes_returns_none_for_empty_result() {
    let result = populated_discovery_result(0, 0, 0, 0);
    let hashes = discovery_per_kind_evidence_hashes(&result)
        .expect("per-kind hash extraction should succeed");
    assert!(hashes.canonical_backtest.is_none());
    assert!(hashes.walkforward.is_none());
    assert!(hashes.forward_test.is_none());
    assert!(hashes.prop_firm.is_none());
    assert!(hashes.live_execution_simulation.is_none());
}

#[test]
fn lossy_manifest_accepts_complete_producer_side_evidence() {
    let result = populated_discovery_result(1, 1, 1, 1);
    let manifest = discovery_validation_evidence_manifest_excluding_live_sim(&result)
        .expect("lossy manifest should accept complete producer-side evidence");
    assert!(
        manifest
            .live_execution_simulation_hash
            .starts_with("deferred:")
    );
}

#[test]
fn lossy_manifest_still_rejects_missing_producer_side_evidence() {
    let result = populated_discovery_result(1, 0, 1, 1);
    let err = discovery_validation_evidence_manifest_excluding_live_sim(&result)
        .expect_err("lossy manifest must still reject missing walk-forward");
    assert!(err.to_string().contains("walkforward_validation_hash"));
}

#[test]
fn all_producer_kinds_present_ignores_live_sim() {
    let hashes = DiscoveryPerKindEvidenceHashes {
        canonical_backtest: Some("h1".into()),
        walkforward: Some("h2".into()),
        forward_test: Some("h3".into()),
        prop_firm: Some("h4".into()),
        live_execution_simulation: None,
    };
    assert!(hashes.all_producer_kinds_present());
    assert!(!hashes.all_present());
}

#[test]
fn full_validation_chain_with_complete_producer_evidence_passes_lossy_manifest() {
    // Build a result with all four producer-side artifact kinds populated.
    let result = populated_discovery_result(2, 2, 2, 2);

    // 1. Per-kind hashes know which kinds are present.
    let hashes = discovery_per_kind_evidence_hashes(&result)
        .expect("per-kind hash extraction should succeed");
    assert!(hashes.canonical_backtest.is_some());
    assert!(hashes.walkforward.is_some());
    assert!(hashes.forward_test.is_some());
    assert!(hashes.prop_firm.is_some());
    assert!(hashes.live_execution_simulation.is_none());
    assert!(hashes.all_producer_kinds_present());
    assert!(!hashes.all_present()); // live-sim missing keeps full check off

    // 2. Strict manifest rejects on missing live-sim.
    let strict_err = discovery_validation_evidence_manifest(&result)
        .expect_err("strict manifest must reject when live-sim hash is empty");
    assert!(strict_err.to_string().contains("live_execution_simulation"));

    // 3. Lossy manifest accepts the same result.
    let lossy = discovery_validation_evidence_manifest_excluding_live_sim(&result)
        .expect("lossy manifest accepts complete producer-side evidence");
    assert!(
        lossy
            .live_execution_simulation_hash
            .starts_with("deferred:")
    );

    // 4. Legacy producer-side diagnostics do not authorize live execution.
    // Promotion requires the separate sealed quote-validated outer holdout.
    let mut result_for_evidence = result.clone();
    result_for_evidence.validation_gates.walkforward_passed = true;
    result_for_evidence.validation_gates.cpcv_passed = true;
    let error = live_validation_evidence_from_discovery(&result_for_evidence)
        .expect_err("legacy producer evidence must not mint live authority");
    assert!(
        error
            .to_string()
            .contains("explicit sealed quote-validated outer holdout"),
        "unexpected live-evidence refusal: {error:#}"
    );

    // 5. Profile carries the same data without re-deriving anything.
    let profile = build_discovery_profile(&DiscoveryConfig::default(), &result_for_evidence);
    // The Phase 49 prop-firm count IS sourced from the artifact
    // vector directly (not from validation_gates), so it should
    // reflect the constructed fixture.
    assert_eq!(profile.prop_firm_validation_artifacts_observed, 2);
    assert_eq!(profile.forward_test_validation_artifacts_observed, 2);
    assert!(!profile.validation_evidence_complete); // live-sim still missing
    assert!(
        profile
            .validation_evidence_missing_kinds
            .iter()
            .any(|k| k == "live_execution_simulation")
    );
    // Producer-side completeness is true (all four kinds present).
    assert!(
        profile
            .validation_evidence_hashes
            .all_producer_kinds_present()
    );
}

#[test]
fn discovery_run_profile_records_typed_determinism_policy() {
    // The OnceLock-installed determinism policy may carry whatever
    // any earlier test in this process installed, so we assert only
    // that the profile carries one of the three legal variants —
    // every one of which is serializable, which is the property the
    // promotion-readiness runbook documents.
    let config = DiscoveryConfig::default();
    let result = populated_discovery_result(0, 0, 0, 0);
    let profile = build_discovery_profile(&config, &result);
    match profile.determinism_policy {
        DeterminismPolicy::Deterministic { seed: _ }
        | DeterminismPolicy::BestEffort
        | DeterminismPolicy::NonDeterministicAllowed => {}
    }
}

/// A legacy profile cannot mint engine evidence from process-global state.
#[test]
fn discovery_run_profile_leaves_engine_identity_empty_without_a_run_receipt() {
    let profile = build_discovery_profile(
        &DiscoveryConfig::default(),
        &populated_discovery_result(0, 0, 0, 0),
    );
    assert!(profile.population_eval_engines.is_empty());
    let json = serde_json::to_string(&profile).unwrap();
    assert!(json.contains("\"population_eval_engines\":[]"), "{json}");
}

#[test]
fn discovery_run_profile_records_opt_in_risky_limits_without_changing_legacy_shape() {
    let mut config = DiscoveryConfig::default();
    let result = populated_discovery_result(0, 0, 0, 0);
    let legacy = serde_json::to_value(build_discovery_profile(&config, &result)).unwrap();
    assert!(legacy.get("risky_limits_policy").is_none());
    config.mode = DiscoveryMode::Risky;
    config.risky_limits_policy =
        Some(neoethos_core::domain::risky_mode::RiskyLimitsPolicy::PerTradeOnlyV1);
    let current = serde_json::to_value(build_discovery_profile(&config, &result)).unwrap();
    assert_eq!(current["risky_limits_policy"], "per_trade_only_v1");
}

#[test]
fn discovery_run_profile_persists_the_full_run_scoped_execution_receipt_v2() {
    let mut result = populated_discovery_result(0, 0, 0, 0);
    result.funnel_profile = Some(crate::funnel_profile::FunnelProfile::new("EURUSD", "M1"));
    let run = crate::population_engine_run_receipt_v1::begin_population_engine_run_v1(
        &result.selection_scope,
    )
    .unwrap();
    run.record_successful_population(crate::engine_identity::PopulationEvalEngine::Cpu, 3, 3)
        .unwrap();
    let engine_receipt_v1 = run.finish().unwrap();
    let receipt_v2 =
        crate::population_execution_run_receipt_v2::seal_exact_population_execution_run_receipt_v2(
            engine_receipt_v1.clone(),
            None,
        )
        .unwrap();
    result
        .funnel_profile
        .as_mut()
        .unwrap()
        .attach_population_execution_run_receipt_v2(receipt_v2.clone())
        .unwrap();

    let profile = build_discovery_profile(&DiscoveryConfig::default(), &result);
    assert_eq!(
        profile.population_eval_engines,
        vec![crate::engine_identity::PopulationEvalEngine::Cpu]
    );
    assert_eq!(
        profile.population_execution_run_receipt_v2.as_ref(),
        Some(&receipt_v2)
    );
    let json = serde_json::to_string(&profile).unwrap();
    assert!(json.contains(receipt_v2.identity_sha256()), "{json}");
    assert!(
        json.contains(engine_receipt_v1.canonical_scope_identity_sha256()),
        "{json}"
    );
}

#[test]
fn discovery_run_profile_exposes_validation_evidence_hashes_and_missing_kinds() {
    let config = DiscoveryConfig::default();
    let result = populated_discovery_result(1, 0, 1, 1);
    let profile = build_discovery_profile(&config, &result);
    assert!(
        profile
            .validation_evidence_hashes
            .canonical_backtest
            .is_some()
    );
    assert!(profile.validation_evidence_hashes.walkforward.is_none());
    assert!(profile.validation_evidence_hashes.forward_test.is_some());
    assert!(profile.validation_evidence_hashes.prop_firm.is_some());
    assert!(
        profile
            .validation_evidence_hashes
            .live_execution_simulation
            .is_none()
    );
    assert!(!profile.validation_evidence_complete);
    assert!(
        profile
            .validation_evidence_missing_kinds
            .iter()
            .any(|k| k == "walkforward")
    );
    assert!(
        profile
            .validation_evidence_missing_kinds
            .iter()
            .any(|k| k == "live_execution_simulation")
    );
    assert_eq!(profile.prop_firm_validation_artifacts_observed, 1);
}

// Discovery configuration fixture shared by the current authority tests.

fn valid_discovery_config() -> DiscoveryConfig {
    DiscoveryConfig {
        timeframe_label: "M1".to_string(),
        evaluation_symbol: "EURUSD".to_string(),
        evaluation_account_currency: "USD".to_string(),
        evaluation_spread_pips: 1.0,
        evaluation_commission_per_trade: 7.0,
        population: 10,
        generations: 1,
        candidate_count: 10,
        portfolio_size: 5,
        ..DiscoveryConfig::default()
    }
}

#[test]
fn from_settings_propagates_account_currency() {
    // F-304: regression guard — verify that
    // `DiscoveryConfig::from_settings` now pulls `account_currency` from
    // SystemConfig instead of hardcoding `String::new()`. Without this
    // fix, every settings-derived config tripped the pre-flight bail.
    let mut settings = neoethos_core::Settings::default();
    settings.system.symbol = "GBPJPY".to_string();
    settings.system.account_currency = "GBP".to_string();
    settings.risk.backtest_spread_pips = 1.5;
    settings.risk.commission_per_lot = 7.0;
    let cfg = DiscoveryConfig::from_settings(&settings);
    assert_eq!(cfg.evaluation_symbol, "GBPJPY");
    assert_eq!(cfg.evaluation_account_currency, "GBP");
    assert!(cfg.evaluation_spread_pips.is_finite());
    assert!(cfg.evaluation_commission_per_trade.is_finite());
}

// ─── F-305 PropFirm gate scaling tests (2026-05-28) ───────────────

#[test]
fn min_trades_per_month_scale_intra_day_unchanged() {
    // Intra-day TFs keep operator's value at 1.0× — plenty of bars,
    // 15 trades/month is fine.
    for timeframe in ["M1", "M2", "M3", "M4", "M5", "M10", "M15"] {
        assert_eq!(min_trades_per_month_scale_for_tf(timeframe), 1.0);
    }
    assert_eq!(
        min_trades_per_month_scale_for_tf("H12"),
        1.0,
        "H12 preserves the old conservative fallback until policy review"
    );
}

#[test]
fn min_trades_per_month_scale_drops_for_higher_tfs() {
    // The whole point: higher TFs have fewer bars, so a tight floor
    // mechanically rejects sane swing strategies.
    let m30 = min_trades_per_month_scale_for_tf("M30");
    let h1 = min_trades_per_month_scale_for_tf("H1");
    let h4 = min_trades_per_month_scale_for_tf("H4");
    let d1 = min_trades_per_month_scale_for_tf("D1");
    let w1 = min_trades_per_month_scale_for_tf("W1");
    let mn1 = min_trades_per_month_scale_for_tf("MN1");
    // Monotone-decreasing in bar density
    assert!(m30 < 1.0, "M30 should be < 1.0");
    assert!(h1 < m30, "H1 < M30");
    assert!(h4 < h1, "H4 < H1");
    assert!(d1 < h4, "D1 < H4");
    assert!(w1 < d1, "W1 < D1");
    assert!(mn1 < w1, "MN1 < W1");
    // Sanity: for operator's default 15 trades/month, D1 must produce
    // a sane floor (e.g. ≤ 3 trades/month so realistic swing
    // strategies aren't auto-rejected).
    assert!(
        15.0 * d1 <= 3.0,
        "D1 floor at base=15 must be ≤ 3, got {}",
        15.0 * d1
    );
}

#[test]
fn min_trades_per_month_scale_case_insensitive() {
    assert_eq!(
        min_trades_per_month_scale_for_tf("d1"),
        min_trades_per_month_scale_for_tf("D1")
    );
    assert_eq!(
        min_trades_per_month_scale_for_tf("h4"),
        min_trades_per_month_scale_for_tf("H4")
    );
}

#[test]
fn min_trades_per_month_scale_unknown_tf_is_conservative() {
    // Unknown TFs default to 1.0 — don't silently relax thresholds
    // for inputs we don't understand.
    assert_eq!(min_trades_per_month_scale_for_tf(""), 1.0);
    assert_eq!(min_trades_per_month_scale_for_tf("H2"), 1.0); // non-canonical
    assert_eq!(min_trades_per_month_scale_for_tf("XYZ"), 1.0);
}

#[test]
fn annual_bar_estimate_covers_every_official_timeframe_without_private_aliases() {
    use neoethos_core::CanonicalTimeframe as T;

    for timeframe in T::ALL {
        assert!(
            approx_bars_per_year(timeframe.as_str()) > 0,
            "official timeframe {timeframe} has no annual estimate"
        );
    }
    assert_eq!(approx_bars_per_year("M2"), 220 * 24 * 30);
    assert_eq!(approx_bars_per_year("M4"), 220 * 24 * 15);
    assert_eq!(approx_bars_per_year("M10"), 220 * 24 * 6);
    assert_eq!(approx_bars_per_year("H2"), 0);
}

#[test]
fn propfirm_mode_scales_min_trades_per_month_for_d1() {
    // End-to-end: PropFirm mode + D1 should produce a clearly-lower
    // min_trades_per_month than the operator's raw config value.
    //
    let mut cfg = DiscoveryConfig::default();
    cfg.mode = DiscoveryMode::PropFirm;
    cfg.evaluation_symbol = "EURUSD".to_string();
    cfg.evaluation_account_currency = "USD".to_string();
    cfg.evaluation_spread_pips = 1.0;
    cfg.evaluation_commission_per_trade = 7.0;
    cfg.timeframe_label = "D1".to_string();
    cfg.filtering.min_trades_per_month = 15.0;
    cfg.filtering.opportunistic_min_trades_per_month = 10.0;

    let cfg = cfg.apply_mode_overrides();
    // Explicit PropFirm selection: D1 scale = 0.13 → 15 × 0.13 = 1.95
    // (clamped to ≥ 0.5).
    assert!(
        cfg.filtering.min_trades_per_month < 5.0,
        "expected D1 PropFirm min_trades_per_month < 5.0, got {}",
        cfg.filtering.min_trades_per_month
    );
    assert!(
        cfg.filtering.min_trades_per_month >= 0.5,
        "expected floor of 0.5, got {}",
        cfg.filtering.min_trades_per_month
    );
}

#[test]
fn propfirm_mode_leaves_m1_min_trades_per_month_unchanged() {
    // On M1, scale = 1.0 → operator's value passes through unchanged.
    let mut cfg = DiscoveryConfig::default();
    cfg.evaluation_symbol = "EURUSD".to_string();
    cfg.evaluation_account_currency = "USD".to_string();
    cfg.evaluation_spread_pips = 1.0;
    cfg.evaluation_commission_per_trade = 7.0;
    cfg.timeframe_label = "M1".to_string();
    cfg.filtering.min_trades_per_month = 15.0;

    let cfg = cfg.apply_mode_overrides();
    assert_eq!(cfg.filtering.min_trades_per_month, 15.0);
}

#[test]
fn discovery_runtime_from_settings_default_matches_struct_default() {
    // Behaviour lock: with config at its defaults,
    // `DiscoveryRuntimeOverrides::from_settings` reproduces `default()` exactly.
    //
    // 2026-08-10: `from_env()` — the six-name `NEOETHOS_BOT_PREFILTER_*` /
    // `_FUNNEL_*` / `_MIN_HISTORY_YEARS` reader this test used to compare
    // against — is DELETED. It had zero production callers and was kept "for
    // reference", which is another way of saying there were two ways to set the
    // same knob and only one of them was visible. `from_settings` is now the
    // only constructor that reads operator input.
    let s = neoethos_core::Settings::default();
    assert_eq!(
        DiscoveryRuntimeOverrides::from_settings(&s),
        DiscoveryRuntimeOverrides::default(),
    );
}

// ── F-343 (#14): actionable empty-portfolio diagnosis ────────────────

#[test]
fn empty_portfolio_diagnosis_names_bottleneck_and_remedy() {
    use crate::funnel_profile::{FunnelProfile, FunnelStage};

    let mut funnel = FunnelProfile::new("EURUSD", "M1");
    // Quality screen is the bottleneck: 412 in, 0 out.
    let mut quality = FunnelStage::new("passed_quality");
    quality.record(412, 0);
    quality.top_reasons = vec![
        ("low_sharpe".to_string(), 210),
        ("low_profit_factor".to_string(), 150),
    ];
    funnel.stages = vec![FunnelStage::passthrough("passed_min_trades", 412), quality];
    funnel.bottleneck_stage = "passed_quality".to_string();

    let msg = describe_empty_portfolio_funnel(&funnel);
    assert!(msg.contains("passed_quality"), "names the stage: {msg}");
    assert!(msg.contains("low_sharpe×210"), "surfaces reasons: {msg}");
    assert!(
        msg.contains("Sharpe") || msg.contains("win-rate"),
        "gives a remedy: {msg}"
    );
}

#[test]
fn empty_portfolio_diagnosis_falls_back_when_no_bottleneck_set() {
    use crate::funnel_profile::{FunnelProfile, FunnelStage};

    let mut funnel = FunnelProfile::new("GBPUSD", "H1");
    let mut base = FunnelStage::new("passed_base_filter");
    base.record(80, 0); // most-rejecting stage, bottleneck_stage left empty
    funnel.stages = vec![FunnelStage::passthrough("data_loaded", 80), base];
    funnel.bottleneck_stage = String::new();

    let msg = describe_empty_portfolio_funnel(&funnel);
    assert!(
        msg.contains("passed_base_filter"),
        "infers bottleneck: {msg}"
    );
    assert!(msg.contains("max-drawdown") || msg.contains("min-profit"));
}

#[test]
fn empty_portfolio_diagnosis_uses_terminal_loss_not_feature_rejection_count() {
    use crate::funnel_profile::FunnelProfile;

    // Recorded H4/D1 run: 299 features survived the largest reduction;
    // all eight remaining candidates were lost later in walk-forward.
    let mut funnel = FunnelProfile::new("EURUSD", "H4");
    funnel.record_stage("features_after_prefilter", 6786, 299);
    funnel.record_stage("validation_candidates_admitted", 145, 16);
    funnel.record_stage("passed_quality", 15, 8);
    funnel.record_stage("passed_walkforward", 8, 0);
    funnel.record_stage("portfolio_selected", 0, 0);
    funnel.finalize("no_candidates");
    assert_eq!(funnel.bottleneck_stage, "features_after_prefilter");

    let message = describe_empty_portfolio_funnel(&funnel);
    assert!(message.contains("'passed_walkforward' let 0 of 8 through"));
    assert!(message.contains("per-fold PnL, trade counts"));
    assert!(!message.contains("features_after_prefilter"));
    assert!(!message.contains("widen"));
    assert!(!message.contains("reduce"));
}

#[test]
fn empty_portfolio_diagnosis_does_not_blame_an_earlier_exhausted_population() {
    use crate::funnel_profile::FunnelProfile;

    let mut funnel = FunnelProfile::new("EURUSD", "M3");
    funnel.record_stage("profitable_archive_size", 10, 0);
    funnel.record_stage("validation_candidates_admitted", 10, 4);
    funnel.record_stage("passed_quality", 4, 2);
    funnel.finalize("no_candidates");

    let message = describe_empty_portfolio_funnel(&funnel);
    assert!(message.contains("No terminal rejection was recorded"));
    assert!(message.contains("'passed_quality' retained 2 of 4"));
    assert!(!message.contains("profitable_archive_size"));
    assert!(!message.contains("Next check:"));

    let empty = describe_empty_portfolio_funnel(&FunnelProfile::new("EURUSD", "M3"));
    assert!(empty.contains("cause of the empty portfolio is unknown"));
}

/// Reference implementation of the tie-corrected Spearman midrank, written
/// the naive O(n²) way (rescan the slice for every element). The shipping
/// `spearman_corr_i8` computes the same quantity from a 256-bucket
/// histogram in O(n); these two must agree exactly.
fn spearman_corr_i8_naive(a: &[i8], b: &[i8]) -> Option<f64> {
    if a.len() != b.len() || a.len() < 2 {
        return None;
    }
    let n = a.len();
    let rank_of = |vals: &[i8], v: i8| -> f64 {
        let count = vals.iter().filter(|&&x| x == v).count() as f64;
        let before = vals.iter().filter(|&&x| x < v).count() as f64;
        before + (count + 1.0) / 2.0
    };
    let ranks_a: Vec<f64> = a.iter().map(|&v| rank_of(a, v)).collect();
    let ranks_b: Vec<f64> = b.iter().map(|&v| rank_of(b, v)).collect();
    let mean_a: f64 = ranks_a.iter().sum::<f64>() / n as f64;
    let mean_b: f64 = ranks_b.iter().sum::<f64>() / n as f64;
    let (mut num, mut denom_a, mut denom_b) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let da = ranks_a[i] - mean_a;
        let db = ranks_b[i] - mean_b;
        num += da * db;
        denom_a += da * da;
        denom_b += db * db;
    }
    if denom_a == 0.0 || denom_b == 0.0 {
        return None;
    }
    let correlation = num / (denom_a.sqrt() * denom_b.sqrt());
    correlation.is_finite().then_some(correlation)
}

#[test]
fn spearman_histogram_matches_the_naive_rank_scan() {
    // Deterministic pseudo-random trit signals (the real shape: -1/0/+1),
    // plus perfectly-(anti)correlated and full-i8-range edge cases.
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let n = 4096;
    let a: Vec<i8> = (0..n).map(|_| (next() % 3) as i8 - 1).collect();
    let b: Vec<i8> = (0..n).map(|_| (next() % 3) as i8 - 1).collect();
    let inverted: Vec<i8> = a.iter().map(|v| -v).collect();
    let constant = vec![0_i8; n];
    // Full i8 range too — the histogram must handle every bucket, not just trits.
    let wide_a: Vec<i8> = (0..n).map(|i| (i % 256) as i16 as i8).collect();
    let wide_b: Vec<i8> = (0..n).map(|i| ((i * 7) % 256) as i16 as i8).collect();

    for (label, x, y) in [
        ("independent", &a, &b),
        ("self", &a, &a),
        ("inverted", &a, &inverted),
        ("wide range", &wide_a, &wide_b),
    ] {
        let fast = spearman_corr_i8(x, y).expect("defined production Spearman");
        let naive = spearman_corr_i8_naive(x, y).expect("defined naive Spearman");
        assert!(
            (fast - naive).abs() < 1e-12,
            "{label}: fast={fast} naive={naive}"
        );
    }
    // Sanity anchors on top of the equivalence check.
    assert!((spearman_corr_i8(&a, &a).unwrap() - 1.0).abs() < 1e-12);
    assert!((spearman_corr_i8(&a, &inverted).unwrap() + 1.0).abs() < 1e-12);
    assert_eq!(
        spearman_corr_i8(&a, &constant),
        Err(CorrelationUndefinedV1::ConstantInput)
    );

    // SciPy's published tie fixture anchors average-rank semantics rather than
    // relying on the pre-existing CPU implementation as the authority.
    let tied_a = [1_i8, 2, 3, 4, 5];
    let tied_b = [5_i8, 6, 7, 8, 7];
    assert!((spearman_corr_i8(&tied_a, &tied_b).unwrap() - 0.820_782_681_668_123_3).abs() < 1e-15);
}

#[test]
fn portfolio_correlation_gate_rejects_undefined_inputs_and_threshold_equality() {
    let defined = [-1_i8, 0, 1, -1, 0, 1];
    let constant = [0_i8; 6];
    assert_eq!(
        pearson_corr_i8(&defined, &constant),
        Err(CorrelationUndefinedV1::ConstantInput)
    );
    assert_eq!(
        pearson_corr_i8(&defined, &defined[..5]),
        Err(CorrelationUndefinedV1::LengthMismatch)
    );
    assert_eq!(
        spearman_corr_i8(&defined[..1], &defined[..1]),
        Err(CorrelationUndefinedV1::InsufficientPairedObservations)
    );
    assert_eq!(
        pairwise_portfolio_correlation_decision_v1(&defined, &defined, 1.0),
        PortfolioCorrelationDecisionV1::RejectThreshold
    );
    assert_eq!(
        pairwise_portfolio_correlation_decision_v1(&defined, &constant, 0.9),
        PortfolioCorrelationDecisionV1::RejectUndefined(CorrelationUndefinedV1::ConstantInput)
    );
    assert!(!portfolio_signal_is_correlation_rankable_v1(&constant));

    let near_constant_sum_squares = (0.5 * SCIPY_NEAR_CONSTANT_RELATIVE_NORM_V1).powi(2);
    assert_eq!(
        classify_centered_correlation_input_v1(1.0, near_constant_sum_squares),
        Err(CorrelationUndefinedV1::NearConstantInput)
    );
    assert_eq!(
        finish_correlation_v1(f64::NAN, 1.0, 1.0),
        Err(CorrelationUndefinedV1::NonFiniteResult)
    );
}

/// The operator's risk band must reach the BACKTEST, not just live sizing.
/// Before 2026-07-21 `discovery_backtest_settings` fell through to
/// `BacktestSettings::default()` for these two fields, so discovery always
/// sized at 0.5%..3% no matter what `config.yaml` said — while the Discovery
/// pre-flight told the operator the value applied to "this search". Risky mode
/// could therefore never search at the aggressive size it exists for.
#[test]
fn operator_risk_band_reaches_the_discovery_backtest() {
    let mut settings = neoethos_core::Settings::default();
    settings.system.trading_mode = "prop_firm".into();
    settings.risk.min_risk_per_trade = 0.05;
    settings.risk.max_risk_per_trade = 0.30;
    // This explicit PropFirm fixture's mode band correctly wins
    // over the shared fallback. Change that operator-facing band as well so
    // this test exercises the resolved policy that actually runs.
    settings.risk.prop_firm_min_risk_per_trade = Some(0.05);
    settings.risk.prop_firm_max_risk_per_trade = Some(0.30);

    let config = DiscoveryConfig::from_settings(&settings);
    assert!((config.risk_per_trade_min - 0.05).abs() < 1e-12);
    assert!((config.risk_per_trade_max - 0.30).abs() < 1e-12);

    let gene = Gene {
        sl_pips: 20.0,
        tp_pips: 40.0,
        ..Default::default()
    };
    let settings_out = PopulationTemplateResolver::new(&config, Some(1.25)).template(&gene);
    assert!(
        (settings_out.risk_per_trade_max - 0.30).abs() < 1e-12,
        "the backtest must size at the operator's 30%, got {}",
        settings_out.risk_per_trade_max
    );
    assert!((settings_out.risk_per_trade_min - 0.05).abs() < 1e-12);
    let generation_zero = config.evaluation_config(Some(1.25));
    assert!((generation_zero.risk_per_trade_min - 0.05).abs() < 1e-12);
    assert!((generation_zero.risk_per_trade_max - 0.30).abs() < 1e-12);
}

#[test]
fn operator_high_quality_confidence_reaches_the_discovery_backtest() {
    let mut settings = neoethos_core::Settings::default();
    settings.risk.high_quality_confidence = 0.40;

    let config = DiscoveryConfig::from_settings(&settings);
    assert!((config.high_quality_confidence - 0.40).abs() < 1e-12);

    let gene = Gene {
        sl_pips: 20.0,
        tp_pips: 40.0,
        ..Default::default()
    };
    let settings_out = PopulationTemplateResolver::new(&config, Some(1.25)).template(&gene);
    assert!(
        (settings_out.high_quality_confidence - 0.40).abs() < 1e-12,
        "the backtest must use the operator's confidence normaliser, got {}",
        settings_out.high_quality_confidence
    );
    assert!(
        (config.evaluation_config(Some(1.25)).high_quality_confidence - 0.40).abs() < 1e-12,
        "Generation 0 must use the same confidence normaliser"
    );
}

#[test]
fn generation_zero_and_post_ga_share_the_same_run_scoped_execution_policy() {
    let mut config = valid_discovery_config();
    config.kill_zones_enabled = false;
    config.session_spread_pips = Some([0.2, 0.4, 0.6]);
    config.swap_long_pips_per_day = -0.17;
    config.swap_short_pips_per_day = 0.09;
    config.pnl_conversion_fee_rate = 0.0125;
    config.risk_per_trade_min = 0.01;
    config.risk_per_trade_max = 0.02;
    config.high_quality_confidence = 0.50;

    let gene = Gene {
        sl_pips: 20.0,
        tp_pips: 40.0,
        ..Default::default()
    };
    let generation_zero = config.evaluation_config(Some(1.25));
    let post_ga = PopulationTemplateResolver::new(&config, Some(1.25)).template(&gene);

    assert_eq!(
        generation_zero.kill_zones_enabled,
        post_ga.kill_zones_enabled
    );
    assert_eq!(
        generation_zero.session_spread_pips,
        post_ga.session_spread_profile.map(|curve| [
            curve.asian_pips,
            curve.overlap_pips,
            curve.late_ny_pips,
        ])
    );
    assert_eq!(
        generation_zero.swap_long_pips_per_day.to_bits(),
        post_ga.swap_long_pips_per_day.to_bits()
    );
    assert_eq!(
        generation_zero.swap_short_pips_per_day.to_bits(),
        post_ga.swap_short_pips_per_day.to_bits()
    );
    assert_eq!(
        generation_zero.pnl_conversion_fee_rate.to_bits(),
        post_ga.pnl_conversion_fee_rate.to_bits()
    );
    assert_eq!(
        generation_zero.risk_per_trade_min.to_bits(),
        post_ga.risk_per_trade_min.to_bits()
    );
    assert_eq!(
        generation_zero.risk_per_trade_max.to_bits(),
        post_ga.risk_per_trade_max.to_bits()
    );
    assert_eq!(
        generation_zero.high_quality_confidence.to_bits(),
        post_ga.high_quality_confidence.to_bits()
    );
}

#[test]
fn an_out_of_range_high_quality_confidence_is_refused_to_the_default() {
    for bad in [0.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        let mut settings = neoethos_core::Settings::default();
        settings.risk.high_quality_confidence = bad;
        let config = DiscoveryConfig::from_settings(&settings);
        assert!(
            (config.high_quality_confidence - 0.65).abs() < 1e-12,
            "high_quality_confidence = {bad} must be refused to 0.65, got {}",
            config.high_quality_confidence
        );
    }
}

#[test]
fn desktop_preflight_risk_profile_is_the_discovery_config_source() {
    let mut settings = neoethos_core::Settings::default();
    settings.risk.min_risk_per_trade = 0.002;
    settings.risk.max_risk_per_trade = 0.025;
    settings.risk.risky_min_risk_per_trade = Some(0.04);
    settings.risk.risky_search_max_risk_per_trade = Some(0.22);
    settings.risk.prop_firm_min_risk_per_trade = Some(0.001);
    settings.risk.prop_firm_max_risk_per_trade = Some(0.008);
    settings.risk.high_quality_confidence = 0.72;

    let profile = resolve_discovery_risk_profile(&settings);
    assert_eq!(profile.shared_band, (0.002, 0.025));
    assert_eq!(profile.risky_band(), (0.04, 0.22));
    assert_eq!(profile.prop_firm_band(), (0.001, 0.008));
    assert_eq!(profile.high_quality_confidence, 0.72);

    settings.system.trading_mode = "risky".to_string();
    let risky = DiscoveryConfig::from_settings(&settings);
    assert_eq!(
        (risky.risk_per_trade_min, risky.risk_per_trade_max),
        profile.risky_band()
    );
    assert_eq!(
        risky.high_quality_confidence,
        profile.high_quality_confidence
    );

    settings.system.trading_mode = "prop_firm".to_string();
    let prop_firm = DiscoveryConfig::from_settings(&settings);
    assert_eq!(
        (prop_firm.risk_per_trade_min, prop_firm.risk_per_trade_max),
        profile.prop_firm_band()
    );
}

#[test]
fn prop_firm_preflight_uses_the_same_gate_resolver_as_discovery() {
    let config = neoethos_core::config::PropFirmGateConfig {
        max_daily_loss_pct: Some(0.035),
        max_overall_drawdown_pct: Some(0.075),
        profit_target_pct: Some(0.09),
        min_trading_days: Some(6),
        window_days: 45,
        n_windows: 17,
        pass_rate: 0.55,
    };
    let resolved = resolve_prop_firm_discovery_gate(&config);
    assert_eq!(resolved.rules.max_daily_loss_pct, 0.035);
    assert_eq!(resolved.rules.max_overall_drawdown_pct, 0.075);
    assert_eq!(resolved.rules.min_profit_target_pct, 0.09);
    assert!(resolved.rules.require_profit_target);
    assert_eq!(resolved.rules.min_trading_days, 6);
    // 2026-10-20: consistency / Best-Day is a PAYOUT rule, not a 2-Step
    // challenge objective (ftmo.com 2-step-challenge + trading-objectives).
    // The discovery window gate models the challenge, so it must not apply it.
    assert_eq!(
        resolved.rules.max_profit_consistency_ratio, 0.0,
        "the challenge window gate must not include the payout consistency rule"
    );
    assert_eq!(resolved.window_days, 45);
    assert_eq!(resolved.n_windows, 17);
    assert_eq!(resolved.pass_rate, 0.55);
}

/// SLICE-2 GUARD (2026-08-08). The raw builder `discovery_backtest_settings`
/// leaves the adaptive-stop fields at fixed defaults; 9 of its 13 former call
/// sites — including the quality screen — therefore backtested adaptive genes
/// on their unused fixed pips while GA scoring ran `sl = stop_vol_mult ×
/// base[i]` (measured on one signal: 30 331 vs 1 727 trades, 17.6×). Every
/// call now routes through `GeneEvalSettingsResolver` (serial per-gene eval)
/// or `PopulationTemplateResolver` (templates for the population helpers).
/// The function is private to the `discovery` module, so the compiler already
/// blocks the rest of the crate; this test blocks NEW call sites inside
/// discovery.rs / discovery_tests.rs themselves.
#[test]
fn discovery_backtest_settings_has_no_callers_outside_the_resolvers() {
    // Built from two halves so this test's own source can never match itself.
    let needle = format!("{}{}", "discovery_backtest_", "settings(");
    let discovery_src = include_str!("discovery.rs");
    let call_sites = discovery_src.matches(needle.as_str()).count();
    assert_eq!(
        call_sites, 3,
        "expected exactly 3 occurrences of `{needle}` in discovery.rs \
         (1 definition + 1 in PopulationTemplateResolver::template + 1 in \
         GeneEvalSettingsResolver::settings_for_gene), found {call_sites}. \
         A new direct call bypasses the ONE resolver and reintroduces the \
         fixed-stop divergence: route serial per-gene evaluation through \
         GeneEvalSettingsResolver::settings_for_gene and population-helper \
         templates through PopulationTemplateResolver::template."
    );
    let tests_src = include_str!("discovery_tests.rs");
    assert_eq!(
        tests_src.matches(needle.as_str()).count(),
        0,
        "discovery_tests.rs must call the resolvers, not the raw builder"
    );
}

/// The resolver installs the SCORED stop regime: an adaptive gene gets its own
/// `stop_vol_mult`, the shared slice base series and the reward:risk; a fixed
/// gene keeps the scalar-pips path untouched. This is the property every
/// selection-bearing serial stage now inherits by construction.
#[test]
fn gene_eval_settings_resolver_installs_the_scored_stop_regime() {
    let mut config = DiscoveryConfig::from_settings(&neoethos_core::Settings::default());
    config.evaluation_symbol = "EURUSD".to_string();

    // Deterministic bars with real high/low spread so the base estimator has
    // volatility to measure (mirrors search_engine's synthetic_hlc).
    let n = 200usize;
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut close = Vec::with_capacity(n);
    for i in 0..n {
        let c = 1.10 + 0.002 * ((i as f64) * 0.1).sin();
        let amp = 0.001 + 0.001 * (((i as f64) * 0.05).cos().abs());
        close.push(c);
        high.push(c + amp);
        low.push(c - amp);
    }

    let adaptive_gene = Gene {
        sl_pips: 13.0,
        tp_pips: 26.0,
        stop_vol_mult: 1.75,
        ..Default::default()
    };
    let fixed_gene = Gene {
        sl_pips: 13.0,
        tp_pips: 26.0,
        stop_vol_mult: 0.0,
        ..Default::default()
    };

    let resolver = GeneEvalSettingsResolver::for_slice(
        &config,
        [&adaptive_gene, &fixed_gene],
        &high,
        &low,
        &close,
    )
    .expect("resolver builds on a 200-bar slice");

    let adaptive = resolver.settings_for_gene(&adaptive_gene);
    assert_eq!(
        adaptive.adaptive_vol_mult, 1.75,
        "the gene's scored stop_vol_mult must reach the serial backtest"
    );
    let base = adaptive
        .adaptive_base_pips
        .as_ref()
        .expect("adaptive gene gets the slice base series");
    assert_eq!(base.len(), n, "base series indexed to the resolver's slice");
    assert!(
        base[..100].iter().all(|b| b.is_nan()),
        "the resolver must preserve the unavailable 100-return warm-up"
    );
    assert!(base[100..].iter().all(|&b| b.is_finite() && b > 0.0));
    assert!(adaptive.adaptive_rr > 0.0);

    let fixed = resolver.settings_for_gene(&fixed_gene);
    assert_eq!(fixed.adaptive_vol_mult, 0.0);
    assert!(
        fixed.adaptive_base_pips.is_none(),
        "a fixed gene keeps the byte-identical scalar-pips path"
    );
    assert_eq!(fixed.sl_pips, 13.0);
    assert_eq!(fixed.tp_pips, 26.0);
}

#[test]
fn risk_band_is_clamped_and_ordered() {
    // A min above max would otherwise size every trade at the floor.
    let mut settings = neoethos_core::Settings::default();
    settings.system.trading_mode = "prop_firm".into();
    settings.risk.min_risk_per_trade = 0.40;
    settings.risk.max_risk_per_trade = 0.10;
    settings.risk.prop_firm_min_risk_per_trade = None;
    settings.risk.prop_firm_max_risk_per_trade = None;
    let config = DiscoveryConfig::from_settings(&settings);
    assert!(
        config.risk_per_trade_max >= config.risk_per_trade_min,
        "max {} must not fall below min {}",
        config.risk_per_trade_max,
        config.risk_per_trade_min
    );

    // Absurd values are bounded to [0, 100%].
    let mut settings = neoethos_core::Settings::default();
    settings.system.trading_mode = "prop_firm".into();
    settings.risk.min_risk_per_trade = -1.0;
    settings.risk.max_risk_per_trade = 12.0;
    settings.risk.prop_firm_min_risk_per_trade = None;
    settings.risk.prop_firm_max_risk_per_trade = None;
    let config = DiscoveryConfig::from_settings(&settings);
    assert_eq!(config.risk_per_trade_min, 0.0);
    assert_eq!(config.risk_per_trade_max, 1.0);

    // A config-load failure must keep the primary Risky mode and its band.
    let d = DiscoveryConfig::default();
    assert!((d.risk_per_trade_min - 0.0).abs() < 1e-12);
    assert!((d.risk_per_trade_max - 0.02).abs() < 1e-12);
    let from_settings = DiscoveryConfig::from_settings(&neoethos_core::Settings::default());
    assert!((d.risk_per_trade_min - from_settings.risk_per_trade_min).abs() < 1e-12);
    assert!((d.risk_per_trade_max - from_settings.risk_per_trade_max).abs() < 1e-12);
    assert!((d.high_quality_confidence - from_settings.high_quality_confidence).abs() < 1e-12);
}

/// Risky and Prop-firm must NOT share one sizing knob. Before 2026-07-21 they
/// did: flipping `system.trading_mode` silently carried the other mode's risk
/// into the search, so a 30% risky band made every prop-firm candidate break
/// the firm's daily-loss rule on its first loss — the search returned nothing
/// and the screen gave no reason.
#[test]
fn each_mode_keeps_its_own_risk_band() {
    let mut settings = neoethos_core::Settings::default();
    settings.risk.min_risk_per_trade = 0.0;
    settings.risk.max_risk_per_trade = 0.03; // shared fallback
    settings.risk.risky_search_max_risk_per_trade = Some(0.30);
    settings.risk.prop_firm_max_risk_per_trade = Some(0.01);

    let risky = DiscoveryConfig {
        mode: DiscoveryMode::Risky,
        ..DiscoveryConfig::from_settings(&settings)
    }
    .apply_mode_overrides();
    assert!(
        (risky.risk_per_trade_max - 0.30).abs() < 1e-12,
        "risky must size at 30%, got {}",
        risky.risk_per_trade_max
    );

    let prop = DiscoveryConfig {
        mode: DiscoveryMode::PropFirm,
        ..DiscoveryConfig::from_settings(&settings)
    }
    .apply_mode_overrides();
    assert!(
        (prop.risk_per_trade_max - 0.01).abs() < 1e-12,
        "prop-firm must size at 1%, got {}",
        prop.risk_per_trade_max
    );

    // The one that matters most: the same settings produce DIFFERENT sizing.
    assert!(risky.risk_per_trade_max > prop.risk_per_trade_max * 10.0);
}

#[test]
fn risky_survival_policy_keeps_deep_drawdown_and_full_risk_without_prop_rules() {
    let mut settings = neoethos_core::Settings::default();
    settings.system.trading_mode = "risky".into();
    settings.models.discovery_runtime.risky_survival_only = true;
    settings.risk.risky_min_risk_per_trade = Some(0.0);
    settings.risk.risky_search_max_risk_per_trade = Some(1.0);
    let risky = DiscoveryConfig::from_settings(&settings);
    assert_eq!(
        (risky.risk_per_trade_min, risky.risk_per_trade_max),
        (0.0, 1.0)
    );
    assert_eq!(risky.filtering.max_dd, 1.0);
    assert!(risky.prop_firm_gate.is_none());
    let mut gene = profitable_gene("surviving_deep_drawdown");
    gene.max_drawdown = 0.95;
    assert!(gene.passes_filter_with_profit(&risky.filtering, 1000.0));
    let mut metrics = profitable_metrics("surviving_deep_drawdown");
    metrics.max_drawdown_pct = 0.95;
    assert!(survived_the_backtest(&metrics));
    metrics.max_drawdown_pct = 1.0;
    assert!(!survived_the_backtest(&metrics));

    settings.system.trading_mode = "prop_firm".into();
    let prop = DiscoveryConfig::from_settings(&settings);
    assert_eq!(prop.filtering.max_dd, 0.50);
    assert!(prop.prop_firm_gate.is_some());
    assert!(prop.risk_per_trade_max < 1.0);
    settings.system.trading_mode = "risky".into();
    settings.models.discovery_runtime.risky_survival_only = false;
    assert_eq!(
        DiscoveryConfig::from_settings(&settings).filtering.max_dd,
        0.60
    );
    let legacy = serde_json::to_value(DiscoveryRuntimeOverrides::default()).unwrap();
    assert!(legacy.get("risky_survival_only").is_none());
}

#[test]
#[cfg(not(any(feature = "gpu", feature = "gpu-cuda")))]
fn risky_account_experiment_v3_is_bound_to_risky_settings_and_saved_replay() {
    let mut settings = neoethos_core::Settings::default();
    settings.risk.initial_balance = 100.0;
    settings.system.risky_start_balance_usd = 100.0;
    settings.system.trading_mode = "risky".into();
    settings.models.discovery_runtime.risky_survival_only = true;
    settings
        .models
        .discovery_runtime
        .risky_account_experiment_v3 = true;
    settings.models.discovery_runtime.risky_lot_constraints =
        Some(neoethos_core::config::RiskyReplayLotConstraintsConfigV1 {
            min_lots: 0.01,
            max_lots: 1.0,
            lot_step: 0.01,
            source_artifact_sha256: "a".repeat(64),
            fixed_leverage: None,
        });
    let config = DiscoveryConfig::from_settings(&settings);
    let policy = config.risky_account_experiment().unwrap().unwrap();
    let evaluation = config.evaluation_config(Some(1.1));
    assert_eq!(evaluation.risky_account_experiment, Some(policy.clone()));
    assert_eq!(
        PopulationTemplateResolver::new(&config, Some(1.1))
            .template(&profitable_gene("account_v3"))
            .risky_account_experiment,
        Some(policy)
    );
    // No broker/research monetary authority was installed by this test.
    // Numerical builder propagation is checked in the existing isolated
    // research-cost worker, so parallel tests cannot observe its authority.
    assert!(crate::genetic::search_engine::evaluation_backtest_settings(&evaluation).is_err());
    let mut incompatible = config.clone();
    incompatible.runtime_overrides.risky_survival_only = false;
    assert!(incompatible.risky_account_experiment().is_err());
    incompatible = config.clone();
    incompatible.mode = DiscoveryMode::PropFirm;
    assert!(incompatible.risky_account_experiment().is_err());
    incompatible = config.clone();
    incompatible.risky_start_balance = 1000.0;
    assert!(incompatible.risky_account_experiment().is_err());
    incompatible = config.clone();
    incompatible.runtime_overrides.risky_account_experiment_v3 = false;
    assert!(incompatible.risky_account_experiment().is_err());
    incompatible.runtime_overrides.risky_lot_constraints = None;
    assert!(
        ensure_research_config_matches_sealed_evaluation(
            &incompatible,
            Some(1.1),
            evaluation.smc_gate_threshold,
            &evaluation
        )
        .is_err()
    );
}

#[test]
fn risky_survival_episode_uses_calendar_horizon_without_trimming_prop_firm() {
    use neoethos_data::core::features::{FeatureCellValidity, FeatureColumnF64};
    let mut ohlcv = sample_ohlcv();
    let timestamps: Vec<_> = (0..ohlcv.len())
        .map(|row| 1_700_000_000_000 + row as i64 * 86_400_000)
        .collect();
    ohlcv.timestamp = Some(timestamps.clone());
    let features = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_columns(
        timestamps.clone(),
        vec![
            FeatureColumnF64::new(
                "close",
                ohlcv.close.clone(),
                vec![FeatureCellValidity::Valid; ohlcv.len()],
            )
            .unwrap(),
        ],
    )
    .unwrap()
    .into_shared_view()
    .unwrap();
    let mut config = DiscoveryConfig::default();
    config.mode = DiscoveryMode::Risky;
    config.risky_horizon_days = 20.0;
    config.runtime_overrides.risky_survival_only = true;
    let (episode, prices, budget) = trim_recent_history(&features, &ohlcv, &config, false).unwrap();
    assert_eq!(episode.n_samples(), 21);
    assert_eq!(budget, Some(21));
    assert_eq!(episode.timestamps, timestamps[timestamps.len() - 21..]);
    assert_eq!(
        prices.timestamp.as_deref(),
        Some(episode.timestamps.as_slice())
    );
    config.mode = DiscoveryMode::PropFirm;
    assert_eq!(
        trim_recent_history(&features, &ohlcv, &config, false)
            .unwrap()
            .0
            .n_samples(),
        ohlcv.len()
    );
    config.mode = DiscoveryMode::Risky;
    config.runtime_overrides.risky_survival_only = false;
    assert_eq!(
        trim_recent_history(&features, &ohlcv, &config, false)
            .unwrap()
            .0
            .n_samples(),
        ohlcv.len()
    );
}

#[test]
fn risky_survival_policy_clears_inherited_prop_delivery_and_shape_gates() {
    let mut config = DiscoveryConfig::default();
    config.mode = DiscoveryMode::PropFirm;
    config.runtime_overrides.risky_survival_only = true;
    config.runtime_overrides.weekly_cadence = true;
    config.filtering.min_positive_months = 12;
    config.filtering.min_trades_per_month = 15.0;
    config.filtering.min_monthly_return_pct = 0.04;
    config.target_profile.min_win_rate = 0.65;
    config.target_profile.min_payoff_ratio = 2.2;
    config.target_profile.max_in_market = 0.2;
    config.target_profile.min_net_expectancy_per_trade = 10.0;
    config.target_profile.min_expectancy_t_stat = 3.0;
    let prop = config.clone().apply_mode_overrides();
    assert!(prop.prop_firm_gate.is_some());
    assert!(prop.runtime_overrides.weekly_cadence);
    assert_eq!(prop.target_profile.min_win_rate, 0.65);
    assert_eq!(prop.filtering.min_monthly_return_pct, 0.04);
    config.mode = DiscoveryMode::Risky;
    let risky = config.apply_mode_overrides();
    assert!(!risky.runtime_overrides.weekly_cadence);
    assert_eq!(risky.min_trades_per_day, 0.0);
    assert_eq!(risky.filtering.min_positive_months, 0);
    assert_eq!(risky.filtering.min_trades_per_month, 0.0);
    assert_eq!(risky.filtering.min_monthly_return_pct, 0.0);
    assert_eq!(risky.filtering.min_sharpe, -f64::MAX);
    assert_eq!(risky.target_profile.min_win_rate, 0.0);
    assert_eq!(risky.target_profile.min_payoff_ratio, 0.0);
    assert_eq!(risky.target_profile.max_in_market, 0.0);
    assert_eq!(risky.target_profile.min_net_expectancy_per_trade, 0.0);
    assert_eq!(risky.target_profile.min_expectancy_t_stat, 0.0);
    let mut metrics = profitable_metrics("positive_without_prop_shape");
    metrics.win_rate = 0.3;
    metrics.payoff_ratio = 0.0;
    metrics.in_market_pct = 0.9;
    metrics.trades_per_month = 1.0;
    metrics.max_drawdown_pct = 0.95;
    assert!(classify_base_quality(&metrics, &risky.target_profile, &risky.filtering).is_ok());
    assert!(classify_base_quality(&metrics, &prop.target_profile, &prop.filtering).is_err());
}

#[test]
fn risky_survival_windows_refuse_ruin_but_keep_a_recovering_capital_path() {
    let start = 1_735_689_600_000;
    let mut config = DiscoveryConfig::default();
    config.mode = DiscoveryMode::Risky;
    config.initial_balance = 100.0;
    config.risky_target_balance = 50000.0;
    config.runtime_overrides.risky_survival_only = true;
    let mut trades = vec![
        Trade {
            entry_time: start,
            exit_time: Some(start + 86_400_000),
            pnl: -95.0,
            mae: 95.0,
            ..Default::default()
        },
        Trade {
            entry_time: start + 86_400_000,
            exit_time: Some(start + 172_800_000),
            pnl: 49995.0,
            ..Default::default()
        },
    ];
    let outcome =
        risky_goal_window_outcome(&trades, &config, start, start + 180 * 86_400_000).unwrap();
    assert_eq!(outcome["target_reached"], true);
    assert_eq!(outcome["capital_survived"], true);
    assert_eq!(outcome["max_closed_balance_drawdown"], 0.95);
    assert_eq!(outcome["balance_at_stop"], 50000.0);
    assert!(outcome["monthly_breakdown_until_stop"].is_array());
    let goals = serde_json::json!({
        "target_balance": 50000.0, "window_days": 180, "windows": [outcome]
    });
    assert!(risky_goal_calibration_rejection(&goals).is_none());
    // A whole-period Kelly/net gate is not the goal-window decision: a
    // strategy stops its capital experiment on reaching the declared target.
    let identity =
        ValidationStrategyIdentityV2::from_gene(&profitable_gene("goal_before_tail_loss")).unwrap();
    let whole_span = crate::validation::ForwardTestSummary {
        bars: 400,
        span_days: 395.0,
        metrics: BacktestMetrics::from_metric_array([
            -10.0, -1.0, 90.0, 0.95, 0.3, 0.9, -1.0, 0.0, 10.0, 0.1, 0.0,
        ]),
    };
    assert!(
        !selection_calibration_trial(0, identity.clone(), whole_span.clone())
            .profitable_for_selection
    );
    let goal_trial =
        selection_calibration_trial_for_goal(0, identity, whole_span, Some(goals.clone()));
    assert!(goal_trial.profitable_for_selection);
    let encoded = serde_json::to_vec(&goal_trial).unwrap();
    let decoded: crate::funnel_profile::SelectionCalibrationTrial =
        serde_json::from_slice(&encoded).unwrap();
    assert!(decoded.profitable_for_selection && decoded.risky_goal_windows.is_some());
    let prop = compute_prop_firm_risk_summary(PropFirmRiskInput {
        trades: &trades,
        initial_balance: config.initial_balance,
        rules: PropFirmRiskRules::default(),
    });
    assert!(prop.daily_loss_breach && prop.overall_drawdown_breach);
    assert!(
        !prop.all_rules_passed,
        "Risky survival is not a prop challenge pass"
    );
    // A trade that first loses the whole account cannot earn its later exit.
    trades[0].mae = 100.0;
    let ruined =
        risky_goal_window_outcome(&trades, &config, start, start + 180 * 86_400_000).unwrap();
    assert_eq!(ruined["target_reached"], false);
    assert_eq!(ruined["capital_survived"], false);
    assert_eq!(ruined["settled_trades_before_stop"], 0);
    let mut mixed = goals.clone();
    mixed["windows"].as_array_mut().unwrap().push(ruined);
    assert!(
        risky_goal_calibration_rejection(&mixed)
            .unwrap()
            .contains("capital exhausted")
    );
    trades[0].mae = 5.0;
    trades[0].pnl = -100.0;
    let settled_ruin =
        risky_goal_window_outcome(&trades, &config, start, start + 180 * 86_400_000).unwrap();
    assert_eq!(settled_ruin["capital_survived"], false);
    assert_eq!(settled_ruin["lowest_marked_balance"], 0.0);
    // Old frozen reports retain the former closed-balance floor and wire shape.
    config.runtime_overrides.risky_survival_only = false;
    let legacy =
        risky_goal_window_outcome(&trades, &config, start, start + 180 * 86_400_000).unwrap();
    assert_eq!(legacy["floor_hit"], true);
    assert_eq!(legacy["target_reached"], false);
    assert!(legacy.get("policy").is_none());
    assert!(legacy.get("goal_progress_v1").is_none());
}

#[test]
fn risky_goal_progress_reports_80_percent_without_accepting_a_partial_goal() {
    let start = 1_735_689_600_000;
    let day = 86_400_000;
    let mut config = DiscoveryConfig::default();
    config.mode = DiscoveryMode::Risky;
    config.initial_balance = 100.0;
    config.risky_target_balance = 50000.0;
    config.runtime_overrides.risky_survival_only = true;
    // These are realized account amounts, not a rescaling of independent genes.
    for (label, steps, partial, full, survived, peak) in [
        ("below", vec![(39899.0, 0.0)], false, false, true, 39999.0),
        (
            "exactly_80",
            vec![(39900.0, 0.0)],
            true,
            false,
            true,
            40000.0,
        ),
        ("full", vec![(49900.0, 0.0)], true, true, true, 50000.0),
        (
            "partial_then_ruin",
            vec![(39900.0, 0.0), (-40000.0, 0.0)],
            true,
            false,
            false,
            40000.0,
        ),
        (
            "ruin_before_exit",
            vec![(49900.0, 100.0)],
            false,
            false,
            false,
            100.0,
        ),
        (
            "full_banks_before_later_loss",
            vec![(49900.0, 0.0), (-50000.0, 0.0)],
            true,
            true,
            true,
            50000.0,
        ),
    ] {
        let trades = steps
            .into_iter()
            .enumerate()
            .map(|(index, (pnl, mae))| Trade {
                entry_time: start + index as i64 * day,
                exit_time: Some(start + (index as i64 + 1) * day),
                pnl,
                mae,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let outcome =
            risky_goal_window_outcome(&trades, &config, start, start + 180 * day).expect(label);
        let progress = &outcome["goal_progress_v1"];
        assert_eq!(progress["threshold_fraction"], 0.8, "{label}");
        assert_eq!(progress["threshold_balance"], 40000.0, "{label}");
        assert_eq!(progress["threshold_reached"], partial, "{label}");
        assert_eq!(progress["max_closed_balance"], peak, "{label}");
        assert_eq!(
            progress["threshold_days"],
            if partial {
                serde_json::json!(1.0)
            } else {
                serde_json::Value::Null
            },
            "{label}"
        );
        assert_eq!(outcome["target_reached"], full, "{label}");
        assert_eq!(outcome["capital_survived"], survived, "{label}");
        let goals = serde_json::json!({
            "target_balance": 50000.0, "window_days": 180, "windows": [outcome]
        });
        assert_eq!(
            risky_goal_calibration_rejection(&goals).is_none(),
            full && survived,
            "{label}"
        );
    }
}

#[test]
fn prop_challenge_profit_is_not_a_risky_capital_goal() {
    let start = 1_735_689_600_000;
    let trades = (1..=4)
        .map(|day| Trade {
            entry_time: start + day * 86_400_000,
            exit_time: Some(start + day * 86_400_000 + 60_000),
            pnl: 20.0,
            ..Default::default()
        })
        .collect::<Vec<_>>();
    let rules = PropFirmRiskRules {
        max_daily_loss_pct: 0.05,
        max_overall_drawdown_pct: 0.10,
        require_profit_target: true,
        min_profit_target_pct: 0.08,
        min_trading_days: 4,
        ..Default::default()
    };
    let prop = compute_prop_firm_risk_summary(PropFirmRiskInput {
        trades: &trades,
        initial_balance: 1000.0,
        rules,
    });
    assert!(prop.all_rules_passed);
    let mut config = DiscoveryConfig::default();
    config.mode = DiscoveryMode::Risky;
    config.runtime_overrides.risky_survival_only = true;
    config.initial_balance = 1000.0;
    let risky =
        risky_goal_window_outcome(&trades, &config, start, start + 180 * 86_400_000).unwrap();
    assert_eq!(risky["capital_survived"], true);
    assert_eq!(risky["target_reached"], false);
    let goals =
        serde_json::json!({"target_balance": 50000.0, "window_days": 180, "windows": [risky]});
    let summary = crate::validation::ForwardTestSummary {
        bars: 100,
        span_days: 180.0,
        metrics: BacktestMetrics::from_metric_array([
            80.0, 1.0, 1080.0, 0.0, 1.0, 10.0, 20.0, 0.0, 4.0, 0.1, 0.01,
        ]),
    };
    let identity =
        ValidationStrategyIdentityV2::from_gene(&profitable_gene("different_goal")).unwrap();
    let generic = selection_calibration_trial(0, identity.clone(), summary.clone());
    assert!(
        generic.profitable_for_selection,
        "generic sizing accepts these finite positive metrics"
    );
    let goal_trial = selection_calibration_trial_for_goal(0, identity, summary, Some(goals));
    assert!(!goal_trial.profitable_for_selection);
    assert!(
        goal_trial
            .rejection_reason
            .unwrap()
            .contains("not reached within 180 days")
    );
    assert!(goal_trial.risky_goal_windows.is_some());
    assert!(risky_goal_calibration_rejection(&serde_json::json!({"windows": []})).is_some());
}

#[test]
fn risky_account_robustness_uses_compounded_entry_risk_and_requires_confidence() {
    // Independent two-win oracle: 100 * 1.5 * 1.5 = 225. Fixed 1-lot
    // timing earns only 2 * 4 = 8 under the same 4-pip brackets.
    let close = [1.0; 5];
    let high = [1.0, 1.0, 1.75, 1.0, 1.75];
    let settings = crate::eval::BacktestSettings {
        pip_value: 0.125,
        pip_value_per_lot: 1.0,
        sl_pips: 4.0,
        tp_pips: 4.0,
        initial_equity_override: Some(100.0),
        risk_based_sizing: true,
        risk_per_trade_min: 0.5,
        risk_per_trade_max: 0.5,
        spread_pips: 0.0,
        commission_per_trade: 0.0,
        swap_long_pips_per_day: 0.0,
        pnl_conversion_fee_rate: 0.0,
        kill_zones_enabled: false,
        ..Default::default()
    };
    let signals = [1, 0, 1, 0, 0];
    let timestamps = (0..5)
        .map(|row| 1_735_689_600_000 + row * 60_000)
        .collect::<Vec<_>>();
    let net = account_robustness_net(
        &close,
        &high,
        &close,
        &timestamps,
        &signals,
        &[1.0; 5],
        &settings,
    )
    .unwrap();
    assert_eq!(net, 125.0);
    let fixed_net = simulate_trades_core(&close, &high, &close, &timestamps, &signals, &settings)
        .iter()
        .map(|trade| trade.pnl)
        .sum::<f64>();
    assert_eq!(fixed_net, 8.0);
    assert!(
        account_robustness_net(&close, &high, &close, &timestamps, &signals, &[], &settings)
            .is_err()
    );
}

#[test]
fn prop_firm_mode_does_not_reimpose_a_fitness_sign_floor() {
    // 2026-10-20: the PropFirm branch documents a "permissive filter floor —
    // the GA's output is judged by the prop-firm window-pass score", yet it set
    // min_profit = 0.0, i.e. it required fitness > 0. After the PropFirm
    // objective stopped rewarding one-trade lottery genomes, all 1768 archived
    // candidates had negative fitness (the best active genome: PF 1.86, DD 1.8%,
    // 50 trades, fitness -0.26) and the mode produced zero selections before the
    // window gate ran. The floor must stay permissive; acceptance is the window
    // gate, cost bands and walk-forward.
    let mut config = DiscoveryConfig::default();
    config.mode = DiscoveryMode::PropFirm;
    let prop = config.apply_mode_overrides();
    assert_eq!(
        prop.filtering.min_profit,
        f64::NEG_INFINITY,
        "the PropFirm floor must not require positive fitness"
    );

    let mut gene = profitable_gene("gene_negative_fitness_but_tradeable");
    gene.fitness = -0.25;
    assert!(
        !gene.passes_filter(&FilteringConfig::default()),
        "the default floor rejects a negative-fitness genome; the old PropFirm floor reimposed exactly this"
    );
    assert!(
        gene.passes_filter(&prop.filtering),
        "the PropFirm floor must admit a tradeable negative-fitness genome to the validation chain"
    );
}

#[test]
fn risky_search_judges_at_two_percent_and_leaves_the_live_ceiling_alone() {
    let mut settings = neoethos_core::Settings::default();
    settings.system.trading_mode = "risky".to_string();
    assert_eq!(settings.risk.risky_max_risk_per_trade, Some(0.30));
    let band = |settings: &neoethos_core::Settings| {
        let c = DiscoveryConfig::from_settings(settings).apply_mode_overrides();
        (c.risk_per_trade_min, c.risk_per_trade_max)
    };
    assert_eq!(band(&settings), (0.0, 0.02));

    // Unset: judged at the live ceiling, as before the two were separated.
    settings.risk.risky_search_max_risk_per_trade = None;
    assert_eq!(band(&settings), (0.0, 0.30));

    // A fixed-band experiment sets the floor too and keeps its band.
    settings.risk.risky_search_max_risk_per_trade = Some(0.02);
    settings.risk.risky_min_risk_per_trade = Some(0.30);
    assert_eq!(band(&settings), (0.30, 0.30));
}

#[test]
fn unset_mode_band_inherits_the_shared_one() {
    // Behaviour when NO per-mode band is set must be pure inheritance of the
    // shared band. The Risky 30% ceiling is now a default (operator decision
    // 2026-08-09), so clear the per-mode bands explicitly to exercise the
    // inheritance path rather than relying on the default being None.
    let mut settings = neoethos_core::Settings::default();
    settings.risk.min_risk_per_trade = 0.002;
    settings.risk.max_risk_per_trade = 0.05;
    settings.risk.risky_min_risk_per_trade = None;
    settings.risk.risky_max_risk_per_trade = None;
    settings.risk.risky_search_max_risk_per_trade = None;
    settings.risk.prop_firm_min_risk_per_trade = None;
    settings.risk.prop_firm_max_risk_per_trade = None;

    for mode in [
        DiscoveryMode::Risky,
        DiscoveryMode::PropFirm,
        DiscoveryMode::Strict,
    ] {
        let c = DiscoveryConfig {
            mode,
            ..DiscoveryConfig::from_settings(&settings)
        }
        .apply_mode_overrides();
        assert!((c.risk_per_trade_min - 0.002).abs() < 1e-12, "{mode:?}");
        assert!((c.risk_per_trade_max - 0.05).abs() < 1e-12, "{mode:?}");
    }
}

#[test]
fn mode_band_rejects_nonsense_and_orders_itself() {
    let mut settings = neoethos_core::Settings::default();
    settings.system.trading_mode = "risky".to_string();
    settings.risk.max_risk_per_trade = 0.03;

    // A zero / negative / non-finite max means "not set" -> inherit.
    settings.risk.risky_max_risk_per_trade = None;
    for bad in [Some(0.0), Some(-0.5), Some(f64::NAN)] {
        settings.risk.risky_search_max_risk_per_trade = bad;
        let c = DiscoveryConfig::from_settings(&settings);
        assert!((c.risk_per_trade_max - 0.03).abs() < 1e-12, "bad={bad:?}");
    }

    // min above max cannot invert the band, and nothing exceeds 100%.
    settings.risk.risky_min_risk_per_trade = Some(0.9);
    settings.risk.risky_search_max_risk_per_trade = Some(0.2);
    let c = DiscoveryConfig::from_settings(&settings);
    assert!(c.risk_per_trade_max >= c.risk_per_trade_min);
    assert!(c.risk_per_trade_max <= 1.0 && c.risk_per_trade_min >= 0.0);

    settings.risk.risky_min_risk_per_trade = None;
    settings.risk.risky_search_max_risk_per_trade = Some(9.0);
    let c = DiscoveryConfig::from_settings(&settings);
    assert_eq!(c.risk_per_trade_max, 1.0, "capped at 100% of the account");
}

#[test]
fn a_wiped_out_account_is_rejected_however_well_it_scores() {
    use crate::quality::empty_metrics;
    // The candidate that motivated this gate: 4 917 trades, profit factor 2.85,
    // graded EXCELLENT — on an account whose equity curve bottomed at
    // -30 596 EUR. A drawdown past 100 % is not a bad score, it is a state that
    // cannot exist, so no other metric may compensate for it.
    let mut ruined = empty_metrics("gene_332618_18");
    ruined.profit_factor = 2.85;
    ruined.win_rate = 0.38;
    ruined.trades_per_month = 40.0;
    ruined.positive_months = 100;
    ruined.avg_monthly_return_pct = 65.0;
    ruined.max_drawdown_pct = 4.031; // 403.1 % — a fraction, despite the name
    assert!(!super::survived_the_backtest(&ruined));

    // Exactly total loss is still ruin.
    ruined.max_drawdown_pct = 1.0;
    assert!(!super::survived_the_backtest(&ruined));

    // A severe but survivable drawdown stays eligible: this gate decides
    // possibility, not quality.
    ruined.max_drawdown_pct = 0.438; // the 43.8 % seen on a real survivor
    assert!(super::survived_the_backtest(&ruined));
}

#[test]
fn risky_mode_keeps_the_operators_activity_floor() {
    // Activity is an optional economic preference. A positive value must reach
    // the search unchanged; a separate assertion below verifies that zero can
    // genuinely disable it.
    let mut config = DiscoveryConfig::default();
    config.min_trades_per_day = 1.0;
    config.mode = DiscoveryMode::Risky;
    let risky = config.apply_mode_overrides();
    assert!(
        (risky.min_trades_per_day - 1.0).abs() < 1e-9,
        "risky rewrote the activity floor to {}",
        risky.min_trades_per_day
    );

    // The quality floors around it are still deliberately loosened — this test
    // must not be read as risky having become strict.
    assert!(risky.filtering.min_profit_factor <= 0.0);
    assert!(risky.filtering.min_win_rate <= 0.0);

    let mut settings = neoethos_core::Settings::default();
    settings.system.trading_mode = "risky".to_string();
    settings.models.prop_search_val_min_trades_per_day = 0.0;
    assert_eq!(
        DiscoveryConfig::from_settings(&settings).min_trades_per_day,
        0.0,
        "zero must disable the cadence preference rather than being raised to 0.2"
    );

    // One trade a day over a year of weekdays is roughly a year of weekdays'
    // worth of in-market bars, not one trade in total.
    let year_of_weekdays: Vec<i64> = (0..365)
        .map(|d| (1_700_000_000_i64 + d * 86_400) * 1000)
        .collect();
    let required = super::min_trades_required(&year_of_weekdays, 1.0, year_of_weekdays.len());
    assert!(
        required > 200 && required < 366,
        "expected ~one per weekday, got {required}"
    );
}

/// A candidate that makes money after costs — the baseline every shape test
/// below starts from, because since 2026-08-09 nothing reaches a shape check
/// until it has cleared the expectancy floor.
fn profitable_metrics(id: &str) -> crate::quality::StrategyMetrics {
    let mut m = crate::quality::empty_metrics(id);
    m.total_trades = 500;
    m.profit_per_trade = 12.0;
    m.net_expectancy_stderr = 3.0;
    m.net_expectancy_t_stat = 4.0;
    m
}

/// THE GUARD AGAINST THE REWARD HACK RETURNING.
///
/// The trailing stop became searchable in the same change that added this test.
/// Under a payoff-floor objective that is a free win for the GA: widening the
/// trail raises the payoff ratio without touching the money. Measured on real
/// EURUSD bars while sweeping exactly that knob —
///
///   trail multiplier 1.0 → payoff 0.91, expectancy -4.15 pips/trade
///   trail multiplier 3.0 → payoff 2.53, expectancy -4.18 pips/trade
///
/// — the payoff moved by a factor of 2.8 and the expectancy did not move at all.
/// On a driftless price, exit geometry redistributes the (win-rate, payoff)
/// split and their product stays pinned at minus the cost.
///
/// So a 2.0 payoff floor ACCEPTS the second row and REJECTS the first, and the
/// second row empties the account marginally faster. If this test ever fails,
/// the payoff floor has become sufficient on its own again and the search is
/// once more selecting for a number that is not money.
#[test]
fn a_high_payoff_money_loser_is_refused_by_name() {
    use super::{TargetProfile, TargetProfileRejection};
    use crate::quality::empty_metrics;

    let profile = TargetProfile {
        min_payoff_ratio: 2.0,
        ..TargetProfile::default()
    };

    // The measured reward hack, in the analyzer's own units. Payoff 2.53 clears
    // the 2.0 floor outright; the average trade still loses money after costs.
    let mut hacked = empty_metrics("trail_mult_3");
    hacked.total_trades = 4_000;
    hacked.payoff_ratio = 2.53;
    hacked.win_rate = 0.24;
    hacked.profit_per_trade = -4.18; // pips, net of spread + commission
    hacked.net_expectancy_stderr = 0.35;
    hacked.net_expectancy_t_stat = -11.9;

    assert_eq!(
        profile.evaluate(&hacked),
        Err(TargetProfileRejection::NegativeNetExpectancy),
        "a payoff of {} must not survive an expectancy of {} per trade",
        hacked.payoff_ratio,
        hacked.profit_per_trade
    );
    assert!(!profile.accepts(&hacked));

    // And the refusal is NOT something a configuration can switch off. There is
    // no `min_net_expectancy_per_trade` that admits a money-loser: the field is
    // a floor, `0.0` already means "strictly positive", and the loader clamps
    // negatives away. Assert on the type directly so a future edit that adds an
    // `if self.min_net_expectancy_per_trade > 0.0` guard — turning it into an
    // opt-in preference like its neighbours — fails here.
    let all_gates_off = TargetProfile::default();
    assert_eq!(
        all_gates_off.evaluate(&hacked),
        Err(TargetProfileRejection::NegativeNetExpectancy),
        "an empty target profile must still refuse a money-loser"
    );

    // The mirror case, which is the whole reason the payoff floor is demoted
    // rather than deleted: the SAME strategy family at trail multiplier 1.0 has
    // a payoff of 0.91 and the same losing expectancy. Both must be refused, and
    // for the same named reason — the payoff ratio must not be what decides.
    let mut unhacked = hacked.clone();
    unhacked.payoff_ratio = 0.91;
    unhacked.win_rate = 0.52;
    unhacked.profit_per_trade = -4.15;
    assert_eq!(
        profile.evaluate(&unhacked),
        Err(TargetProfileRejection::NegativeNetExpectancy)
    );

    // A money-MAKER with a modest payoff survives the expectancy floor and is
    // then refused by the payoff preference, by that name. That is what
    // "secondary filter" means: it can only narrow, never admit.
    let mut modest = profitable_metrics("modest_but_profitable");
    modest.payoff_ratio = 1.10;
    modest.win_rate = 0.62;
    assert_eq!(
        profile.evaluate(&modest),
        Err(TargetProfileRejection::PayoffTooLow)
    );
    assert!(
        TargetProfile::default().accepts(&modest),
        "with no shape preference configured, a profitable candidate survives"
    );
}

/// Positive expectancy is necessary, not sufficient, once a significance bar is
/// configured — and the bar must be opt-in, because choosing it is an operator
/// decision rather than a correctness bound.
#[test]
fn the_expectancy_significance_bar_is_opt_in_and_binds_when_set() {
    use super::{TargetProfile, TargetProfileRejection};

    // +20 per trade over 30 trades with a per-trade sd of ~197: the standard
    // error is 36, so the point estimate is well inside its own noise.
    let mut noisy = profitable_metrics("thirty_trades");
    noisy.total_trades = 30;
    noisy.profit_per_trade = 20.0;
    noisy.net_expectancy_stderr = 36.0;
    noisy.net_expectancy_t_stat = 20.0 / 36.0;

    // Sign only (the default): it survives, and the run reports the standard
    // error next to the number so the operator can see what it is worth.
    assert!(TargetProfile::default().accepts(&noisy));

    let strict = TargetProfile {
        min_expectancy_t_stat: 2.0,
        ..TargetProfile::default()
    };
    assert_eq!(
        strict.evaluate(&noisy),
        Err(TargetProfileRejection::ExpectancyNotSignificant)
    );

    // The same expectancy measured over enough trades clears it.
    let mut solid = noisy.clone();
    solid.total_trades = 5_000;
    solid.net_expectancy_stderr = 2.8;
    solid.net_expectancy_t_stat = 20.0 / 2.8;
    assert!(strict.accepts(&solid));
}

/// A candidate that never traded reports an expectancy of exactly 0.0. Nothing
/// traded is not an edge, and the strict `>` in the gate is what says so.
#[test]
fn a_candidate_with_no_trades_is_not_an_edge() {
    use super::{TargetProfile, TargetProfileRejection};
    use crate::quality::empty_metrics;

    assert_eq!(
        TargetProfile::default().evaluate(&empty_metrics("silent")),
        Err(TargetProfileRejection::NegativeNetExpectancy)
    );
}

#[test]
fn the_target_profile_separates_win_rate_from_payoff() {
    use super::TargetProfile;

    // The operator's stated target: 57-65 % of trades win, each winner worth
    // about 2.2 losers.
    let profile = TargetProfile {
        min_win_rate: 0.57,
        min_payoff_ratio: 2.2,
        max_in_market: 0.35,
        ..TargetProfile::default()
    };

    // Every fixture below starts PROFITABLE. Before 2026-08-09 these fixtures
    // were built from `empty_metrics`, i.e. zero expectancy, and still passed —
    // because the profile had no opinion about money at all. That is exactly the
    // hole this file now guards.
    let mut wanted = profitable_metrics("wanted");
    wanted.win_rate = 0.60;
    wanted.payoff_ratio = 2.21;
    wanted.in_market_pct = 0.20;
    assert!(profile.accepts(&wanted));

    // A trend follower: excellent payoff, far too few winners. A perfectly good
    // system — just not this one, which is the whole reason the two are stated
    // separately instead of through profit factor.
    let mut trend = wanted.clone();
    trend.win_rate = 0.32;
    trend.payoff_ratio = 5.0;
    assert!(!profile.accepts(&trend));

    // A scalper: wins constantly, gives it all back on the losers.
    let mut scalper = wanted.clone();
    scalper.win_rate = 0.82;
    scalper.payoff_ratio = 0.4;
    assert!(!profile.accepts(&scalper));

    // In the market 78 % of the time — the figure a real GPU run reported —
    // is not selecting entries, whatever the other numbers say.
    let mut always_in = wanted.clone();
    always_in.in_market_pct = 0.78;
    assert!(!profile.accepts(&always_in));

    // Unmeasurable exposure must not be read as "never in the market", or the
    // candidates with no exit times sail through the one gate meant for them.
    let mut unknown_exposure = wanted.clone();
    unknown_exposure.in_market_pct = 0.0;
    assert!(profile.accepts(&unknown_exposure));

    // An empty profile states no SHAPE preference, so both survive — but note
    // what changed: "empty" is no longer "vacuous". Both of these are profitable
    // fixtures. Strip the profit and the empty profile refuses them, which is
    // the one opinion the profile is not allowed to drop.
    assert!(TargetProfile::default().accepts(&trend));
    assert!(TargetProfile::default().accepts(&scalper));

    let mut broke = trend.clone();
    broke.profit_per_trade = -0.01;
    assert!(
        !TargetProfile::default().accepts(&broke),
        "no configuration admits a candidate that loses money on the average trade"
    );
}

/// The report must name the mode the engine actually runs.
///
/// `neoethos-core`'s `resolved_config::resolve_discovery_mode` and
/// `neoethos_search::discovery::resolve_discovery_mode` are two functions with
/// the SAME NAME in two crates, and until 2026-08-04 they read different
/// inputs: the engine read `system.trading_mode` + `models.discovery_mode`, the
/// display read only `models.discovery_mode` and could never return "risky".
/// Every Risky run — the mode the operator actually uses — was reported as
/// `prop_firm`, and `models.discovery_mode = "legacy"` (which the engine
/// accepts as Strict) was reported as `prop_firm` too.
///
/// This test lives in neoethos-search because search depends on core and can
/// therefore see both sides. That is exactly why the two drifted: neither
/// crate could check it alone.
#[test]
fn primary_risky_mode_uses_its_own_start_target_and_deadline() {
    let mut settings = neoethos_core::Settings::default();
    assert_eq!(settings.system.trading_mode, "risky");
    let fallback = DiscoveryConfig::default();
    assert_eq!(fallback.mode, DiscoveryMode::Risky);
    assert_eq!(fallback.initial_balance, 100.);
    assert!(fallback.apply_mode_overrides().prop_firm_gate.is_none());
    settings.system.account_currency = "EUR".into();
    settings.risk.initial_balance = 10_000.;
    let risky = DiscoveryConfig::from_settings(&settings);
    assert_eq!(risky.mode, DiscoveryMode::Risky);
    assert_eq!(risky.initial_balance, 100.);
    assert_eq!(risky.risky_target_balance, 50_000.);
    assert_eq!(risky.risky_horizon_days, 180.);
    let evaluation = risky.evaluation_config(Some(1.1));
    assert_eq!(evaluation.initial_equity, 100.);
    assert_eq!(evaluation.account_currency, "EUR");
    assert_eq!(evaluation.growth_goal.unwrap().target_balance, 50_000.);
    settings.system.trading_mode = "prop_firm".into();
    let prop = DiscoveryConfig::from_settings(&settings);
    assert_eq!(prop.initial_balance, 10_000.);
    assert!(!prop.evaluation_config(Some(1.1)).growth_objective);
    settings.system.trading_mode = "risky".into();
    settings.models.discovery_mode = "strict".into();
    assert_eq!(
        DiscoveryConfig::from_settings(&settings).initial_balance,
        10_000.
    );
}

#[test]
fn display_mode_matches_the_engine_mode() {
    // (trading_mode, discovery_mode) -> the mode string the report must print.
    let cases: &[(&str, &str, &str, DiscoveryMode)] = &[
        (
            "prop_firm",
            "prop_firm",
            "prop_firm",
            DiscoveryMode::PropFirm,
        ),
        ("risky", "prop_firm", "risky", DiscoveryMode::Risky),
        ("growth", "prop_firm", "risky", DiscoveryMode::Risky),
        // The escape hatch wins over the master switch, in both vocabularies.
        ("risky", "strict", "strict", DiscoveryMode::Strict),
        ("prop_firm", "strict", "strict", DiscoveryMode::Strict),
        ("risky", "legacy", "strict", DiscoveryMode::Strict),
        // Unknown trading modes fall back to prop_firm on both sides.
        ("", "prop_firm", "prop_firm", DiscoveryMode::PropFirm),
        (
            "nonsense",
            "prop_firm",
            "prop_firm",
            DiscoveryMode::PropFirm,
        ),
    ];

    for (trading_mode, discovery_mode, expected_label, expected_engine) in cases {
        let mut settings = neoethos_core::Settings::default();
        settings.system.trading_mode = (*trading_mode).to_string();
        settings.models.discovery_mode = (*discovery_mode).to_string();

        let engine = DiscoveryConfig::from_settings(&settings);
        assert_eq!(
            engine.mode, *expected_engine,
            "engine mode changed for trading_mode={trading_mode:?} \
             discovery_mode={discovery_mode:?}"
        );

        let displayed = neoethos_core::resolved_config::ResolvedConfig::from_settings(&settings);
        assert_eq!(
            displayed.search.mode, *expected_label,
            "the report says mode {:?} but the engine runs {:?} \
             (trading_mode={trading_mode:?}, discovery_mode={discovery_mode:?}). \
             Change both resolvers or neither.",
            displayed.search.mode, engine.mode
        );
    }
}

/// `models.discovery_mode` is RESTRICTED, not merged into `system.trading_mode`.
///
/// It reaches `Strict`, which `trading_mode` structurally cannot express, so
/// merging the two would delete a regime. What it must NOT do is silently
/// accept `risky` / `prop_firm` — the two values the CLI TUI has been offering
/// — and decide nothing with them, which is what "the knob I set changed
/// nothing" looked like from the operator's chair.
///
/// This locks the accepted set at exactly `strict | legacy`. Everything else
/// returns `None`, which is what makes the fall-through to `system.trading_mode`
/// nameable in the log instead of invisible.
#[test]
fn discovery_mode_accepts_only_strict_and_legacy() {
    for accepted in ["strict", "legacy", "  STRICT  ", "Legacy"] {
        assert_eq!(
            discovery_mode_from_config(accepted),
            Some(DiscoveryMode::Strict),
            "models.discovery_mode = {accepted:?} must select the Strict pipeline"
        );
    }
    for no_op in [
        "",
        "  ",
        "risky",
        "prop_firm",
        "growth",
        "permissive",
        "nonsense",
    ] {
        assert_eq!(
            discovery_mode_from_config(no_op),
            None,
            "models.discovery_mode = {no_op:?} decides NOTHING and must report so, not \
             masquerade as a selected regime"
        );
    }

    // The fall-through itself: a no-op value leaves `system.trading_mode` in
    // charge, in both directions.
    assert_eq!(
        resolve_discovery_mode("risky", "prop_firm"),
        DiscoveryMode::Risky,
        "discovery_mode='prop_firm' must not override trading_mode='risky'"
    );
    assert_eq!(
        resolve_discovery_mode("prop_firm", "risky"),
        DiscoveryMode::PropFirm,
        "discovery_mode='risky' is a no-op — the regime comes from trading_mode"
    );
}

/// The duplicate knobs resolve to the winner this wave documented, and the
/// loser is genuinely ignored.
///
/// Three knobs exist twice under different section names. This test sets the
/// LOSING copy to a value that would be unmistakable if it ever bound, and
/// asserts the winner's number came through. Without it, "which copy wins" is a
/// claim in a comment; with it, changing the precedence fails a test that names
/// the money at stake.
#[test]
fn duplicate_knobs_resolve_to_the_documented_winner() {
    let mut settings = neoethos_core::Settings::default();

    // Winners.
    settings.system.symbol = "EURUSD".to_string();
    settings.system.account_currency = "GBP".to_string();
    settings.risk.backtest_spread_pips = 1.25;
    settings.risk.slippage_pips = 0.25;
    settings.risk.commission_per_lot = 7.0;
    settings.risk.commission_per_lot_is_per_side = false;

    // Losers — deliberately absurd, so binding them would be obvious.
    settings.models.eval_runtime.symbol = Some("XAUUSD".to_string());
    settings.models.eval_runtime.account_currency = Some("JPY".to_string());
    settings.models.eval_runtime.spread_pips = Some(99.0);
    settings.models.eval_runtime.commission_per_trade = Some(999.0);

    let cfg = DiscoveryConfig::from_settings(&settings);

    assert_eq!(
        cfg.evaluation_symbol, "EURUSD",
        "system.symbol wins; models.eval_runtime.symbol must not reach discovery"
    );
    assert_eq!(
        cfg.evaluation_account_currency, "GBP",
        "system.account_currency wins; a wrong currency silently rescales every result"
    );
    assert!(
        (cfg.evaluation_spread_pips - 1.75).abs() < 1e-9,
        "risk.backtest_spread_pips + two risk.slippage_pips fill assumptions wins \
         (expected 1.75, got {}); \
         models.eval_runtime.spread_pips is what the Settings screen calls \
         cost.spread_pips and it must not bind in discovery",
        cfg.evaluation_spread_pips
    );
    assert!(
        cfg.evaluation_commission_per_trade < 100.0,
        "risk.commission_per_lot wins (got {}); models.eval_runtime.commission_per_trade \
         must not bind in discovery",
        cfg.evaluation_commission_per_trade
    );
}

/// The sensitivity ("higher commission") stress pass can never charge LESS than
/// the run it stresses.
///
/// `models.prop_search_sensitivity_commission_per_lot` is assigned straight into
/// `BacktestSettings::commission_per_trade`, which every evaluator subtracts
/// exactly once per closed trade — the same contract as the baseline. It was the
/// one commission input that skipped `round_trip_commission_per_lot`, so at the
/// shipped defaults (7.0 here, 7.0 per side → 14.0 round trip on the baseline)
/// the stress scenario cost half the baseline and every candidate passed it.
#[test]
fn sensitivity_commission_is_round_trip_and_never_below_the_baseline() {
    let mut settings = neoethos_core::Settings::default();
    settings.risk.commission_per_lot = 7.0;
    settings.risk.commission_per_lot_is_per_side = true;

    // The shipped state: the same quote on both knobs.
    settings.models.prop_search_sensitivity_commission_per_lot = 7.0;
    let cfg = DiscoveryConfig::from_settings(&settings);
    assert!(
        cfg.sensitivity_commission_per_lot >= cfg.evaluation_commission_per_trade,
        "the stress pass charged {} while the baseline charged {} — a cheaper \
         stress test passes everything",
        cfg.sensitivity_commission_per_lot,
        cfg.evaluation_commission_per_trade
    );

    // A genuinely harsher quote survives the conversion and is NOT clamped down.
    settings.models.prop_search_sensitivity_commission_per_lot = 20.0;
    let cfg = DiscoveryConfig::from_settings(&settings);
    assert!(
        (cfg.sensitivity_commission_per_lot - 40.0).abs() < 1e-9,
        "a per-side quote of 20.0 is a 40.0 round trip, got {}",
        cfg.sensitivity_commission_per_lot
    );

    // With a round-trip quote the flag must not double anything.
    settings.risk.commission_per_lot_is_per_side = false;
    settings.models.prop_search_sensitivity_commission_per_lot = 20.0;
    let cfg = DiscoveryConfig::from_settings(&settings);
    assert!(
        (cfg.sensitivity_commission_per_lot - 20.0).abs() < 1e-9,
        "a round-trip quote must pass through unchanged, got {}",
        cfg.sensitivity_commission_per_lot
    );
}

/// `models.discovery_runtime` is the ONLY operator input for the discovery
/// runtime knobs, and an out-of-range value keeps the default.
///
/// The six `NEOETHOS_BOT_PREFILTER_*` / `_FUNNEL_*` / `_MIN_HISTORY_YEARS`
/// names were deleted on 2026-08-10. `prefilter_top_k` is the exact key
/// `shipped_config_matches_defaults.rs` exists to protect — at 50 the base
/// feature set collapses from 217 columns to roughly 64, with the SMC, session
/// and footprint families dying first — so a second, invisible way to set it
/// was the highest-cost env var in the crate.
#[test]
fn discovery_runtime_reads_config_and_keeps_the_default_on_garbage() {
    let mut settings = neoethos_core::Settings::default();
    settings.models.discovery_runtime.prefilter_top_k = 240;
    settings.models.discovery_runtime.prefilter_insample_frac = f64::NAN;
    settings.models.discovery_runtime.funnel_stage1_pct = 5.0;
    settings.models.discovery_runtime.stage1_window = "sideways".to_string();

    let resolved = DiscoveryRuntimeOverrides::from_settings(&settings);
    let default = DiscoveryRuntimeOverrides::default();

    assert_eq!(resolved.prefilter_top_k, 240);
    assert_eq!(
        resolved.prefilter_insample_frac, default.prefilter_insample_frac,
        "a non-finite fraction must keep the default, and say so"
    );
    assert!(
        (resolved.funnel_stage1_pct - 1.0).abs() < 1e-9,
        "an out-of-range funnel fraction is clamped to 1.0, not accepted"
    );
    assert_eq!(
        resolved.stage1_window, default.stage1_window,
        "an unrecognised stage1_window keeps the OOS-safe default"
    );
}

/// The report must describe the engine it reports on — for EVERY mode, and by
/// reading what the report ACTUALLY prints.
///
/// Supersedes the 2026-08-03 version of this test, which asserted against
/// display literals RETYPED into the test body:
///
/// ```ignore
/// let displayed_max_drawdown = 0.15_f64;   // <- a third copy, not the display
/// assert_eq!(enforced.max_dd, displayed_max_drawdown, ...);
/// ```
///
/// That guards one edge of a triangle. Measured 2026-08-04: with
/// `resolved_config.rs`'s floors edited to 0.20 / 0.9 / 0.99 / 9.9, the old
/// test still reported `ok` — it could not fail for display drift, which is
/// the only drift it was written to catch. It now calls
/// `ResolvedConfig::from_settings` and compares the real thing.
///
/// `min_fitness_score` and `min_trades` are still excluded: both are
/// config-driven on the display side rather than mode-derived.
#[test]
fn display_floors_match_the_enforced_ones() {
    for (trading_mode, discovery_mode) in [
        ("prop_firm", "prop_firm"),
        ("risky", "prop_firm"),
        ("prop_firm", "strict"),
    ] {
        let mut settings = neoethos_core::Settings::default();
        settings.system.trading_mode = trading_mode.to_string();
        settings.models.discovery_mode = discovery_mode.to_string();

        // What the engine will enforce: `from_settings` applies the mode
        // overrides, so this is the post-override floor set.
        let enforced = DiscoveryConfig::from_settings(&settings).filtering;
        // What `neoethos-cli config` and the Settings UI will print.
        let shown =
            neoethos_core::resolved_config::ResolvedConfig::from_settings(&settings).filters;

        let ctx = format!("trading_mode={trading_mode:?} discovery_mode={discovery_mode:?}");
        assert_eq!(
            shown.max_drawdown, enforced.max_dd,
            "[{ctx}] report shows max drawdown {} but the engine enforces {}. \
             Change both or neither.",
            shown.max_drawdown, enforced.max_dd
        );
        assert_eq!(
            shown.min_sharpe, enforced.min_sharpe,
            "[{ctx}] report shows min sharpe {} but the engine enforces {}. \
             Change both or neither.",
            shown.min_sharpe, enforced.min_sharpe
        );
        assert_eq!(
            shown.min_win_rate, enforced.min_win_rate,
            "[{ctx}] report shows min win rate {} but the engine enforces {}. \
             Change both or neither.",
            shown.min_win_rate, enforced.min_win_rate
        );
        assert_eq!(
            shown.min_profit_factor, enforced.min_profit_factor,
            "[{ctx}] report shows min profit factor {} but the engine enforces {}. \
             Change both or neither.",
            shown.min_profit_factor, enforced.min_profit_factor
        );
    }
}

#[test]
fn choosing_a_mode_changes_what_the_mode_says_it_changes() {
    // `apply_mode_overrides` was called from tests and nowhere else, so every
    // real run used the struct defaults regardless of `trading_mode`: max_dd
    // 0.15, min_win_rate 0.50, min_profit_factor 1.20. Risky's 0.60 cap and
    // PropFirm's 0.50 existed and never took effect, and the search found
    // nothing in any mode — 1 713 of 2 211 candidates rejected against a
    // drawdown cap the selected mode had raised.
    let mut settings = neoethos_core::Settings::default();

    settings.system.trading_mode = "risky".to_string();
    settings.models.discovery_mode = "prop_firm".to_string();
    let risky = DiscoveryConfig::from_settings(&settings);
    assert_eq!(risky.mode, DiscoveryMode::Risky);
    assert!(
        risky.filtering.max_dd > 0.5,
        "risky kept the default cap: {}",
        risky.filtering.max_dd
    );

    settings.system.trading_mode = "prop_firm".to_string();
    let prop = DiscoveryConfig::from_settings(&settings);
    assert_eq!(prop.mode, DiscoveryMode::PropFirm);
    assert!(
        prop.filtering.max_dd > 0.3,
        "prop_firm kept the default cap: {}",
        prop.filtering.max_dd
    );

    // Strict is the one mode whose floors ARE the defaults, so it is the
    // control: if this loosened too, the overrides would be firing for
    // everyone rather than per mode.
    settings.models.discovery_mode = "strict".to_string();
    let strict = DiscoveryConfig::from_settings(&settings);
    assert_eq!(strict.mode, DiscoveryMode::Strict);
    assert!(
        strict.filtering.max_dd <= 0.2,
        "strict should stay tight: {}",
        strict.filtering.max_dd
    );
}

/// The "nonzero_signals" stage builds the SMC gate arrays once for the whole
/// candidate pool instead of once per candidate. Pins that the pool-wide build
/// changes nothing the funnel reads: same survivors, same order, same signal
/// vectors, same "fired at all" count as screening each candidate on its own.
///
/// The fixture is 100 bars, so this pins arithmetic only. The stage exists as
/// a hoist because the rebuild is a full-series cost repeated per candidate —
/// that is not observable at this size and is not claimed here.
#[test]
fn signal_count_screen_matches_screening_each_candidate_alone() {
    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let eval_config =
        EvaluationConfig::for_symbol("EURUSD", "USD", ohlcv.close.last().copied(), None, None);

    let base = Gene {
        indices: vec![0, 1],
        weights: vec![1.0, 0.5],
        long_threshold: 0.4,
        short_threshold: -0.4,
        ..Gene::default()
    };
    let candidates: Vec<(usize, Gene)> = vec![
        (
            7,
            Gene {
                strategy_id: "no-flags".to_string(),
                ..base.clone()
            },
        ),
        (
            2,
            Gene {
                strategy_id: "ob".to_string(),
                use_ob: true,
                ..base.clone()
            },
        ),
        (
            11,
            Gene {
                strategy_id: "structure".to_string(),
                use_bos: true,
                use_choch: true,
                ..base.clone()
            },
        ),
        // Never crosses its long threshold: exercises the zero-signal branch
        // the funnel reports as "zero_signals_after_smc_gate".
        (
            3,
            Gene {
                strategy_id: "silent".to_string(),
                long_threshold: 1e9,
                short_threshold: -1e9,
                ..base.clone()
            },
        ),
        (
            5,
            Gene {
                strategy_id: "all-flags".to_string(),
                use_ob: true,
                use_fvg: true,
                use_liq_sweep: true,
                mtf_confirmation: true,
                use_premium_discount: true,
                use_inducement: true,
                use_bos: true,
                use_choch: true,
                use_eqh: true,
                use_eql: true,
                use_displacement: true,
                ..base
            },
        ),
    ];
    let min_trades = 3usize;

    let expected: Vec<(usize, Gene, Vec<i8>)> = candidates
        .iter()
        .filter_map(|(idx, gene)| {
            let sig = signals_for_gene_full(&features, &ohlcv, gene, &eval_config)
                .expect("valid test signal inputs");
            let firing = sig.iter().filter(|v| **v != 0).count();
            (firing >= min_trades).then(|| (*idx, gene.clone(), sig))
        })
        .collect();
    let expected_nonzero = candidates
        .iter()
        .filter(|(_, gene)| {
            signals_for_gene_full(&features, &ohlcv, gene, &eval_config)
                .expect("valid test signal inputs")
                .iter()
                .any(|v| *v != 0)
        })
        .count();

    // Both branches of the funnel's two counters must be exercised, otherwise
    // the comparison below cannot catch a regression in either.
    assert!(
        !expected.is_empty() && expected.len() < candidates.len(),
        "fixture must both keep and drop candidates (kept {} of {})",
        expected.len(),
        candidates.len()
    );
    assert!(expected_nonzero > 0 && expected_nonzero < candidates.len());

    let (survivors, nonzero) =
        screen_candidates_by_signal_count(&features, &ohlcv, candidates, &eval_config, min_trades)
            .expect("candidate screen succeeds");
    assert_eq!(nonzero, expected_nonzero, "'fired at all' count");
    assert_eq!(survivors.len(), expected.len(), "survivor count");
    for (got, want) in survivors.iter().zip(expected.iter()) {
        assert_eq!(got.0, want.0, "candidate index (order must be preserved)");
        assert_eq!(got.1, want.1, "gene");
        let regenerated = signals_for_gene_full(&features, &ohlcv, &got.1, &eval_config)
            .expect("the same frozen input regenerates the screened signal");
        assert_eq!(
            regenerated, want.2,
            "signal vector for candidate {}",
            want.0
        );
    }
}

/// Pins that the screen builds the SMC gate arrays ONCE for the whole pool.
///
/// A reviewer moved the build back inside the `filter_map` — strictly worse
/// than the code before the hoist, since it also pays the row-pack per
/// candidate — and all 379 tests stayed green. The saving could be handed back
/// with no signal at all, which makes this the only assertion that defends it.
#[test]
fn the_screen_builds_the_gate_arrays_once_for_the_whole_pool() {
    use crate::genetic::search_engine::SMC_GATE_BUILD_CALLS;

    let features = sample_feature_frame();
    let ohlcv = sample_ohlcv();
    let eval_config =
        EvaluationConfig::for_symbol("EURUSD", "USD", ohlcv.close.last().copied(), None, None);
    let base = Gene {
        indices: vec![0, 1],
        weights: vec![1.0, 0.5],
        long_threshold: 0.4,
        short_threshold: -0.4,
        ..Gene::default()
    };
    let genes: Vec<(usize, Gene)> = (0..6)
        .map(|i| {
            (
                i,
                Gene {
                    strategy_id: format!("g{i}"),
                    ..base.clone()
                },
            )
        })
        .collect();

    // One rayon worker, so every build the screen triggers is counted on the
    // thread doing the counting. With the default pool the work is stolen
    // across threads and a thread-local counter sees a fraction of the truth —
    // which is the same class of mistake as the process-global it replaced.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("single-worker pool");
    let built = pool.install(|| {
        let before = SMC_GATE_BUILD_CALLS.with(|c| c.get());
        let _ = super::screen_candidates_by_signal_count(&features, &ohlcv, genes, &eval_config, 0);
        SMC_GATE_BUILD_CALLS.with(|c| c.get()) - before
    });

    assert_eq!(
        built, 1,
        "screening six candidates built the gate arrays {built} times — the whole point          of the hoist is that it is one, whatever the pool size"
    );
}

// ─────────────────────────────────────────────────────────────────────────
// 2026-08-04 — "one computation, several call sites, each passing something
// different, while a comment claims they agree".
//
// `DiscoveryConfig` has TWO production constructors:
//
//   * `DiscoveryConfig::from_settings(&settings)` — the normal path.
//   * `DiscoveryConfig::default()` — the fallback taken when the settings
//     file cannot be read. `neoethos_app::server::engines_control` does
//     exactly this:
//         Some(settings) => DiscoveryConfig::from_settings(settings),
//         None           => DiscoveryConfig::default(),
//     and `neoethos_app::main`'s headless loop constructs one directly.
//
// `default()` hand-writes ~50 literals and its comments assert they match
// the config side ("these defaults match ModelsConfig::default", "Search-
// memory ledger defaults mirror DiscoveryLedgerConfig::default"). Nothing
// checked that claim. A hand-copied literal that drifts from the config
// default does not fail to compile, does not warn, and produces a run that
// looks completely normal — the filter floors drifted five points exactly
// this way.
//
// These tests make the claim executable. The first compares the whole
// `Debug` rendering rather than a hand-maintained field list, because a
// hand-maintained list would need the same discipline it is meant to
// enforce: add a field to `DiscoveryConfig`, forget to wire it into
// `from_settings`, and this fails.
// ─────────────────────────────────────────────────────────────────────────

/// Fields `default()` deliberately leaves as "unset" sentinels which
/// `from_settings` fills from the operator's config. These are the
/// documented, intentional differences — everything else must agree.
fn discovery_config_intentional_divergences() -> &'static [&'static str] {
    &[
        // GROUP C sentinels: `default()` uses empty / NaN so a config that
        // skipped `for_symbol` cannot silently backtest EURUSD/USD.
        "symbol",
        "timeframe_label",
        "evaluation_symbol",
        "evaluation_account_currency",
        "evaluation_spread_pips",
        "evaluation_commission_per_trade",
    ]
}

/// The fields on which the two production constructors are KNOWN to
/// disagree, as measured on 2026-08-04. This list is a **defect record,
/// not a specification** — every entry is a parameter whose value depends
/// on whether `config.yaml` could be read, with nothing in the resulting
/// artifact saying which branch ran.
///
/// The two that change reported NUMBERS rather than just search effort:
///   * `initial_balance` — 100 000 vs 10 000. It is the denominator of
///     every drawdown-% and PnL-% the run reports, so the same trades
///     produce different headline figures on the two branches.
///   * `higher_timeframes` — empty vs eleven. The fallback searches
///     single-timeframe while the configured path is multi-resolution.
///
/// The test below fails if this list GROWS. Shrinking it (by making the
/// two constructors agree, or by deleting `Default` and forcing the
/// fallback to fail loud) is the fix; the list is here so the debt is
/// counted rather than rediscovered.
fn discovery_config_known_default_vs_settings_divergences() -> &'static [&'static str] {
    &[
        "population",
        "generations",
        "max_indicators",
        "portfolio_size",
        "max_hours",
        "walkforward_splits",
        "cpcv_max_rows",
        "initial_balance",
        "higher_timeframes",
        // `filtering.*` — the opportunistic-candidate lane is entirely OFF
        // on the fallback branch and entirely ON on the configured one.
        "opportunistic_enabled",
        "use_opportunistic_candidates",
        "opportunistic_min_positive_months",
        "opportunistic_min_trades_per_month",
        "opportunistic_min_trade_return_pct",
        "opportunistic_max_dd",
    ]
}

/// Replace every named field's rendered VALUE with a placeholder, keeping
/// the field itself in place. Block-aware: a value that opens `[`, `{` or
/// `(` is collapsed together with all of its nested lines, so a field that
/// renders across many lines on one side and one line on the other cannot
/// desynchronise the comparison that follows.
fn redact_fields(rendered: &str, fields: &[&str]) -> String {
    let lines: Vec<&str> = rendered.lines().collect();
    let mut out: Vec<String> = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx];
        let indent = line.len() - line.trim_start().len();
        let name = line.trim().split(':').next().unwrap_or("").trim();
        if line.contains(':') && fields.contains(&name) {
            out.push(format!("{}{}: <redacted>", " ".repeat(indent), name));
            let opens = line.trim_end().ends_with('[')
                || line.trim_end().ends_with('{')
                || line.trim_end().ends_with('(');
            idx += 1;
            if opens {
                // Consume until the closer sitting at the field's own indent.
                while idx < lines.len() {
                    let cur = lines[idx];
                    let cur_indent = cur.len() - cur.trim_start().len();
                    idx += 1;
                    if cur_indent == indent {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(line.trim_end().to_string());
        idx += 1;
    }
    out.join("\n")
}

#[test]
fn discovery_config_default_vs_from_settings_divergence_does_not_grow() {
    // Apples to apples: `from_settings` ENDS with `.apply_mode_overrides()`,
    // so the bare `default()` gets exactly one application too. Comparing
    // raw `default()` against `from_settings` would compare zero
    // applications against one and report a difference that is not drift.
    let settings = neoethos_core::Settings::default();

    let mut redacted: Vec<&str> = Vec::new();
    redacted.extend_from_slice(discovery_config_intentional_divergences());
    redacted.extend_from_slice(discovery_config_known_default_vs_settings_divergences());

    let from_defaults = redact_fields(
        &format!("{:#?}", DiscoveryConfig::from_settings(&settings)),
        &redacted,
    );
    let bare_default = redact_fields(
        &format!("{:#?}", DiscoveryConfig::default().apply_mode_overrides()),
        &redacted,
    );

    assert_eq!(
        bare_default, from_defaults,
        "A NEW field diverges between DiscoveryConfig::default() and \
         DiscoveryConfig::from_settings(&Settings::default()).\n\
         \n\
         Both are PRODUCTION constructors. `engines_control` falls back to `default()` \
         whenever config.yaml fails to load, so a discovery run searches with different \
         parameters depending on whether the file could be read — and the artifact does not \
         record which branch ran. Either wire the new field into `from_settings`, or add it \
         to `discovery_config_known_default_vs_settings_divergences` with a reason."
    );
}

/// The redaction list must stay honest: every field named in it has to
/// ACTUALLY diverge. A stale entry would silently widen the hole the test
/// above is guarding.
#[test]
fn every_known_divergence_is_still_a_real_divergence() {
    let settings = neoethos_core::Settings::default();
    let from_defaults = format!("{:#?}", DiscoveryConfig::from_settings(&settings));
    let bare_default = format!("{:#?}", DiscoveryConfig::default().apply_mode_overrides());

    for field in discovery_config_known_default_vs_settings_divergences() {
        let a = redact_fields(&bare_default, &[field]);
        let b = redact_fields(&from_defaults, &[field]);
        // Redacting a field that genuinely differs must remove a difference;
        // if the renderings were already equal on it, the entry is stale.
        assert_ne!(
            (bare_default.clone(), from_defaults.clone()),
            (a, b),
            "`{field}` is listed as a known divergence but the two constructors agree on it \
             — remove it from discovery_config_known_default_vs_settings_divergences"
        );
    }
}

/// `apply_mode_overrides` MULTIPLIES `min_trades_per_month` by a
/// per-timeframe scale factor. Multiplication is not idempotent, and
/// `DiscoveryConfig::from_settings` already ends with
/// `.apply_mode_overrides()` — so every caller that applies it again
/// squares the scale factor and searches with a floor several times
/// looser than the one the code's own comment documents
/// ("H4: 0.20× (15 → 3/month)").
///
/// The counts differ per entry point, traced 2026-08-04:
///
/// * **UI Discovery — 3 applications.**
///   `engines_control::start_discovery` builds the config with
///   `DiscoveryConfig::from_settings(settings)` (1st, inside
///   `from_settings`), applies `config = config.apply_mode_overrides()`
///   before assembling the request (2nd), and the resulting
///   `DiscoveryRequest.config` reaches
///   `app_services::discovery`'s
///   `search_request.config.clone().apply_mode_overrides()` (3rd).
/// * **CLI — 2 applications.** `from_settings` (1st) then the
///   `DiscoveryConfig { .., ..defaults.clone() }.apply_mode_overrides()`
///   in `neoethos-cli` (2nd).
/// * **The code comment describes 1.**
///
/// On H4 with the operator's `prop_search_val_min_trades_per_month: 15`
/// that is 3.0 documented, 0.6 on the CLI, 0.5 (the `.max(0.5)` clamp)
/// on the UI — three answers to one knob, none of them announced.
/// Intra-day timeframes have scale 1.0 and are unaffected; see
/// `intraday_timeframes_are_immune_to_the_repeated_mode_override`.
///
/// This test states the arithmetic. It does not assert which call count
/// is correct — that is the operator's call — it asserts that the count
/// CHANGES THE ANSWER, which is what makes "how many times did this run"
/// a silent correctness question instead of a no-op.
#[test]
fn apply_mode_overrides_is_not_idempotent_for_the_timeframe_scaled_floor() {
    // The operator's own config.yaml sets
    // `models.prop_search_val_min_trades_per_month: 15`.
    let mut settings = neoethos_core::Settings::default();
    settings.models.prop_search_val_min_trades_per_month = 15;
    settings.models.discovery_mode = "prop_firm".to_string();
    settings.system.trading_mode = "prop_firm".to_string();

    // H4: the documented factor is 0.20 → 15 becomes 3 trades/month.
    let mut once = DiscoveryConfig::from_settings(&settings);
    once.timeframe_label = "H4".to_string();
    let once = once.apply_mode_overrides();
    let twice = once.clone().apply_mode_overrides();
    let thrice = twice.clone().apply_mode_overrides();

    assert_eq!(
        once.filtering.min_trades_per_month, 3.0,
        "one application must reproduce the documented H4 factor (15 × 0.20)"
    );
    assert!(
        (twice.filtering.min_trades_per_month - 0.6).abs() < 1e-9,
        "a second application squares the factor: got {}",
        twice.filtering.min_trades_per_month
    );
    assert!(
        (thrice.filtering.min_trades_per_month - 0.5).abs() < 1e-9,
        "a third cubes it and lands on the .max(0.5) clamp: got {}",
        thrice.filtering.min_trades_per_month
    );
    assert_ne!(
        once.filtering.min_trades_per_month, twice.filtering.min_trades_per_month,
        "if this ever becomes equal the hazard is gone and this test can go"
    );
}

/// The intra-day timeframes the operator actually runs are UNAFFECTED,
/// because their scale factor is exactly 1.0 and the block is guarded by
/// `scale < 1.0`. Pinning this keeps the blast radius of the hazard above
/// honest and stops it being over-claimed.
#[test]
fn intraday_timeframes_are_immune_to_the_repeated_mode_override() {
    let mut settings = neoethos_core::Settings::default();
    settings.models.prop_search_val_min_trades_per_month = 15;
    settings.models.discovery_mode = "prop_firm".to_string();
    settings.system.trading_mode = "prop_firm".to_string();

    for tf in ["M1", "M3", "M5", "M15"] {
        let mut cfg = DiscoveryConfig::from_settings(&settings);
        cfg.timeframe_label = tf.to_string();
        let once = cfg.apply_mode_overrides();
        let twice = once.clone().apply_mode_overrides();
        assert_eq!(
            once.filtering.min_trades_per_month, twice.filtering.min_trades_per_month,
            "{tf} has scale 1.0, so repeated application must be a no-op"
        );
    }
}

#[test]
fn discovery_ledger_defaults_are_not_a_hand_copy_that_can_drift() {
    // `DiscoveryConfig::default()` writes these three literals under the
    // comment "Search-memory ledger defaults mirror DiscoveryLedgerConfig::
    // default". Make the mirror executable.
    let cfg = DiscoveryConfig::default();
    let ledger = neoethos_core::config::DiscoveryLedgerConfig::default();
    assert_eq!(cfg.discovery_ledger_enabled, ledger.enabled);
    assert_eq!(cfg.discovery_ledger_cache_dir, ledger.cache_dir);
    assert_eq!(cfg.discovery_ledger_archive_top_n, ledger.archive_top_n);
}

#[test]
fn walkforward_export_defaults_are_not_a_hand_copy_that_can_drift() {
    // Same for the two the comment claims "match ModelsConfig::default".
    let cfg = DiscoveryConfig::default();
    let models = neoethos_core::config::ModelsConfig::default();
    assert_eq!(
        cfg.require_walkforward_for_export,
        models.require_walkforward_for_export
    );
    assert_eq!(cfg.prop_firm_min_pass_rate, models.prop_firm_min_pass_rate);
}

// ═══════════════════════════════════════════════════════════════════════════
// SLICE 5 (2026-08-08): the env-knob census — "can a run name its own
// arithmetic?"
//
// Scans every `.rs` file in this crate for env-var names, then requires each
// discovered name to be CLASSIFIED: either it is recorded in the serialized
// `DiscoveryRunProfile` (with a JSON pointer this test VERIFIES resolves), or
// it is explicitly declared diagnostic-only with a written justification.
// A new knob that skips the profile fails this test with instructions.
// NEOETHOS_GPU_F64 (once chose the GPU kernel precision without authority) is
// the proven failure mode this ratchet exists to prevent. It is now retired:
// CubeCL search arithmetic is unconditionally f64.
// ═══════════════════════════════════════════════════════════════════════════

/// How a discovered env knob is accounted for.
enum KnobClass {
    /// The knob's resolved value (or raw ambient value, for GPU env
    /// overrides whose resolvers are cfg-gated) appears at this JSON
    /// pointer in the serialized `DiscoveryRunProfile`.
    Profile(&'static str),
    /// The knob cannot change what the search selects — logging/timing only.
    /// The string is the justification, kept next to the exemption (read by
    /// humans reviewing the exemption, not by the assertions).
    DiagnosticOnly(#[allow(dead_code)] &'static str),
    // DELETED 2026-08-10: a third variant, `Retired(&str)`. Its doc claimed
    // "the assertion below requires every name classified here to be present in
    // RETIRED_ENV_VARS or RETIRED_SEARCH_ENV_VARS" — and no such assertion was
    // ever written, nor was the variant ever constructed. It was an exemption
    // route with an imaginary guard, i.e. the exact shape this census exists to
    // catch, sitting inside the census. A retired knob whose config successor
    // is recorded takes a `Profile` row (see NEOETHOS_FEATURE_CUBE_MODE); one
    // that truly decides nothing takes `DiagnosticOnly` with its justification.
}

fn collect_env_knob_names_in_crate_sources() -> std::collections::BTreeSet<String> {
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let entries = std::fs::read_dir(dir).expect("crate src dir must be readable");
        for entry in entries {
            let path = entry.expect("dir entry must be readable").path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }
    // Tokens that do not carry the NEOETHOS_ prefix but are real env knobs
    // read by this crate. Extend when a new foreign-prefix knob appears.
    const FOREIGN_PREFIX_KNOBS: [&str; 2] = ["RAYON_NUM_THREADS", "FOREX_TRAIN_PRECISION"];

    let src_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    walk(&src_root, &mut files);
    assert!(
        files.len() > 20,
        "source walk found only {} files — the census is scanning the wrong directory",
        files.len()
    );

    let mut names = std::collections::BTreeSet::new();
    // Built via concat so the needle itself does not end up in the census
    // (it would register as a stray prefix fragment otherwise).
    let needle = concat!("NEO", "ETHOS_");
    for file in files {
        let text = std::fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("census cannot read {}: {e}", file.display()));
        for (start, _) in text.match_indices(needle) {
            let tail = &text[start..];
            let token: String = tail
                .chars()
                .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
                .collect();
            // Fragments like `NEOETHOS_BOT_` (doc-comment prefixes) end with
            // an underscore and are not knob names.
            if !token.ends_with('_') {
                names.insert(token);
            }
        }
        for foreign in FOREIGN_PREFIX_KNOBS {
            if text.contains(foreign) {
                names.insert(foreign.to_string());
            }
        }
    }
    names
}

#[test]
fn every_env_knob_is_classified_and_recorded_in_the_run_profile() {
    use KnobClass::{DiagnosticOnly, Profile};

    // The complete classification. ORDER: alphabetical within each group.
    // To add a knob: give it a profile field (preferred) and point at it, or
    // justify why it cannot change selection.
    let table: &[(&str, KnobClass)] = &[
        // ── GA selection knobs (genetic::runtime_overrides) ──
        (
            "NEOETHOS_BOT_DISABLE_SMC_GATE",
            Profile("/execution/genetic_search/smc_gate/disable_gate"),
        ),
        (
            "NEOETHOS_BOT_NOVELTY_WEIGHT",
            Profile("/execution/genetic_search/novelty_weight"),
        ),
        (
            "NEOETHOS_BOT_PROP_ARCHIVE_CAP",
            Profile("/execution/genetic_search/archive_cap_override"),
        ),
        (
            "NEOETHOS_BOT_PROP_ARCHIVE_MIN_NET",
            Profile("/execution/genetic_search/archive_scoring/min_net"),
        ),
        (
            "NEOETHOS_BOT_PROP_ARCHIVE_MIN_PF",
            Profile("/execution/genetic_search/archive_scoring/min_pf"),
        ),
        (
            "NEOETHOS_BOT_PROP_ARCHIVE_MIN_SHARPE",
            Profile("/execution/genetic_search/archive_scoring/min_sharpe"),
        ),
        (
            "NEOETHOS_BOT_PROP_ARCHIVE_MODE",
            Profile("/execution/genetic_search/archive_scoring/mode"),
        ),
        (
            "NEOETHOS_BOT_PROP_CONVERGENCE_GENS",
            Profile("/execution/genetic_search/convergence_patience"),
        ),
        (
            "NEOETHOS_BOT_PROP_CONVERGENCE_MIN_ELAPSED_FRAC",
            Profile("/execution/genetic_search/convergence_min_elapsed_fraction"),
        ),
        (
            "NEOETHOS_BOT_PROP_ELITE_FRACTION",
            Profile("/execution/genetic_search/selection/survivor_fraction"),
        ),
        (
            "NEOETHOS_BOT_PROP_MIN_IMPROVEMENT",
            Profile("/execution/genetic_search/min_improvement"),
        ),
        (
            "NEOETHOS_BOT_PROP_PARENT_SELECTION",
            Profile("/execution/genetic_search/selection/parent"),
        ),
        (
            "NEOETHOS_BOT_PROP_RANDOM_IMMIGRANTS",
            Profile("/execution/genetic_search/selection/immigrant_ratio"),
        ),
        (
            "NEOETHOS_BOT_PROP_SEEN_RETRY",
            Profile("/execution/genetic_search/seen_retry_attempts"),
        ),
        (
            "NEOETHOS_BOT_PROP_SELECTION_TEMPERATURE",
            Profile("/execution/genetic_search/selection/temperature"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_GATE_CURVE",
            Profile("/execution/genetic_search/smc_gate/curve"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_GATE_END",
            Profile("/execution/genetic_search/smc_gate/end"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_GATE_STAGNATION_STEP",
            Profile("/execution/genetic_search/smc_gate/stagnation_step"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_GATE_START",
            Profile("/execution/genetic_search/smc_gate/start"),
        ),
        (
            "NEOETHOS_BOT_PROP_STAGNATION_GENS",
            Profile("/execution/genetic_search/stagnation_patience"),
        ),
        (
            "NEOETHOS_BOT_PROP_SURVIVOR_FRACTION",
            Profile("/execution/genetic_search/selection/survivor_fraction"),
        ),
        (
            "NEOETHOS_BOT_PROP_SURVIVOR_SELECTION",
            Profile("/execution/genetic_search/selection/survivor"),
        ),
        (
            "NEOETHOS_BOT_PROP_TOURNAMENT_SIZE",
            Profile("/execution/genetic_search/tournament_size_override"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_SEED",
            Profile("/execution/genetic_search/seed"),
        ),
        // ── Evaluation cost profile + SMC weights ──
        (
            "NEOETHOS_BOT_PROP_ACCOUNT_CURRENCY",
            Profile("/execution/strategy_eval/cost_profile/account_currency"),
        ),
        (
            "NEOETHOS_BOT_PROP_COMMISSION",
            Profile("/execution/strategy_eval/cost_profile/commission_per_trade"),
        ),
        (
            "NEOETHOS_BOT_PROP_PIP_VALUE",
            Profile("/execution/strategy_eval/cost_profile/pip_value"),
        ),
        (
            "NEOETHOS_BOT_PROP_PIP_VALUE_PER_LOT",
            Profile("/execution/strategy_eval/cost_profile/pip_value_per_lot"),
        ),
        (
            "NEOETHOS_BOT_PROP_QUOTE_TO_ACCOUNT_RATE",
            Profile("/execution/strategy_eval/cost_profile/quote_to_account_rate"),
        ),
        (
            "NEOETHOS_BOT_PROP_SPREAD_PIPS",
            Profile("/execution/strategy_eval/cost_profile/spread_pips"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_GATE",
            Profile("/execution/strategy_eval/smc_weights/gate_threshold"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_BOS",
            Profile("/execution/strategy_eval/smc_weights/w_bos"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_CHOCH",
            Profile("/execution/strategy_eval/smc_weights/w_choch"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_DISPLACEMENT",
            Profile("/execution/strategy_eval/smc_weights/w_displacement"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_EQH",
            Profile("/execution/strategy_eval/smc_weights/w_eqh"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_EQL",
            Profile("/execution/strategy_eval/smc_weights/w_eql"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_FVG",
            Profile("/execution/strategy_eval/smc_weights/w_fvg"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_INDUCEMENT",
            Profile("/execution/strategy_eval/smc_weights/w_inducement"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_LIQ",
            Profile("/execution/strategy_eval/smc_weights/w_liq"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_MTF",
            Profile("/execution/strategy_eval/smc_weights/w_mtf"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_OB",
            Profile("/execution/strategy_eval/smc_weights/w_ob"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_W_PREMIUM",
            Profile("/execution/strategy_eval/smc_weights/w_premium"),
        ),
        (
            "NEOETHOS_BOT_PROP_SYMBOL",
            Profile("/execution/strategy_eval/cost_profile/symbol"),
        ),
        (
            "NEOETHOS_BOT_REJECT_PIP_FALLBACK",
            Profile("/execution/strategy_eval/cost_profile/reject_pip_fallback"),
        ),
        // ── Backtest arithmetic + threads ──
        (
            "NEOETHOS_BOT_BACKTEST_INITIAL_EQUITY",
            Profile("/execution/backtest/initial_equity"),
        ),
        (
            "NEOETHOS_BOT_BACKTEST_MAX_MONTH_BUCKETS",
            Profile("/execution/backtest/month_capacity"),
        ),
        (
            "NEOETHOS_BOT_RUST_THREADS",
            Profile("/execution/backtest/rayon_threads"),
        ),
        (
            "RAYON_NUM_THREADS",
            Profile("/execution/backtest/rayon_threads"),
        ),
        // ── Quality screen ──
        (
            "NEOETHOS_BOT_PROP_MIN_TRADES_PER_MONTH",
            Profile("/execution/quality/min_trades_per_month"),
        ),
        (
            "NEOETHOS_BOT_TRADING_DAYS_PER_MONTH",
            Profile("/execution/quality/trading_days_per_month"),
        ),
        // ── Seen-signature memory (CROSS-RUN state) ──
        (
            "NEOETHOS_BOT_PROP_SEEN_FILE",
            Profile("/execution/seen_memory/file_path"),
        ),
        (
            "NEOETHOS_BOT_PROP_SEEN_FLUSH_EVERY",
            Profile("/execution/seen_memory/flush_every"),
        ),
        (
            "NEOETHOS_BOT_PROP_SEEN_LOAD_MAX",
            Profile("/execution/seen_memory/load_max"),
        ),
        (
            "NEOETHOS_BOT_PROP_SEEN_MAX_ENTRIES",
            Profile("/execution/seen_memory/max_entries"),
        ),
        // ── SMC gene-injection probabilities ──
        // ENABLE_P is the umbrella default for every p_* field and
        // FORCE_ENABLED=false zeroes force_ratio+min_flags; the profile
        // records the RESOLVED per-field values, so both umbrellas are
        // covered by the fields they feed.
        (
            "NEOETHOS_BOT_PROP_SMC_ENABLE_P",
            Profile("/execution/smc_search/p_ob"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_FORCE_ENABLED",
            Profile("/execution/smc_search/force_ratio"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_FORCE_RATIO",
            Profile("/execution/smc_search/force_ratio"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_MIN_FLAGS",
            Profile("/execution/smc_search/min_flags"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_BOS",
            Profile("/execution/smc_search/p_bos"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_CHOCH",
            Profile("/execution/smc_search/p_choch"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_DISPLACEMENT",
            Profile("/execution/smc_search/p_displacement"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_EQH",
            Profile("/execution/smc_search/p_eqh"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_EQL",
            Profile("/execution/smc_search/p_eql"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_FVG",
            Profile("/execution/smc_search/p_fvg"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_INDUCEMENT",
            Profile("/execution/smc_search/p_inducement"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_LIQ",
            Profile("/execution/smc_search/p_liq"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_MTF",
            Profile("/execution/smc_search/p_mtf"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_OB",
            Profile("/execution/smc_search/p_ob"),
        ),
        (
            "NEOETHOS_BOT_PROP_SMC_P_PREMIUM",
            Profile("/execution/smc_search/p_premium"),
        ),
        // ── Adaptive stops ──
        (
            "NEOETHOS_ADAPTIVE_STOPS",
            Profile("/execution/adaptive_stops_enabled"),
        ),
        (
            "NEOETHOS_ADAPTIVE_STOP_RR",
            Profile("/execution/adaptive_stops_rr"),
        ),
        // ── Feature cube (neoethos-data) ──
        // The RESOLVED value of `models.data_runtime.feature_cube_mode`, which
        // replaced the env var. Recorded, not exempted: the RAM and disk
        // assemblies are bit-identical BY TEST, not by construction, so the
        // artifact must say which one built the cube a run searched over.
        (
            "NEOETHOS_FEATURE_CUBE_MODE",
            Profile("/execution/feature_cube_mode"),
        ),
        // ── GPU lane ──
        (
            "NEOETHOS_BOT_SEARCH_BACKTEST_CUDA_KERNEL",
            Profile("/execution/gpu/cuda_backtest_kernel_enabled"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_BACKTEST_KERNEL_UNITS",
            Profile("/execution/gpu/cuda_backtest_kernel_units"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_EVAL_CUDA_DEVICE",
            Profile("/execution/gpu/cuda_device_id"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_EVAL_CUDA_DEVICES",
            Profile("/execution/gpu/multi_cuda_devices_env"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_EVAL_CUDA_KERNEL",
            Profile("/execution/gpu/cuda_eval_kernel_enabled"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_EVAL_KERNEL_UNITS",
            Profile("/execution/gpu/cuda_eval_kernel_units"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_EVAL_PRECISION",
            Profile("/execution/gpu/cuda_precision"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_GPU_BUFFER_MB",
            Profile("/execution/gpu/gpu_buffer_mb_env"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_HOST_BUDGET_MB",
            Profile("/execution/gpu/host_budget_mb_env"),
        ),
        (
            "NEOETHOS_BOT_SEARCH_VRAM_BUDGET_MB",
            Profile("/execution/gpu/vram_budget_mb_env"),
        ),
        (
            "NEOETHOS_BOT_TRAIN_PRECISION",
            Profile("/execution/gpu/cuda_precision"),
        ),
        (
            "FOREX_TRAIN_PRECISION",
            Profile("/execution/gpu/cuda_precision"),
        ),
        (
            "NEOETHOS_GPU_F64",
            DiagnosticOnly("retired and ignored; CubeCL search arithmetic is unconditionally f64"),
        ),
        (
            "NEOETHOS_GPU_FUSED_EVAL",
            Profile("/execution/gpu/fused_eval_decision"),
        ),
        (
            "NEOETHOS_REQUIRE_GPU",
            Profile("/execution/gpu/require_gpu_env"),
        ),
        (
            "NEOETHOS_RUN_CUDA_SEARCH_TESTS",
            DiagnosticOnly(
                "compiled only into real-device test gates; it cannot alter a production search",
            ),
        ),
        // These readers live inside cfg(test) modules, never production Search.
        (
            "NEOETHOS_TEST_RECORDED_POLICY_CHILD",
            DiagnosticOnly("cfg(test) marker for an isolated recorded-policy replay subprocess"),
        ),
        (
            "NEOETHOS_TEST_RESEARCH_SCOPE_ONCE_CHILD",
            DiagnosticOnly("cfg(test) marker for an isolated research-scope validation subprocess"),
        ),
        (
            "NEOETHOS_TEST_RESEARCH_SCOPE_RECEIPT_FILE",
            DiagnosticOnly(
                "cfg(test) input path for the explicitly ignored receipt lookup benchmark",
            ),
        ),
        (
            "NEOETHOS_TEST_WALKFORWARD_PRE_CANCEL_CHILD",
            DiagnosticOnly("cfg(test) marker for an isolated walkforward cancellation subprocess"),
        ),
        (
            "NEOETHOS_TEST_FIXED_INTRADAY_CHILD",
            DiagnosticOnly(
                "cfg(test) recursion marker for fixed-target generation consumer subprocess; absent from production code",
            ),
        ),
        (
            "NEOETHOS_BOT_SEARCH_VRAM_LOG",
            DiagnosticOnly(
                "emits VRAM telemetry lines only; never touches a kernel input, \
                 launch dimension, or fallback decision",
            ),
        ),
        (
            "NEOETHOS_GPU_TIMING",
            DiagnosticOnly(
                "accumulates per-phase Durations into a thread-local and logs them; \
                 the gpu_timing module runs the wrapped work byte-identically when off \
                 and never touches kernel inputs when on",
            ),
        ),
        // ── Discovery config knobs (legacy env names; config-driven now, the
        //    profile records the RESOLVED config value) ──
        (
            "NEOETHOS_BOT_DISCOVERY_MIN_TRADES_PER_DAY",
            Profile("/min_trades_per_day"),
        ),
        ("NEOETHOS_BOT_DISCOVERY_MODE", Profile("/mode")),
        ("NEOETHOS_BOT_DISCOVERY_PERMISSIVE", Profile("/mode")),
        (
            "NEOETHOS_BOT_DISCOVERY_PROP_FIRM_GATE",
            Profile("/prop_firm_gate_params"),
        ),
        (
            "NEOETHOS_BOT_FUNNEL_STAGE1_PCT",
            Profile("/funnel_stage1_pct"),
        ),
        (
            "NEOETHOS_BOT_FUNNEL_STAGE1_WINDOW",
            Profile("/stage1_window"),
        ),
        (
            "NEOETHOS_BOT_MIN_HISTORY_YEARS",
            Profile("/min_history_years"),
        ),
        (
            "NEOETHOS_BOT_PREFILTER_INSAMPLE",
            Profile("/prefilter_insample_frac"),
        ),
        (
            "NEOETHOS_BOT_PREFILTER_MIN_PER_TF",
            Profile("/prefilter_min_per_timeframe"),
        ),
        ("NEOETHOS_BOT_PREFILTER_TOP_K", Profile("/prefilter_top_k")),
        (
            "NEOETHOS_BOT_PROP_ADAPTIVE_THRESHOLDS",
            Profile("/adaptive_thresholds"),
        ),
    ];

    // 1. The profile the classification is checked against: default config +
    //    empty result. Field EXISTENCE is what is asserted (a null value
    //    resolves fine), so the fixture's emptiness does not weaken the test.
    let empty_result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: Vec::new(),
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: Vec::new(),
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,
        effective_smc_gate_threshold: f64::NAN,
    };
    let profile = build_discovery_profile(&DiscoveryConfig::default(), &empty_result);
    let json = serde_json::to_value(&profile).expect("run profile must serialize");

    // 2. Every classified-as-recorded knob must actually resolve in the JSON.
    for (name, class) in table {
        if let KnobClass::Profile(pointer) = class {
            assert!(
                json.pointer(pointer).is_some(),
                "census table maps env knob {name} to profile pointer {pointer}, \
                 but the serialized DiscoveryRunProfile has no such field — \
                 the table is lying; fix the pointer or add the field"
            );
        }
    }

    // 3. Every env name in the sources must be classified…
    let discovered = collect_env_knob_names_in_crate_sources();
    let classified: std::collections::BTreeSet<&str> =
        table.iter().map(|(name, _)| *name).collect();
    let unclassified: Vec<&String> = discovered
        .iter()
        .filter(|name| !classified.contains(name.as_str()))
        .collect();
    assert!(
        unclassified.is_empty(),
        "New env knob(s) found in neoethos-search sources that are NOT \
         accounted for in the discovery run profile: {unclassified:?}.\n\
         A knob that can change what the search selects but is absent from \
         the profile makes runs unreproducible-by-inspection (the \
         NEOETHOS_GPU_F64 failure mode). Fix: capture the knob's RESOLVED \
         value in ExecutionEnvironmentProfile (crates/neoethos-search/src/\
         execution_profile.rs) or the DiscoveryRunProfile, then add a \
         (name, Profile(\"/json/pointer\")) row to the census table in this \
         test. Only if the knob provably cannot alter selection (pure \
         logging), add a DiagnosticOnly row with the justification."
    );

    // 4. …and every classified name must still exist in the sources, so the
    //    table cannot accrete stale rows that hide future collisions.
    let stale: Vec<&&str> = classified
        .iter()
        .filter(|name| !discovered.contains(**name))
        .collect();
    assert!(
        stale.is_empty(),
        "census table rows with no matching source occurrence (knob was \
         removed or renamed — delete or update the row): {stale:?}"
    );
}

#[test]
fn identical_configs_produce_identical_profile_json_apart_from_ambient_state() {
    // The serialized profile itself must be deterministic for a fixed config
    // + environment — otherwise diffing two run profiles (the whole point of
    // slice 5) reports phantom differences. This guards, e.g., HashMap
    // iteration order leaking into the JSON (max_rows_by_timeframe is a
    // BTreeMap in the profile for exactly this reason).
    let mut config = DiscoveryConfig::default();
    config.max_rows_by_timeframe.extend([
        ("M1".to_string(), 100),
        ("M5".to_string(), 200),
        ("H1".to_string(), 50),
    ]);
    let result = DiscoveryResult {
        search_input_receipt: sample_search_input_receipt(),
        selection_scope: sample_discovery_selection_scope(),
        calibration_scope: None,
        holdout_scope: None,
        search_config_hash: "fnv64:0123456789abcdef".to_string(),
        cost_band_by_strategy: Vec::new(),
        cost_band_census: CostBandCensus::default(),
        portfolio: Vec::new(),
        candidates: Vec::new(),
        quality_metrics: Vec::new(),
        logged_trades: Vec::new(),
        effective_feature_names: Vec::new(),
        validation_gates: DiscoveryValidationGates::pending(),
        canonical_backtest_artifacts: Vec::new(),
        walkforward_validation_artifacts: Vec::new(),
        forward_test_validation_artifacts: Vec::new(),
        prop_firm_validation_artifacts: Vec::new(),
        funnel_profile: None,
        effective_smc_gate_threshold: f64::NAN,
    };
    let mut a = build_discovery_profile(&config, &result);
    let mut b = build_discovery_profile(&config, &result);
    // Engine observations are intentionally process-global ambient telemetry
    // and other parallel tests may add a bit between these two snapshots. The
    // dedicated engine-profile test below verifies that field. Remove only
    // that documented ambient input before checking deterministic encoding.
    a.population_eval_engines.clear();
    b.population_eval_engines.clear();
    let a = serde_json::to_string(&a).expect("profile must serialize");
    let b = serde_json::to_string(&b).expect("profile must serialize");
    assert_eq!(
        a, b,
        "two profile builds from the same config+environment serialized \
         differently — the profile artifact itself is non-deterministic"
    );
}

// ───────────────────────────────────────────────────────────────────────────
// MEASUREMENT SLICE (2026-08-09): the eight named base-quality criteria.
//
// `rejected_base_quality` was ONE counter standing in for at least eight
// independent gates, so a run could report "174 screened, 0 survived" with
// nobody able to say which condition did it — and the answer, in that run, was
// a single one: the payoff floor. These tests pin the attribution: every
// criterion is reachable, and the split does not change which candidates
// survive.
// ───────────────────────────────────────────────────────────────────────────

/// Metrics that clear every base-quality criterion under `strict_only_filters`.
fn base_quality_passing_metrics() -> StrategyMetrics {
    let mut m = crate::quality::empty_metrics("gene_ok");
    m.max_drawdown_pct = 0.10;
    m.win_rate = 0.55;
    m.payoff_ratio = 2.5;
    m.in_market_pct = 0.10;
    m.positive_months = 12;
    m.trades_per_month = 20.0;
    m.avg_monthly_return_pct = 0.10;
    m.avg_win_pct = 0.02; // → avg_trade_return_pct 2.0
    // The net-expectancy criterion is UNCONDITIONAL — `TargetProfile::default()`
    // means "must be strictly positive", not "no preference". A fixture that
    // left this at 0.0 described a candidate that does not make money, which is
    // no longer a passing candidate on any lane. Added when the objective moved
    // from a payoff floor to cost-charged net expectancy per trade.
    m.profit_per_trade = 4.0;
    m.net_expectancy_stderr = 1.0;
    m.net_expectancy_t_stat = 4.0;
    m
}

/// Strict floors the metrics above clear, with the opportunistic lane BOTH
/// switched off AND floored so high it could not rescue anything even if it
/// were open. That isolates the strict criteria for attribution.
fn strict_only_filters() -> FilteringConfig {
    FilteringConfig {
        min_positive_months: 3,
        min_trades_per_month: 5.0,
        min_monthly_return_pct: 0.01,
        opportunistic_enabled: false,
        use_opportunistic_candidates: false,
        opportunistic_min_positive_months: 3,
        opportunistic_min_trades_per_month: 5.0,
        opportunistic_min_trade_return_pct: 5.0,
        opportunistic_max_dd: 0.50,
        ..FilteringConfig::default()
    }
}

#[test]
fn base_quality_attribution_names_each_of_the_ten_criteria() {
    let filters = strict_only_filters();
    let no_profile = TargetProfile::default();

    // Baseline: passes, on the strict lane (not the opportunistic one).
    assert_eq!(
        classify_base_quality(&base_quality_passing_metrics(), &no_profile, &filters),
        Ok(false)
    );

    // 1. Total loss beats everything else, including a profile it satisfies.
    let mut wiped = base_quality_passing_metrics();
    wiped.max_drawdown_pct = 1.0;
    assert_eq!(
        classify_base_quality(&wiped, &no_profile, &filters),
        Err(BaseQualityReject::AccountWiped)
    );

    // 2/3/4/5/6. The five TargetProfile criteria, each on its own.
    //
    // The classifier DELEGATES to `TargetProfile::evaluate` rather than
    // restating its criteria, so these cases also pin that the delegation is
    // complete: a criterion added to the profile and not mapped here is a
    // non-exhaustive-match compile error, not a silent hole in the census.
    let profile = TargetProfile {
        min_net_expectancy_per_trade: 0.0,
        min_expectancy_t_stat: 0.0,
        // 0.50, BELOW the fixture's 0.55. It was 0.60, which the fixture fails,
        // so every case after the win-rate one short-circuited on win rate and
        // the payoff/in-market criteria were never actually exercised. Each
        // criterion here must be reachable with only its own field perturbed.
        min_win_rate: 0.50,
        min_payoff_ratio: 2.0,
        max_in_market: 0.20,
    };

    // THE primary criterion, and the only unconditional one: a money-loser is
    // refused before any shape question is asked, even under a default profile
    // that expresses no other preference. Payoff 2.53 at expectancy -4.18 pips
    // is the measured case this exists to refuse.
    let mut loses_money = base_quality_passing_metrics();
    loses_money.profit_per_trade = -4.18;
    loses_money.payoff_ratio = 2.53;
    assert_eq!(
        classify_base_quality(&loses_money, &no_profile, &filters),
        Err(BaseQualityReject::ProfileNetExpectancy)
    );

    // Positive, but inside its own sampling noise. Opt-in, and it binds when set.
    let mut noisy = base_quality_passing_metrics();
    noisy.net_expectancy_t_stat = 0.4;
    let significance_profile = TargetProfile {
        min_expectancy_t_stat: 2.0,
        ..TargetProfile::default()
    };
    assert_eq!(
        classify_base_quality(&noisy, &significance_profile, &filters),
        Err(BaseQualityReject::ProfileExpectancySignificance)
    );

    let mut low_wr = base_quality_passing_metrics();
    low_wr.win_rate = 0.40;
    assert_eq!(
        classify_base_quality(&low_wr, &profile, &filters),
        Err(BaseQualityReject::ProfileWinRate)
    );

    // The gate that decided the 0-of-174 run all by itself: a realised payoff
    // of 1.08 (the best cell measured anywhere in the real-bar grid) against a
    // configured floor of 2.0.
    let mut low_payoff = base_quality_passing_metrics();
    low_payoff.payoff_ratio = 1.08;
    assert_eq!(
        classify_base_quality(&low_payoff, &profile, &filters),
        Err(BaseQualityReject::ProfilePayoffRatio)
    );

    let mut always_in = base_quality_passing_metrics();
    always_in.in_market_pct = 0.90;
    assert_eq!(
        classify_base_quality(&always_in, &profile, &filters),
        Err(BaseQualityReject::ProfileInMarket)
    );

    // 8/9/10. The strict-quality criteria, with the opportunistic lane unable to
    // rescue any of them.
    let mut few_months = base_quality_passing_metrics();
    few_months.positive_months = 1;
    assert_eq!(
        classify_base_quality(&few_months, &no_profile, &filters),
        Err(BaseQualityReject::PositiveMonths)
    );

    let mut thin = base_quality_passing_metrics();
    thin.trades_per_month = 1.0;
    assert_eq!(
        classify_base_quality(&thin, &no_profile, &filters),
        Err(BaseQualityReject::TradesPerMonth)
    );

    let mut flat = base_quality_passing_metrics();
    flat.avg_monthly_return_pct = 0.0001;
    assert_eq!(
        classify_base_quality(&flat, &no_profile, &filters),
        Err(BaseQualityReject::MonthlyReturn)
    );
}

#[test]
fn a_candidate_killed_by_the_opportunistic_switch_is_not_reported_as_a_metric_failure() {
    // "N candidates were killed by a config switch" and "N candidates missed a
    // measurement" call for opposite decisions. The old single counter said
    // neither.
    let mut filters = strict_only_filters();
    filters.min_monthly_return_pct = 0.50; // strict lane unreachable
    filters.opportunistic_min_positive_months = 1;
    filters.opportunistic_min_trades_per_month = 1.0;
    filters.opportunistic_min_trade_return_pct = 0.0;
    filters.opportunistic_max_dd = 0.90;

    let metrics = base_quality_passing_metrics();
    let no_profile = TargetProfile::default();

    // Lane closed → attributed to the switch, not to a metric.
    assert_eq!(
        classify_base_quality(&metrics, &no_profile, &filters),
        Err(BaseQualityReject::OpportunisticLaneClosed)
    );

    // Lane open → the same candidate survives, on the opportunistic lane.
    filters.opportunistic_enabled = true;
    filters.use_opportunistic_candidates = true;
    assert_eq!(
        classify_base_quality(&metrics, &no_profile, &filters),
        Ok(true)
    );
}

#[test]
fn attribution_reproduces_the_original_pass_fail_decision_exactly() {
    // The split is INSTRUMENTATION: it must not change which candidates
    // survive. Sweep the grid and assert the classifier agrees with the
    // original `profile_ok && (strict || opportunistic)` expression on every
    // cell, and that the lane it reports matches too.
    let profile = TargetProfile {
        min_net_expectancy_per_trade: 0.0,
        min_expectancy_t_stat: 0.0,
        min_win_rate: 0.35,
        min_payoff_ratio: 1.5,
        max_in_market: 0.50,
    };
    let mut checked = 0usize;
    for lane_open in [false, true] {
        for dd in [0.05_f64, 1.0] {
            for wr in [0.20_f64, 0.60] {
                for payoff in [0.9_f64, 2.4] {
                    for in_market in [0.10_f64, 0.80] {
                        for months in [0_usize, 12] {
                            for tpm in [0.5_f64, 20.0] {
                                for ret in [0.0001_f64, 0.10] {
                                    let mut m = base_quality_passing_metrics();
                                    m.max_drawdown_pct = dd;
                                    m.win_rate = wr;
                                    m.payoff_ratio = payoff;
                                    m.in_market_pct = in_market;
                                    m.positive_months = months;
                                    m.trades_per_month = tpm;
                                    m.avg_monthly_return_pct = ret;

                                    let mut f = strict_only_filters();
                                    f.opportunistic_enabled = lane_open;
                                    f.use_opportunistic_candidates = lane_open;
                                    f.opportunistic_min_positive_months = 1;
                                    f.opportunistic_min_trades_per_month = 1.0;
                                    f.opportunistic_min_trade_return_pct = 0.0;
                                    f.opportunistic_max_dd = 0.90;

                                    let profile_ok = profile.accepts(&m);
                                    let strict = profile_ok && passes_strict_quality(&m, &f);
                                    let opportunistic = profile_ok
                                        && !strict
                                        && passes_opportunistic_quality(&m, &f);
                                    let legacy_survives = strict || opportunistic;

                                    let verdict = classify_base_quality(&m, &profile, &f);
                                    assert_eq!(
                                        verdict.is_ok(),
                                        legacy_survives,
                                        "attribution changed the survival decision at \
                                         dd={dd} wr={wr} payoff={payoff} in_market={in_market} \
                                         months={months} tpm={tpm} ret={ret} open={lane_open}"
                                    );
                                    if let Ok(lane) = verdict {
                                        assert_eq!(lane, opportunistic);
                                    }
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(checked, 256);
}

#[test]
fn the_funnel_keeps_every_reject_reason_the_quality_screen_records() {
    // The quality screen records six gate-level reasons plus the eight named
    // base-quality criteria — fourteen. A 10-entry cap would have silently
    // dropped four, and the dropped ones would be the smallest counts, i.e.
    // exactly the rare causes a funnel exists to surface.
    let mut funnel = crate::funnel_profile::FunnelProfile::new("EURUSD", "M5");
    funnel.record_stage("passed_quality", 100, 0);
    for i in 0..14 {
        funnel.add_reject_reason("passed_quality", format!("reason_{i}"), i + 1);
    }
    let stage = funnel
        .stages
        .iter()
        .find(|s| s.name == "passed_quality")
        .expect("passed_quality stage");
    assert_eq!(
        stage.top_reasons.len(),
        14,
        "the funnel truncated reject reasons — a silent drop on a diagnostics path"
    );
    assert!(crate::funnel_profile::MAX_REJECT_REASONS_PER_STAGE >= 14);
}

/// THE PER-MONTH ARCHIVE (operator 2026-10-25): every research.json quality
/// entry must carry the completed-month fractional return vector the canonical
/// CPU ledger already computes for B9 (its monthly_returns_out: one fraction
/// per completed month = month P&L over month-start equity). Synthetic daily
/// series spanning two COMPLETE months plus one bar of a third (the first bar
/// of the third month is what finalizes the second inside the ledger). One
/// fixed-1-lot long per month, each taking +10 pips: month 1 nets +100 on 1000
/// start equity and month 2 nets +100 on 1100 carried equity, so the archived
/// vector must read exactly [0.10, 100/1100]. RED-first: this test does not
/// compile until StrategyMetrics::monthly_returns exists and the
/// confidence-ledger evaluator accepts the monthly out-parameter.
#[test]
fn quality_metrics_payload_archives_the_two_month_fractional_return_vector() {
    let day_ms = 86_400_000i64;
    let bars_per_month = [20usize, 20usize, 1usize];
    let mut timestamps = Vec::new();
    let mut months = Vec::new();
    let mut days = Vec::new();
    // 2024-01-01T00:00:00Z is a Monday; the daily grid keeps the analyzer's
    // weekday gate happy across the whole span.
    let base = 1_704_067_200_000i64;
    for (m, len) in bars_per_month.iter().enumerate() {
        for _ in 0..*len {
            timestamps.push(base + (timestamps.len() as i64) * day_ms);
            months.push(m as i64);
            days.push(timestamps.len() as i64);
        }
    }
    let n = timestamps.len();
    let close = vec![1.0f64; n];
    let mut high = vec![1.0f64; n];
    let low = vec![0.9995f64; n];
    // Causal entries: the signal on bar 0 fills bar 1, the signal on bar 20
    // fills bar 21. Each take sits at entry + 10 pips and is hit one bar after
    // the fill; the 20-pip stop (0.998) stays below every low (0.9995).
    let mut signals = vec![0i8; n];
    signals[0] = 1;
    signals[20] = 1;
    high[2] = 1.0010;
    high[22] = 1.0010;
    let settings = crate::eval::BacktestSettings {
        initial_equity_override: Some(1000.0),
        pip_value: 0.0001,
        pip_value_per_lot: 10.0,
        sl_pips: 20.0,
        tp_pips: 10.0,
        spread_pips: 0.0,
        commission_per_trade: 0.0,
        swap_long_pips_per_day: 0.0,
        swap_short_pips_per_day: 0.0,
        pnl_conversion_fee_rate: 0.0,
        max_hold_bars: 5,
        min_hold_bars: 0,
        max_trades_per_day: 0,
        gap_threshold_ms: 0,
        kill_zones_enabled: false,
        trailing_enabled: false,
        risk_based_sizing: false,
        ..crate::eval::BacktestSettings::default()
    };
    let mut monthly = Vec::new();
    let (account_metrics, trades) = crate::eval::evaluate_strategy_with_confidence_and_ledger_core(
        &close,
        &high,
        &low,
        &signals,
        &[],
        &months,
        &days,
        &timestamps,
        &settings,
        Some(&mut monthly),
        None,
    )
    .expect("synthetic two-month replay");
    assert_eq!(trades.len(), 2, "one trade per completed month: {trades:?}");
    assert_eq!(
        monthly.len(),
        2,
        "two completed months must archive two entries: {monthly:?}"
    );
    assert!(
        (monthly[0] - 0.10).abs() < 1e-12,
        "month 1: +100 on 1000 start equity: {monthly:?}"
    );
    assert!(
        (monthly[1] - 100.0 / 1100.0).abs() < 1e-12,
        "month 2: +100 on 1100 carried equity: {monthly:?}"
    );

    // The quality payload end-to-end: the analyzer output for the same replay
    // carries the vector, and the serialized research.json entry exposes it as
    // a JSON array (empty/unknown stays an EMPTY ARRAY, never absent).
    let analyzer = crate::quality::StrategyQualityAnalyzer::default();
    let mut metrics = analyzer
        .analyze_strategy_with_evaluation(
            "synthetic-two-month",
            &trades,
            1000.0,
            timestamps[0],
            timestamps[n - 1],
            &account_metrics,
        )
        .expect("synthetic quality analysis");
    metrics.monthly_returns = Some(monthly.clone());
    let json = serde_json::to_value(&metrics).expect("quality payload serializes");
    let archived = json
        .get("monthly_returns")
        .and_then(serde_json::Value::as_array)
        .expect("research.json quality entries carry monthly_returns as an array");
    assert_eq!(archived.len(), 2);
    assert!(
        (archived[0].as_f64().expect("finite fraction") - 0.10).abs() < 1e-12,
        "serialized month 1 fraction: {json}"
    );
    assert!(
        (archived[1].as_f64().expect("finite fraction") - 100.0 / 1100.0).abs() < 1e-12,
        "serialized month 2 fraction: {json}"
    );
    // And an unknown/empty producer serializes as an EMPTY ARRAY, not absent.
    let empty = crate::quality::empty_metrics("no-series");
    let empty_json = serde_json::to_value(&empty).expect("empty payload serializes");
    assert_eq!(
        empty_json
            .get("monthly_returns")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(0),
        "an unknown monthly series must serialize as an empty array"
    );
}

/// A cost band that sits BELOW the cost the run already charges cannot fail
/// anybody: the edges replace the whole cost, cost is monotone, so every
/// screened survivor clears both edges by construction and the census reads
/// clean on every run. That is worse than no census, because a reader takes it
/// as evidence.
///
/// The shipped numbers are exactly this case, which is why the arithmetic is
/// pinned here rather than left as prose: spread 1.5 + slippage 0.5 +
/// commission 14 USD/lot ÷ 10 USD/pip = 3.4 pips, against edges 1.6 / 2.4.
#[test]
fn a_cost_band_below_the_charged_cost_cannot_discriminate() {
    let baseline = crate::run_identity::cost_pips_round_trip(2.0, 14.0, 10.0);
    assert!(
        (baseline - 3.4).abs() < 1e-12,
        "shipped baseline is 3.4 pips"
    );

    assert!(
        !crate::discovery::cost_band_discriminates(Some((1.6, 2.4)), baseline),
        "the shipped band is entirely below the shipped baseline and must be refused"
    );
    // Bracketing the baseline is what makes the band able to say anything.
    assert!(crate::discovery::cost_band_discriminates(
        Some((2.8, 4.4)),
        baseline
    ));
    // Exactly equal is still not discriminating: a candidate that cleared the
    // baseline clears an identical cost trivially.
    assert!(!crate::discovery::cost_band_discriminates(
        Some((1.6, 3.4)),
        baseline
    ));
    // No band configured is not "discriminating"; it is unmeasured.
    assert!(!crate::discovery::cost_band_discriminates(None, baseline));
    // A non-finite baseline must never be read as a pass.
    assert!(!crate::discovery::cost_band_discriminates(
        Some((2.8, 4.4)),
        f64::NAN
    ));
}

#[test]
fn discovery_result_preserves_the_measured_cost_band_census() {
    let mut result = strict_split_validation_result(vec![profitable_gene("measured-band")]);
    result.cost_band_census = CostBandCensus {
        survives: 3,
        optimistic_edge_only: 1,
        fails: 2,
        unmeasured: 4,
        not_discriminating: 5,
    };

    let encoded = serde_json::to_value(&result).expect("serialize discovery result");
    assert_eq!(encoded["cost_band_census"]["survives"], 3);
    assert_eq!(encoded["cost_band_census"]["optimistic_edge_only"], 1);
    assert_eq!(encoded["cost_band_census"]["fails"], 2);
    assert_eq!(encoded["cost_band_census"]["unmeasured"], 4);
    assert_eq!(encoded["cost_band_census"]["not_discriminating"], 5);
}

/// Audit #75/#217 — the weekend kill zones are ONE knob, and the search reads it.
///
/// Until 2026-08-10 `discovery_backtest_settings` hardcoded
/// `kill_zones_enabled: true` while only the live loop consulted
/// `risk.kill_zones_enabled`. That made the knob one-sided: turning it off could
/// move live AWAY from every validated backtest and never toward it. This
/// asserts BOTH ends — the config field is sourced from `Settings`, and the
/// settings template every discovery lane flows through carries it — so the
/// literal cannot come back without a red test.
#[test]
fn the_kill_zone_switch_reaches_the_discovery_backtest() {
    let mut settings = neoethos_core::Settings::default();
    // The shipped value, and the value the live loop defaults to.
    assert!(
        settings.risk.kill_zones_enabled,
        "the shipped default must stay ON — this test's whole point is that both \
         sides move together, not that they are both true"
    );

    let gene = profitable_gene("kill-zone-wiring");

    // Through the RESOLVER, never the raw builder: the SLICE-2 guard
    // (`discovery_backtest_settings_has_no_callers_outside_the_resolvers`)
    // permits exactly three occurrences of the private builder and none in
    // this file. `PopulationTemplateResolver::template` is the gene-independent
    // template every population lane takes, and it is the one that carries the
    // weekend policy, so asserting on it asserts on what actually runs.
    let template = |config: &crate::discovery::DiscoveryConfig| {
        crate::discovery::PopulationTemplateResolver::new(config, None).template(&gene)
    };

    let on = crate::discovery::DiscoveryConfig::from_settings(&settings);
    assert!(on.kill_zones_enabled, "from_settings must carry the field");
    assert!(
        template(&on).kill_zones_enabled,
        "the ON setting must reach the settings template"
    );
    assert!(
        on.evaluation_config(None).kill_zones_enabled,
        "the ON setting must reach Generation 0"
    );

    settings.risk.kill_zones_enabled = false;
    let off = crate::discovery::DiscoveryConfig::from_settings(&settings);
    assert!(
        !off.kill_zones_enabled,
        "flipping risk.kill_zones_enabled must flip the discovery config"
    );
    assert!(
        !template(&off).kill_zones_enabled,
        "the OFF setting must reach the settings template — a hardcoded `true` here is \
         exactly the defect this test exists for"
    );
    assert!(
        !off.evaluation_config(None).kill_zones_enabled,
        "the OFF setting must reach Generation 0"
    );

    // And the two runs must be TELLABLE APART afterwards through the one
    // canonical search-config authority every validation envelope carries.
    let hash_on =
        crate::canonical_discovery_config_digest_v1::canonical_discovery_config_digest_v1(&on)
            .expect("canonical discovery config digest (on)");
    let hash_off =
        crate::canonical_discovery_config_digest_v1::canonical_discovery_config_digest_v1(&off)
            .expect("canonical discovery config digest (off)");
    assert_ne!(
        hash_on, hash_off,
        "two runs under opposite weekend policies must not hash identically"
    );
}

/// The Settings-side maximum-holding-horizon knob
/// (`models.exit_policy.max_hold_bars`) must resolve into
/// `DiscoveryConfig.max_hold_bars` inside `DiscoveryConfig::from_settings`, so
/// the next research experiment can use short holds without editing code.
#[test]
fn settings_exit_policy_max_hold_bars_resolves_into_discovery_config() {
    let settings = neoethos_core::Settings::default();
    let base = crate::discovery::DiscoveryConfig::from_settings(&settings);
    assert_eq!(
        base.max_hold_bars, 0,
        "the shipped default (0 = unchanged/disabled) must keep current behaviour: \
         no max-hold exit is armed"
    );

    let mut configured = neoethos_core::Settings::default();
    configured.models.exit_policy.max_hold_bars = 24;
    let resolved = crate::discovery::DiscoveryConfig::from_settings(&configured);
    assert_eq!(
        resolved.max_hold_bars, 24,
        "models.exit_policy.max_hold_bars must land in DiscoveryConfig.max_hold_bars"
    );
}

/// The max-holding-horizon knob must reach `BacktestSettings.max_hold_bars` —
/// the time stop every discovery evaluation lane reads — through the existing
/// evaluation-config path, or the next experiment's short holds would be dead
/// code. Asserts both ends: `from_settings` carries the field and the settings
/// template the lanes flow through carries it (mirror of
/// `the_kill_zone_switch_reaches_the_discovery_backtest`).
#[test]
fn the_max_hold_horizon_reaches_the_discovery_backtest() {
    let mut settings = neoethos_core::Settings::default();
    settings.models.exit_policy.max_hold_bars = 24;

    let gene = profitable_gene("max-hold-wiring");

    // Through the RESOLVER, never the raw builder: the SLICE-2 guard
    // (`discovery_backtest_settings_has_no_callers_outside_the_resolvers`)
    // permits exactly three occurrences of the private builder and none in
    // this file. `PopulationTemplateResolver::template` is the
    // gene-independent template every population lane takes.
    let template = |config: &crate::discovery::DiscoveryConfig| {
        crate::discovery::PopulationTemplateResolver::new(config, None).template(&gene)
    };

    let on = crate::discovery::DiscoveryConfig::from_settings(&settings);
    assert_eq!(on.max_hold_bars, 24, "from_settings must carry the field");
    assert_eq!(
        template(&on).max_hold_bars,
        24,
        "the configured horizon must reach the settings template"
    );
    assert_eq!(
        on.evaluation_config(None).max_hold_bars,
        24,
        "the configured horizon must reach Generation 0"
    );

    // Default 0 stays disabled end to end — byte-identical to every run
    // produced before the knob existed.
    let off = crate::discovery::DiscoveryConfig::from_settings(&neoethos_core::Settings::default());
    assert_eq!(off.max_hold_bars, 0);
    assert_eq!(template(&off).max_hold_bars, 0);
    assert_eq!(off.evaluation_config(None).max_hold_bars, 0);
}

/// The prop-firm gate's zero pass-rate is only actionable if each failing
/// window is attributed to the rule that denied it. This test pins that
/// accounting: which rule is counted, that windows with no trades are counted
/// separately, and that merge() keeps the extremes while summing the rest.
fn prop_firm_test_summary(
    net_return_pct: f64,
    daily_loss_breach: bool,
    overall_drawdown_breach: bool,
    consistency_violation: bool,
    trade_limit_violation: bool,
    min_trading_days_ok: bool,
    profit_target_met: bool,
) -> PropFirmRiskValidationSummary {
    let all_rules_passed = !daily_loss_breach
        && !overall_drawdown_breach
        && !consistency_violation
        && !trade_limit_violation
        && min_trading_days_ok
        && profit_target_met;
    PropFirmRiskValidationSummary {
        rules: PropFirmRiskRules::default(),
        trades_observed: 1,
        trading_days_observed: if min_trading_days_ok { 4 } else { 1 },
        max_daily_loss_pct_observed: 0.0,
        max_overall_drawdown_pct_observed: 0.0,
        largest_profit_share_observed: 0.0,
        max_trades_per_day_observed: 0,
        net_return_pct,
        daily_loss_breach,
        overall_drawdown_breach,
        consistency_violation,
        trade_limit_violation,
        min_trading_days_ok,
        profit_target_met,
        all_rules_passed,
    }
}

#[test]
fn prop_firm_window_diagnostics_attribute_each_rule() {
    let mut diag = PropFirmWindowDiagnostics::default();
    // 1) passes every rule.
    diag.record(
        &prop_firm_test_summary(0.10, false, false, false, false, true, true),
        5,
    );
    // 2) target not reached, everything else fine.
    diag.record(
        &prop_firm_test_summary(0.02, false, false, false, false, true, false),
        3,
    );
    // 3) consistency + minimum-trading-days violation, no trades in the window.
    diag.record(
        &prop_firm_test_summary(-0.05, false, false, true, false, false, false),
        0,
    );
    // 4) daily loss breach.
    diag.record(
        &prop_firm_test_summary(-0.09, true, false, false, false, true, false),
        7,
    );
    assert_eq!(diag.windows, 4);
    assert_eq!(diag.passed, 1);
    assert_eq!(diag.no_trade_windows, 1);
    assert_eq!(diag.daily_loss_breaches, 1);
    assert_eq!(diag.overall_drawdown_breaches, 0);
    assert_eq!(diag.consistency_violations, 1);
    assert_eq!(diag.trade_limit_violations, 0);
    assert_eq!(diag.min_trading_days_failures, 1);
    assert_eq!(diag.profit_target_failures, 3);
    assert_eq!(diag.total_trades, 15);
    assert_eq!(diag.total_trading_days, 13);
    assert!((diag.best_net_return_pct - 0.10).abs() < 1e-12);
    assert!((diag.worst_net_return_pct + 0.09).abs() < 1e-12);

    // Merging into an EMPTY aggregate must adopt the other side's extremes
    // (a plain min/max would leave the +inf/-inf sentinel in place).
    let mut other = PropFirmWindowDiagnostics::default();
    other.record(
        &prop_firm_test_summary(0.20, false, false, false, false, true, true),
        2,
    );
    let mut empty = PropFirmWindowDiagnostics::default();
    empty.merge(&other);
    assert_eq!(empty.windows, 1);
    assert!((empty.best_net_return_pct - 0.20).abs() < 1e-12);
    assert!((empty.worst_net_return_pct - 0.20).abs() < 1e-12);

    diag.merge(&other);
    assert_eq!(diag.windows, 5);
    assert_eq!(diag.passed, 2);
    assert!((diag.best_net_return_pct - 0.20).abs() < 1e-12);
    assert!((diag.worst_net_return_pct + 0.09).abs() < 1e-12);
}

#[test]
fn weekly_base_filter_uses_measured_money_and_the_settings_path_binds_the_interval() {
    let gene = Gene {
        fitness: 1.0,
        sharpe_ratio: 1.0,
        win_rate: 0.6,
        profit_factor: 1.5,
        trades_count: 100,
        max_drawdown: 0.01,
        ..Default::default()
    };
    let filter = crate::genetic::FilteringConfig {
        min_profit: 10.0,
        min_trades: 1.0,
        anomaly_guard: false,
        ..Default::default()
    };
    assert!(
        !gene.passes_filter(&filter),
        "legacy fitness proxy stays unchanged"
    );
    assert!(gene.passes_filter_with_profit(&filter, 100.0));
    assert!(!gene.passes_filter_with_profit(&filter, -100.0));
    let mut settings = neoethos_core::Settings::default();
    settings.models.discovery_runtime.weekly_cadence = true;
    assert!(DiscoveryRuntimeOverrides::from_settings(&settings).weekly_cadence);
    let mut config = DiscoveryConfig {
        mode: DiscoveryMode::PropFirm,
        ..Default::default()
    }
    .apply_mode_overrides();
    config.runtime_overrides.weekly_cadence = true;
    let objective = crate::scoring::weekly_cadence::test_weekly_objective();
    let bound = config
        .weekly_objective_for_window(&[
            objective.cadence.evaluation_start_ms,
            objective.cadence.evaluation_end_ms,
        ])
        .unwrap()
        .unwrap();
    assert_eq!(
        bound.limits,
        config.weekly_search_limits().unwrap().unwrap()
    );
    assert_eq!(
        bound.cadence.evaluation_start_ms,
        objective.cadence.evaluation_start_ms
    );
    assert!(config.weekly_objective_for_window(&[1, 2]).is_err());
}

#[test]
fn recorded_expected_alphabet_guard_lifetime_survives_callback_scope() {
    // Guard is an Option binding in the enclosing callback scope, not a
    // temporary inside the new-search branch. While it is alive, a mismatched
    // observed alphabet must be rejected. After the callback returns, the guard
    // must clean up so the same check is neutral.
    let result: Result<()> = (|| {
        let _guard = if true {
            Some(install_recorded_effective_feature_names(vec![
                "a".to_string(),
            ]))
        } else {
            None
        };
        let _not_taken = false;
        ensure_recorded_effective_feature_names(&["b".to_string()])
    })();
    let error = result.expect_err("mismatch must be rejected while the guard is alive");
    assert!(
        error
            .to_string()
            .contains("recorded ordered effective feature alphabet")
    );
    assert!(
        ensure_recorded_effective_feature_names(&["b".to_string()]).is_ok(),
        "guard cleanup must make the same check neutral after callback scope"
    );
}
#[test]
fn recorded_effective_alphabet_mismatch_is_refused_before_search() {
    let _guard = install_recorded_effective_feature_names(vec!["a".to_string()]);
    assert!(ensure_recorded_effective_feature_names(&["a".to_string()]).is_ok());
    let error = ensure_recorded_effective_feature_names(&["b".to_string()])
        .expect_err("different ordered alphabet must be refused");
    assert!(
        error
            .to_string()
            .contains("recorded ordered effective feature alphabet")
    );
}
#[test]
fn prefilter_force_keep_and_seed_templates_preserve_unprefixed_base_and_higher_roles() {
    use neoethos_data::{
        BarTimestampConvention, CanonicalDatasetIdentity, CanonicalTimeframe, FeatureBuildOptions,
        FeatureCellValidity, FeatureColumnF64,
    };
    use neoethos_feature_contracts::{
        DatasetFeatureArtifactProvenanceV1, FeatureNodeV1, FeatureOutputV1, FeaturePlanV1,
        SourceArtifactBindingV1, SourceSegmentV1,
    };
    use rand::{SeedableRng, rngs::StdRng};

    let ohlcv = neoethos_data::test_fixtures::ctrader_sample_ohlcv();
    let timestamps = ohlcv.timestamp.clone().expect("fixture timestamps");
    let n = timestamps.len();
    let names = vec![
        "adx".to_string(),
        "noise_base".to_string(),
        "h1_macd".to_string(),
        "noise_higher".to_string(),
    ];
    let columns: Vec<FeatureColumnF64> = names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let values = (0..n)
                .map(|row| (((row + 1) * (index + 2)) as f64 * 0.17).sin())
                .collect();
            FeatureColumnF64::new(name.clone(), values, vec![FeatureCellValidity::Valid; n])
                .unwrap()
        })
        .collect();
    let base_identity = CanonicalDatasetIdentity::external(
        "fixture",
        "EURUSD",
        CanonicalTimeframe::M15,
        BarTimestampConvention::BarOpen,
    )
    .unwrap();
    let higher_identity = CanonicalDatasetIdentity::external(
        "fixture",
        "EURUSD",
        CanonicalTimeframe::H1,
        BarTimestampConvention::BarOpen,
    )
    .unwrap();
    let outputs = |indices: &[usize]| {
        indices
            .iter()
            .map(|index| FeatureOutputV1::f64(names[*index].clone(), 1).unwrap())
            .collect::<Vec<_>>()
    };
    let base_source = FeatureNodeV1::source(
        "source:base",
        base_identity.clone(),
        "fixture.base",
        1,
        outputs(&[0, 1]),
        [3u8; 32],
    )
    .unwrap();
    let higher_source = FeatureNodeV1::source(
        "source:higher",
        higher_identity.clone(),
        "fixture.higher",
        1,
        outputs(&[2, 3]),
        [4u8; 32],
    )
    .unwrap();
    let plan = FeaturePlanV1::new(vec![base_source, higher_source], names.clone()).unwrap();
    let segment = |identity: &CanonicalDatasetIdentity, hash: [u8; 32]| {
        SourceArtifactBindingV1::new(
            if identity.timeframe() == CanonicalTimeframe::M15 {
                "source:base"
            } else {
                "source:higher"
            },
            identity.clone(),
            "fixture.schema",
            hash,
            "fixture.generation",
            hash,
            BarTimestampConvention::BarOpen,
            vec![SourceSegmentV1::new(0, n as u64, timestamps[0], timestamps[n - 1]).unwrap()],
        )
        .unwrap()
    };
    let provenance = DatasetFeatureArtifactProvenanceV1::new(
        &plan,
        vec![
            segment(&base_identity, [3u8; 32]),
            segment(&higher_identity, [4u8; 32]),
        ],
    )
    .unwrap();
    let raw_frame =
        neoethos_data::FeatureFrame::from_columns(timestamps, columns, plan, provenance).unwrap();
    let counterfactual_frame = raw_frame.clone();
    let frame = neoethos_data::test_fixtures::with_test_feature_build_options(
        raw_frame,
        FeatureBuildOptions {
            profile: neoethos_data::FeatureProfile::Standard,
            prefix_base_features: false,
            higher_tfs: vec!["H1".to_string()],
            normalization_training_rows: None,
            normalization_fit_rows: None,
            drop_columns_without_normalization_training_support: false,
            classic_ta_working_set: None,
            quantitative_semantics: neoethos_data::QuantitativeFeatureSemantics::LegacyV2,
            research_full_forward: false,
        },
    );
    let spec = PrefilterSpec {
        top_k: 1,
        insample_frac: 1.0,
        min_per_tf: 0,
        max_hold_bars: 3,
        atr_period: 3,
        sl_atr_mult: 1.0,
        rr: 2.0,
        round_trip_cost_px: 0.0,
        score: PrefilterScoreV1::Correlation,
        purge_prefixes: Vec::new(),
        audit_ranking: false,
        cost_symmetric: false,
    };
    let (filtered, _census) = prefilter_features(&frame, &ohlcv, &spec).unwrap();
    let (without_recipe, _) = prefilter_features(&counterfactual_frame, &ohlcv, &spec).unwrap();
    assert!(
        !without_recipe.names.iter().any(|name| name == "adx"),
        "base role must be droppable without explicit provenance/force-keep"
    );
    let base_column = filtered
        .names
        .iter()
        .position(|name| name == "adx")
        .expect("base force-kept");
    let higher_column = filtered
        .names
        .iter()
        .position(|name| name == "h1_macd")
        .expect("higher force-kept");
    assert_ne!(base_column, higher_column);
    let (base, prefixed) =
        crate::genetic::search_engine::base_timeframe_context_from_features(&filtered)
            .expect("exact M15/H1 recipe provenance survives filtering");
    let _guard = crate::genetic::seed_templates::enter_search_base_timeframe(&base, prefixed);
    let seeds = crate::genetic::seed_templates::seed_professional_templates(
        50,
        &filtered.names,
        filtered.names.len(),
        &mut StdRng::seed_from_u64(21),
    );
    assert!(!seeds.is_empty());
    assert!(
        seeds.iter().any(|gene| gene.indices.contains(&base_column)),
        "unprefixed base role reached emitted genes"
    );
    assert!(
        seeds
            .iter()
            .any(|gene| gene.indices.contains(&higher_column)),
        "higher timeframe identity stays distinct and reaches emitted genes"
    );
}

fn signal_fingerprint(signal: &[i8], index: usize) -> CandidateSignalFingerprintV1 {
    candidate_signal_bitsets(
        signal,
        signal.len(),
        CandidateSignalIdentityV1 {
            index,
            strategy_id: format!("candidate-{index}"),
            exact_gene_hash: format!("hash-{index}"),
        },
    )
    .expect("valid bounded signal fingerprint")
}

fn naive_pair_counts(left: &[i8], right: &[i8]) -> (usize, usize, usize, usize) {
    assert_eq!(left.len(), right.len());
    let mut same = 0usize;
    let mut opposite = 0usize;
    let mut union = 0usize;
    let mut both_zero = 0usize;
    for (a, b) in left.iter().zip(right) {
        if *a == 0 && *b == 0 {
            both_zero += 1;
        } else {
            union += 1;
        }
        if *a != 0 && *a == *b {
            same += 1;
        }
        if *a != 0 && *b != 0 && *a != *b {
            opposite += 1;
        }
    }
    (same, opposite, union, both_zero)
}

#[test]
fn candidate_signal_pair_bitsets_match_naive_per_bar_oracle_at_64_65_boundary() {
    for n in [64usize, 65] {
        let mut left = vec![0_i8; n];
        let mut right = vec![0_i8; n];
        for row in 0..n {
            left[row] = match row % 5 {
                0 => 1,
                1 => -1,
                _ => 0,
            };
            right[row] = match row % 7 {
                0 => 1,
                1 => -1,
                _ => 0,
            };
        }
        left[n - 1] = 1;
        right[0] = 1;
        let left_fp = signal_fingerprint(&left, 0);
        let right_fp = signal_fingerprint(&right, 1);
        let pair = candidate_signal_pair_stat(0, 1, &[left_fp, right_fp], n).expect("active pair");
        let (same, opposite, union, both_zero) = naive_pair_counts(&left, &right);
        assert_eq!(pair.same_direction_bars, same, "n={n}");
        assert_eq!(pair.opposite_direction_bars, opposite, "n={n}");
        assert_eq!(pair.active_union_bars, union, "n={n}");
        assert_eq!(pair.both_zero_bars, both_zero, "n={n}");
        assert_eq!(
            pair.similarity,
            same as f64 / union as f64,
            "n={n} similarity"
        );
    }
}

#[test]
fn candidate_signal_pair_similarity_handles_identical_opposite_disjoint_and_all_zero() {
    let identical = [1, 0, -1, 0, 1];
    let opposite = [-1, 0, 1, 0, -1];
    let disjoint = [0, 1, 0, 1, 0];
    let all_zero = [0, 0, 0, 0, 0];

    let identical_pair = candidate_signal_pair_stat(
        0,
        1,
        &[
            signal_fingerprint(&identical, 0),
            signal_fingerprint(&identical, 1),
        ],
        identical.len(),
    )
    .expect("identical active pair");
    assert_eq!(identical_pair.similarity, 1.0);

    let opposite_pair = candidate_signal_pair_stat(
        0,
        1,
        &[
            signal_fingerprint(&identical, 0),
            signal_fingerprint(&opposite, 1),
        ],
        identical.len(),
    )
    .expect("opposite active pair");
    assert_eq!(opposite_pair.similarity, 0.0);
    assert_eq!(opposite_pair.opposite_direction_bars, 3);

    let disjoint_pair = candidate_signal_pair_stat(
        0,
        1,
        &[
            signal_fingerprint(&identical, 0),
            signal_fingerprint(&disjoint, 1),
        ],
        identical.len(),
    )
    .expect("disjoint active pair");
    assert_eq!(disjoint_pair.similarity, 0.0);
    assert_eq!(disjoint_pair.same_direction_bars, 0);

    let zero_active_pair = candidate_signal_pair_stat(
        0,
        1,
        &[
            signal_fingerprint(&all_zero, 0),
            signal_fingerprint(&identical, 1),
        ],
        identical.len(),
    )
    .expect("nonzero support pair");
    assert_eq!(zero_active_pair.similarity, 0.0);
    assert_eq!(zero_active_pair.both_zero_bars, 2);
    assert!(
        candidate_signal_pair_stat(
            0,
            1,
            &[
                signal_fingerprint(&all_zero, 0),
                signal_fingerprint(&all_zero, 1)
            ],
            all_zero.len()
        )
        .is_none(),
        "zero-union pairs are undefined, not similarity one"
    );
}

#[test]
fn candidate_signal_bitsets_are_invariant_to_both_zero_padding_and_validate_inputs() {
    let left = [1, 0, -1, 1, 0];
    let right = [1, 0, 1, 0, 0];
    let mut padded_left = left.to_vec();
    let mut padded_right = right.to_vec();
    padded_left.extend([0; 3]);
    padded_right.extend([0; 3]);
    let pair = candidate_signal_pair_stat(
        0,
        1,
        &[signal_fingerprint(&left, 0), signal_fingerprint(&right, 1)],
        left.len(),
    )
    .unwrap();
    let padded = candidate_signal_pair_stat(
        0,
        1,
        &[
            signal_fingerprint(&padded_left, 0),
            signal_fingerprint(&padded_right, 1),
        ],
        padded_left.len(),
    )
    .unwrap();
    assert_eq!(pair.similarity, padded.similarity);
    assert_eq!(pair.same_direction_bars, padded.same_direction_bars);
    assert_eq!(pair.opposite_direction_bars, padded.opposite_direction_bars);
    assert_eq!(padded.both_zero_bars, pair.both_zero_bars + 3);

    assert!(
        candidate_signal_bitsets(
            &[1, 0],
            3,
            CandidateSignalIdentityV1 {
                index: 0,
                strategy_id: "bad-length".to_string(),
                exact_gene_hash: "bad".to_string()
            }
        )
        .is_err()
    );
    assert!(
        candidate_signal_bitsets(
            &[1, 2],
            2,
            CandidateSignalIdentityV1 {
                index: 0,
                strategy_id: "bad-value".to_string(),
                exact_gene_hash: "bad".to_string()
            }
        )
        .is_err()
    );
}

#[test]
fn candidate_signal_exact_fingerprint_equality_preserves_stable_identity() {
    let signal = [1, 0, -1, 0, 1, 1];
    let left = signal_fingerprint(&signal, 7);
    let right = signal_fingerprint(&signal, 11);
    assert_eq!(left.long, right.long);
    assert_eq!(left.short, right.short);
    assert_eq!(left.signal_hash, right.signal_hash);
    assert_eq!(left.identity.index, 7);
    assert_eq!(right.identity.index, 11);
    assert_eq!(left.identity.strategy_id, "candidate-7");
    assert_eq!(right.identity.strategy_id, "candidate-11");
}

fn aggregate_pair(left: &[i8], right: &[i8]) -> CandidateSignalAggregateV1 {
    aggregate_candidate_signal_behavior(
        &[signal_fingerprint(left, 3), signal_fingerprint(right, 7)],
        left.len(),
    )
}

#[test]
fn candidate_signal_aggregate_groups_silent_and_hash_collision_without_false_merge() {
    let silent = aggregate_candidate_signal_behavior(
        &[
            signal_fingerprint(&[0, 0, 0], 0),
            signal_fingerprint(&[0, 0, 0], 1),
        ],
        3,
    );
    assert_eq!(silent.exact_signal_groups.len(), 1);
    assert!(silent.exact_signal_groups[0].all_zero);
    assert_eq!(silent.exact_signal_groups[0].candidates.len(), 2);
    assert_eq!(silent.all_zero_candidates, 2);
    assert_eq!(silent.defined_pairs, 0);
    assert_eq!(silent.undefined_zero_union_pairs, 1);

    let identical = [1, 0, -1, 1, 0];
    let grouped = aggregate_candidate_signal_behavior(
        &[
            signal_fingerprint(&identical, 7),
            signal_fingerprint(&identical, 11),
        ],
        identical.len(),
    );
    assert_eq!(grouped.exact_signal_groups.len(), 1);
    assert!(!grouped.exact_signal_groups[0].all_zero);
    assert_eq!(
        grouped.exact_signal_groups[0]
            .candidates
            .iter()
            .map(|candidate| candidate.index)
            .collect::<Vec<_>>(),
        vec![7, 11]
    );

    // Force the acceleration hash to collide while retaining different signal
    // bitsets. Exact grouping must verify bitsets, not trust the hash.
    let mut left = signal_fingerprint(&[1, 0, 1, 0], 0);
    let mut right = signal_fingerprint(&[1, 1, 0, 0], 1);
    right.signal_hash = left.signal_hash;
    let collision = aggregate_candidate_signal_behavior(&[left.clone(), right], 4);
    assert!(collision.exact_signal_groups.is_empty());
    left.identity.strategy_id = "stable-left".to_string();
    assert_eq!(left.identity.index, 0);
}

#[test]
fn candidate_signal_aggregate_counts_threshold_boundaries_and_pair_accounting() {
    let left = vec![1_i8; 100];
    let mut right = left.clone();
    for slot in right.iter_mut().take(10) {
        *slot = -1;
    }
    let boundary_90 = aggregate_pair(&left, &right);
    assert_eq!(boundary_90.defined_pairs, 1);
    assert_eq!(boundary_90.undefined_zero_union_pairs, 0);
    assert_eq!(boundary_90.threshold_counts, [1, 0, 0]);
    assert_eq!(boundary_90.top_pairs.len(), 1);
    assert_eq!(boundary_90.top_pairs[0].similarity, 0.90);
    assert_eq!(boundary_90.top_pairs[0].same_direction_bars, 90);
    assert_eq!(boundary_90.top_pairs[0].opposite_direction_bars, 10);
    assert_eq!(boundary_90.top_pairs[0].active_union_bars, 100);

    let mut right = left.clone();
    for slot in right.iter_mut().take(5) {
        *slot = -1;
    }
    let boundary_95 = aggregate_pair(&left, &right);
    assert_eq!(boundary_95.threshold_counts, [1, 1, 0]);
    assert_eq!(boundary_95.top_pairs[0].similarity, 0.95);

    let mut right = left.clone();
    right[0] = -1;
    let boundary_99 = aggregate_pair(&left, &right);
    assert_eq!(boundary_99.threshold_counts, [1, 1, 1]);
    assert_eq!(boundary_99.top_pairs[0].similarity, 0.99);

    let mut right = left.clone();
    for slot in right.iter_mut().take(11) {
        *slot = -1;
    }
    let below_90 = aggregate_pair(&left, &right);
    assert_eq!(below_90.threshold_counts, [0, 0, 0]);
}

#[test]
fn candidate_signal_aggregate_top64_is_deterministic_and_keeps_candidate_ids() {
    let mut fingerprints = Vec::new();
    for index in 0..12usize {
        let signal = (0..24)
            .map(|row| {
                if (row + index) % 3 == 0 {
                    1
                } else if (row + index) % 5 == 0 {
                    -1
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        fingerprints.push(signal_fingerprint(&signal, index));
    }
    let first = aggregate_candidate_signal_behavior(&fingerprints, 24);
    let second = aggregate_candidate_signal_behavior(&fingerprints, 24);
    assert_eq!(first.defined_pairs, 66);
    assert_eq!(first.top_pairs.len(), 64);
    assert_eq!(first.top_pairs.len(), second.top_pairs.len());
    for (left, right) in first.top_pairs.iter().zip(&second.top_pairs) {
        assert_eq!(left.left, right.left);
        assert_eq!(left.right, right.right);
        assert_eq!(left.similarity.to_bits(), right.similarity.to_bits());
        assert!(left.left < left.right);
        assert!(left.similarity >= right.similarity || left.left < right.left);
    }
    assert!(first.top_pairs.iter().all(|pair| pair.left < 12));
}

#[test]
fn saved_candidate_weekday_selection_requires_exact_identity_and_small_explicit_set() {
    let spec = "0:gene_953632_18:fnv64:c7f02e00c7b758c5,83:gene_782139_19:fnv64:88f81216a43578eb";
    let selections = parse_saved_candidate_selections_v1(spec).expect("explicit selectors");
    assert_eq!(selections.len(), 2);
    assert_eq!(selections[0].index, 0);
    assert_eq!(selections[1].exact_gene_hash, "fnv64:88f81216a43578eb");
    assert!(parse_saved_candidate_selections_v1("").is_err());
    assert!(
        parse_saved_candidate_selections_v1(
            "0:gene_953632_18:fnv64:c7f02e00c7b758c5,0:gene_782139_19:fnv64:88f81216a43578eb"
        )
        .is_err()
    );
    assert!(parse_saved_candidate_selections_v1("0:gene_953632_18:fnv64:nothex").is_err());

    let mut gene = Gene::default();
    gene.strategy_id = "gene_953632_18".to_string();
    let hash = stable_json_hash(&gene).unwrap();
    let good = SavedCandidateSelectionV1 {
        index: 0,
        strategy_id: gene.strategy_id.clone(),
        exact_gene_hash: hash,
    };
    assert!(saved_candidate_gene_for_selection_v1(&[gene.clone()], &good).is_ok());
    let mut wrong_index = good.clone();
    wrong_index.index = 1;
    assert!(saved_candidate_gene_for_selection_v1(&[gene.clone()], &wrong_index).is_err());
    let mut wrong_id = good.clone();
    wrong_id.strategy_id = "gene_other".to_string();
    assert!(saved_candidate_gene_for_selection_v1(&[gene.clone()], &wrong_id).is_err());
    let mut wrong_hash = good;
    wrong_hash.exact_gene_hash = "fnv64:0000000000000000".to_string();
    assert!(saved_candidate_gene_for_selection_v1(&[gene], &wrong_hash).is_err());
}

#[test]
fn saved_candidate_weekday_signal_counts_map_prior_bar_to_next_execution_date() {
    let friday = chrono::NaiveDate::from_ymd_opt(2026, 10, 16).unwrap();
    let saturday = chrono::NaiveDate::from_ymd_opt(2026, 10, 17).unwrap();
    let sunday = chrono::NaiveDate::from_ymd_opt(2026, 10, 18).unwrap();
    let monday = chrono::NaiveDate::from_ymd_opt(2026, 10, 19).unwrap();
    let dates = vec![friday, saturday, sunday, monday];
    let signal = [1_i8, 0, 0, 1];
    let (counts, omitted) = saved_candidate_signal_day_counts_v1(&signal, &dates).unwrap();
    assert_eq!(omitted, 1, "final signal has no next execution bar");
    assert_eq!(counts[&friday].raw_post_gate_nonzero_signal_bars, 1);
    assert_eq!(
        counts[&friday].nonzero_prior_signal_at_next_execution_bar,
        0
    );
    assert_eq!(counts[&saturday].raw_post_gate_nonzero_signal_bars, 0);
    assert_eq!(
        counts[&saturday].nonzero_prior_signal_at_next_execution_bar,
        1
    );
    assert_eq!(counts[&monday].raw_post_gate_nonzero_signal_bars, 1);
    assert_eq!(
        counts[&monday].nonzero_prior_signal_at_next_execution_bar,
        0
    );
    assert_eq!(counts[&friday].observed_bars, 1);

    let calendar = saved_candidate_calendar_dates_v1(
        chrono::Utc
            .with_ymd_and_hms(2026, 10, 16, 0, 0, 0)
            .unwrap()
            .timestamp_millis(),
        chrono::Utc
            .with_ymd_and_hms(2026, 10, 19, 23, 59, 59)
            .unwrap()
            .timestamp_millis(),
    )
    .unwrap();
    assert_eq!(calendar, dates);
    assert_eq!(
        calendar
            .iter()
            .filter(|date| date.weekday().num_days_from_monday() >= 5)
            .count(),
        2
    );
    let extended = saved_candidate_calendar_dates_v1(
        chrono::Utc
            .with_ymd_and_hms(2026, 10, 16, 0, 0, 0)
            .unwrap()
            .timestamp_millis(),
        chrono::Utc
            .with_ymd_and_hms(2026, 10, 21, 23, 59, 59)
            .unwrap()
            .timestamp_millis(),
    )
    .unwrap();
    assert_eq!(extended.len(), 6);
    let tuesday = chrono::NaiveDate::from_ymd_opt(2026, 10, 20).unwrap();
    assert!(extended.contains(&tuesday));
    assert!(
        counts.get(&tuesday).is_none(),
        "a barless expected weekday remains a zero bucket, not an implicit observation"
    );
    assert_eq!(
        extended
            .iter()
            .filter(|date| date.weekday().num_days_from_monday() >= 5)
            .count(),
        2
    );
}

#[test]
fn saved_candidate_weekday_metric_deltas_keep_unavailable_slots_and_fail_material_counts() {
    let mut gene = Gene::default();
    gene.trades_count = 2;
    gene.sharpe_ratio = 1.0;
    gene.max_drawdown = 0.1;
    gene.win_rate = 0.5;
    gene.profit_factor = 1.2;
    gene.expectancy = 3.0;
    gene.consistency = 0.4;
    let actual = [100.0, 1.5, 500.0, 0.1, 0.5, 1.2, 3.0, 0.25, 3.0, 0.4, 0.02];
    let (deltas, reasons) = saved_candidate_metric_deltas_v1(&gene, &actual);
    assert_eq!(deltas.len(), 11);
    assert!(deltas[0].is_none());
    assert!(deltas[2].is_none());
    assert!(deltas[7].is_none());
    assert!(deltas[10].is_none());
    assert!((deltas[1].unwrap() - 0.5).abs() < 1e-12);
    assert!((deltas[8].unwrap() - 1.0).abs() < 1e-12);
    assert!(
        reasons.iter().any(|reason| reason.contains("trade_count")),
        "trade-count mismatch must be explicit: {reasons:?}"
    );
}

#[test]
fn saved_candidate_exit_variants_only_change_exit_controls() {
    let mut base = crate::eval::BacktestSettings::default();
    base.max_hold_bars = 0;
    base.trailing_enabled = false;
    base.trailing_atr_multiplier = 1.0;
    base.trailing_be_trigger_r = 1.0;
    base.trailing_min_lock_pips = 2.0;
    base.risk_based_sizing = true;
    let variants = saved_candidate_exit_policy_variants_v1();
    assert!(variants.len() >= 4);
    let baseline = variants
        .iter()
        .find(|variant| variant.label == "baseline_sealed_policy")
        .unwrap();
    let unchanged = saved_candidate_variant_settings_v1(&base, baseline);
    assert_eq!(unchanged.max_hold_bars, 0);
    assert!(!unchanged.trailing_enabled);
    assert_eq!(unchanged.risk_based_sizing, true);
    let mut sealed_nondefault = base.clone();
    sealed_nondefault.max_hold_bars = 128;
    sealed_nondefault.trailing_enabled = true;
    let restored = saved_candidate_variant_settings_v1(&sealed_nondefault, baseline);
    assert_eq!(
        restored.max_hold_bars, 128,
        "baseline must replay the archived holding horizon"
    );
    assert!(
        restored.trailing_enabled,
        "baseline must replay the archived trailing policy"
    );
    let max_hold = variants
        .iter()
        .find(|variant| variant.label == "max_hold_96_bars_approx_24h_m15")
        .unwrap();
    let capped = saved_candidate_variant_settings_v1(&base, max_hold);
    assert_eq!(capped.max_hold_bars, 96);
    assert!(!capped.trailing_enabled);
    let early = variants
        .iter()
        .find(|variant| variant.label == "trailing_early_lock")
        .unwrap();
    let trailing = saved_candidate_variant_settings_v1(&base, early);
    assert!(trailing.trailing_enabled);
    assert_eq!(trailing.trailing_atr_multiplier, 0.5);
    assert_eq!(trailing.trailing_be_trigger_r, 0.5);
    assert_eq!(
        base.trailing_enabled, false,
        "base settings must not mutate"
    );
    let fixed = variants
        .iter()
        .find(|variant| variant.label == "fixed_sl20_rr2_hold96_trailfalse")
        .expect("fixed grid variant");
    let fixed_settings = saved_candidate_variant_settings_v1(&base, fixed);
    assert_eq!(fixed_settings.sl_pips, 20.0);
    assert_eq!(fixed_settings.tp_pips, 40.0);
    assert_eq!(fixed_settings.max_hold_bars, 96);
    assert_eq!(fixed_settings.adaptive_vol_mult, 0.0);
    assert!(fixed_settings.adaptive_base_pips.is_none());
    assert_eq!(fixed_settings.risk_based_sizing, true);
    let ladder = variants
        .iter()
        .find(|variant| variant.label == "profit_lock_sl20rr2_be0.5_give0.2_lock5")
        .expect("profit-lock ladder variant");
    let ladder_settings = saved_candidate_variant_settings_v1(&base, ladder);
    assert!(ladder_settings.trailing_enabled);
    assert_eq!(ladder_settings.trailing_be_trigger_r, 0.5);
    assert_eq!(ladder_settings.trailing_atr_multiplier, 0.3);
    assert_eq!(ladder_settings.trailing_min_lock_pips, 5.0);
    assert_eq!(ladder_settings.sl_pips, 20.0);
    assert_eq!(ladder_settings.tp_pips, 40.0);
    assert_eq!(ladder_settings.adaptive_vol_mult, 0.0);
    for variant in &variants {
        if variant.label.starts_with("profit_lock_") {
            assert!(
                variant.trailing_give_back_r.unwrap() < variant.trailing_be_trigger_r.unwrap(),
                "ladder rung {} must keep a strictly positive trail distance",
                variant.label
            );
        }
    }
    assert!(
        !variants
            .iter()
            .any(|variant| variant.label == "profit_lock_adaptive_be0.25_give0.5_lock2")
    );
}

#[test]
fn saved_candidate_exit_summary_reports_monthly_profit_distribution() {
    let january = chrono::DateTime::<chrono::Utc>::from_timestamp_millis(1_700_000_000_000)
        .unwrap()
        .timestamp_millis();
    let february = chrono::DateTime::<chrono::Utc>::from_timestamp_millis(1_704_000_000_000)
        .unwrap()
        .timestamp_millis();
    let trades = vec![
        Trade {
            entry_time: january,
            pnl: 10.0,
            pnl_pct: Some(0.01),
            ..Trade::default()
        },
        Trade {
            entry_time: january,
            pnl: -30.0,
            pnl_pct: Some(-0.02),
            ..Trade::default()
        },
        Trade {
            entry_time: february,
            pnl: 5.0,
            pnl_pct: Some(0.005),
            ..Trade::default()
        },
    ];
    let summary = saved_candidate_exit_summary_v1(&trades);
    let monthly = summary
        .get("monthly")
        .expect("monthly distribution present");
    assert_eq!(monthly["months_observed"], 2);
    assert_eq!(monthly["positive_months"], 1);
    assert_eq!(monthly["negative_months"], 1);
    assert_eq!(monthly["monthly_win_rate"], 0.5);
    assert_eq!(monthly["worst_month_pnl_pct"], -0.01);
    let series = monthly["series"]
        .as_array()
        .expect("per-month series present");
    assert_eq!(series.len(), 2);
    assert_eq!(series[0]["month"], "2023-11");
    assert_eq!(series[0]["trades"], 2);
    assert_eq!(series[0]["wins"], 1);
    assert_eq!(series[0]["trade_win_rate"], 0.5);
    assert_eq!(series[1]["month"], "2023-12");
}

#[test]
fn saved_candidate_exit_summary_counts_reasons_and_duration() {
    let trades = vec![
        Trade {
            entry_time: 0,
            exit_time: Some(3_600_000),
            pnl: 10.0,
            mfe: 20.0,
            mae: 5.0,
            ..Trade::default()
        },
        Trade {
            entry_time: 0,
            exit_time: Some(7_200_000),
            pnl: -4.0,
            mfe: 1.0,
            mae: 6.0,
            ..Trade::default()
        },
    ];
    let summary = saved_candidate_exit_summary_v1(&trades);
    assert_eq!(summary["trade_count"], 2);
    assert_eq!(summary["win_count"], 1);
    assert_eq!(summary["duration_hours_min"], 1.0);
    assert_eq!(summary["duration_hours_max"], 2.0);
    assert_eq!(summary["pnl_sum"], 6.0);
}

#[test]
fn retain_finite_artifact_ranked_candidates_preserves_indexes_and_attributes_removal() {
    let mut finite0 = Gene::default();
    finite0.strategy_id = "finite-0".to_owned();
    finite0.fitness = 1.0;
    let mut sentinel = Gene::default();
    sentinel.strategy_id = "bankrupt-sentinel".to_owned();
    sentinel.fitness = f64::NEG_INFINITY;
    sentinel.max_drawdown = 1.0;
    let mut finite2 = Gene::default();
    finite2.strategy_id = "finite-2".to_owned();
    finite2.fitness = 2.0;
    let mut ranked = vec![(0, finite0), (1, sentinel), (2, finite2)];
    let removed = retain_finite_artifact_ranked_candidates_v1(&mut ranked);
    assert_eq!(removed, 1);
    assert_eq!(ranked.len(), 2);
    assert_eq!(
        (ranked[0].0, ranked[0].1.strategy_id.as_str()),
        (0, "finite-0")
    );
    assert_eq!(
        (ranked[1].0, ranked[1].1.strategy_id.as_str()),
        (2, "finite-2")
    );
    assert!(ranked.iter().all(|(_, gene)| gene.fitness.is_finite()));
}

#[test]
fn gene_artifact_metrics_reject_nonfinite_scalars_and_weights() {
    let finite = Gene::default();
    assert!(gene_artifact_metrics_finite_v1(&finite));
    let mut bad_fitness = Gene::default();
    bad_fitness.fitness = f64::NAN;
    assert!(!gene_artifact_metrics_finite_v1(&bad_fitness));
    let mut bad_weight = Gene::default();
    bad_weight.weights.push(f64::INFINITY);
    assert!(!gene_artifact_metrics_finite_v1(&bad_weight));
    let mut bad_stop = Gene::default();
    bad_stop.stop_vol_mult = f64::NEG_INFINITY;
    assert!(!gene_artifact_metrics_finite_v1(&bad_stop));
}

#[test]
fn risky_training_episodes_cover_distinct_past_windows_and_exact_latest_tail() -> Result<()> {
    let day = 86_400_000_i64;
    let timestamps = (0..=1800).map(|i| i * day).collect::<Vec<_>>();
    let windows = risky_training_episode_ranges_v1(&timestamps, 180.)?;
    assert_eq!(windows, vec![0..181, 540..721, 1080..1261, 1620..1801]);
    let latest_cutoff = timestamps[timestamps.len() - 1] - 180 * day;
    assert_eq!(
        windows[3].start,
        timestamps.partition_point(|&t| t < latest_cutoff)
    );
    assert!(windows.windows(2).all(|w| w[0].end <= w[1].start));
    assert!(risky_training_episode_ranges_v1(&timestamps[..600], 180.).is_err());
    assert!(risky_training_episode_ranges_v1(&timestamps, f64::NAN).is_err());
    let mut unordered = timestamps;
    unordered[400] = unordered[399];
    assert!(risky_training_episode_ranges_v1(&unordered, 180.).is_err());
    Ok(())
}

#[test]
fn risky_training_episode_utility_keeps_inactivity_neutral_and_refuses_corruption() -> Result<()> {
    let goal = crate::scoring::RiskyGrowthGoal {
        start_balance: 100.,
        target_balance: 50000.,
        horizon_days: 180.,
    };
    let mut metrics = [0.; 11];
    assert_eq!(
        risky_training_episode_utility_v1(&metrics, 100., 180., goal)?,
        0.
    );
    metrics[8] = 20.;
    metrics[0] = 49900.;
    metrics[3] = 0.2;
    assert_eq!(
        risky_training_episode_utility_v1(&metrics, 100., 180., goal)?,
        1.
    );
    metrics[0] = -99.999;
    metrics[3] = 0.999999;
    assert_eq!(
        risky_training_episode_utility_v1(&metrics, 100., 180., goal)?,
        -1.
    );
    metrics[0] = -100.;
    metrics[1] = f64::NEG_INFINITY;
    metrics[3] = 1.;
    assert_eq!(
        risky_training_episode_utility_v1(&metrics, 100., 180., goal)?,
        -1.
    );
    metrics[6] = f64::NAN;
    assert!(risky_training_episode_utility_v1(&metrics, 100., 180., goal).is_err());
    // One spectacular episode cannot compensate three total losses; an inactive
    // specialist is not required to show positive performance in every episode.
    assert!(([1., -1., -1., -1.].iter().sum::<f64>() / 4.) < 0.2);
    assert_eq!([1., 0., 0., 0.].iter().sum::<f64>() / 4., 0.25);
    Ok(())
}

#[test]
fn prefilter_drops_columns_that_are_missing_on_many_bars_after_warmup() {
    // A gene cannot signal on a bar where any of its columns has no value, so a
    // column that exists only on some bars silences every gene that samples it.
    use neoethos_data::core::features::{FeatureCellValidity, FeatureColumnF64};
    let n = 200usize;
    let (timestamps, ohlcv) = alternating_close_ohlcv(n);
    let column = |name: &str, valid: &dyn Fn(usize) -> bool| {
        let validity: Vec<_> = (0..n)
            .map(|i| match valid(i) {
                true => FeatureCellValidity::Valid,
                false if i < 50 => FeatureCellValidity::Warmup,
                false => FeatureCellValidity::NonFinite,
            })
            .collect();
        let values = (0..n)
            .map(|i| match validity[i].is_valid() {
                true if i % 2 == 0 => 1.0,
                true => -1.0,
                false => f64::NAN,
            })
            .collect();
        FeatureColumnF64::new(name, values, validity).expect("fixture column")
    };
    let frame = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_columns(
        timestamps,
        vec![
            column("always", &|_| true),
            column("after_warmup", &|i| i >= 50),
            column("sometimes", &|i| i % 4 < 2),
            column("smc_ob_strength", &|i| i % 4 < 2),
        ],
    )
    .expect("fixture frame");
    let (kept, census) = prefilter_features(&frame, &ohlcv, &plain_prefilter_spec(3, 0))
        .expect("prefilter succeeds");
    assert_eq!(kept.names, ["always", "after_warmup"]);
    assert_eq!(census.columns_unrankable, 2);
    assert_eq!(census.unrankable_sample, ["sometimes", "smc_ob_strength"]);
}

#[test]
fn luck_test_counts_every_scored_gene_and_refuses_without_the_record() {
    let census = |slots: u64| crate::genetic::GenerationCensusV1 {
        schema_version: 1,
        generation_evaluation_slots: slots,
        signal_screen_slots: None,
        // Re-pricing the handed-over genes is not another try.
        final_policy_replay_evaluation_slots: 200,
        total_evaluation_slots: slots + 200,
        whole_run_distinct_genomes: None,
        archive_entries: 0,
        final_population: 200,
        returned_candidates: 200,
        duplicate_handoff_entries: 0,
        weekly_vector_archive: None,
    };
    assert_eq!(luck_trial_count(Some(&census(600)), 200), Ok(600));
    assert!(luck_trial_count(None, 200).is_err());
    assert!(luck_trial_count(Some(&census(199)), 200).is_err());

    let series: Vec<Vec<f64>> = (0..20)
        .map(|k| {
            (0..48)
                .map(|m| f64::from((m * 7 + k * 3) % 11) - 4.0)
                .collect()
        })
        .collect();
    let ga = |rows: usize| -> Vec<(bool, &[f64])> {
        series
            .iter()
            .take(rows)
            .map(|row| (false, row.as_slice()))
            .collect()
    };
    let label = |census: Option<&crate::genetic::GenerationCensusV1>, trials: &[(bool, &[f64])]| {
        luck_benchmark(census, 200, trials)
            .err()
            .map(|(label, _)| label)
    };
    assert_eq!(label(None, &ga(20)), Some("luck_census_refused"));
    assert_eq!(
        label(Some(&census(600)), &ga(5)),
        Some("luck_benchmark_refused")
    );
    assert_eq!(label(Some(&census(600)), &ga(20)), None);

    // A family with too few series to measure refuses the whole test.
    let mut thin_screen = ga(20);
    thin_screen[0].0 = true;
    assert_eq!(
        label(Some(&census(600)), &thin_screen),
        Some("luck_family_refused")
    );
    // So does a family whose series are all flat.
    let flat = [0.0; 48];
    let mut flat_screen = ga(20);
    flat_screen.extend(std::iter::repeat_n((true, flat.as_slice()), 10));
    assert_eq!(
        label(Some(&census(600)), &flat_screen),
        Some("luck_family_refused")
    );
    assert_eq!(
        crate::deflated::computable_sharpes(flat_screen.iter().map(|(_, returns)| *returns)),
        20
    );
}

#[test]
fn luck_bar_is_the_highest_of_the_pool_and_each_family() {
    // The screen's Sharpes spread widely. Two hundred GA genes that all score
    // about the same shrink the pooled spread, and the bar with it.
    let wave = |shift: f64| -> Vec<f64> {
        (0..48)
            .map(|m| f64::from(m * 7 % 11) - 5.0 + shift)
            .collect()
    };
    let screen: Vec<Vec<f64>> = (0..20).map(|k| wave(f64::from(k) * 0.2 - 2.0)).collect();
    let ga: Vec<Vec<f64>> = (0..200).map(|k| wave(f64::from(k) * 0.0001)).collect();
    let mut trials: Vec<(bool, &[f64])> = Vec::new();
    trials.extend(screen.iter().map(|row| (true, row.as_slice())));
    trials.extend(ga.iter().map(|row| (false, row.as_slice())));
    let alone = |rows: &[(bool, &[f64])]| {
        crate::deflated::LuckBenchmark::from_trials(rows.iter().map(|(_, r)| *r), 600)
            .expect("benchmark")
            .expected_max_sharpe_per_period
    };
    let census = crate::genetic::GenerationCensusV1 {
        schema_version: 1,
        generation_evaluation_slots: 600,
        signal_screen_slots: Some(20),
        final_policy_replay_evaluation_slots: 0,
        total_evaluation_slots: 600,
        whole_run_distinct_genomes: None,
        archive_entries: 0,
        final_population: 220,
        returned_candidates: 220,
        duplicate_handoff_entries: 0,
        weekly_vector_archive: None,
    };
    let bars = luck_benchmark(Some(&census), 220, &trials).expect("benchmark");
    let (binding, bar) = bars.strictest();
    assert_eq!(binding, "screen");
    assert!(alone(&trials) < alone(&trials[..20]));
    assert_eq!(bar.expected_max_sharpe_per_period, alone(&trials[..20]));
    assert_eq!(bar.trials_n, 600);
}

#[test]
fn luck_test_months_exclude_every_month_the_search_trained_on() {
    let ms = |year: i32, month: u32| {
        chrono::NaiveDate::from_ymd_opt(year, month, 15)
            .expect("date")
            .and_hms_opt(12, 0, 0)
            .expect("time")
            .and_utc()
            .timestamp_millis()
    };
    let keys = crate::trial_returns::month_keys_spanning(ms(2020, 1), ms(2020, 12));
    let window = |first: i64, last: i64| crate::funnel_profile::Stage1EvaluationWindow {
        selection_rows: 100,
        start_row: 0,
        end_row_exclusive: 25,
        first_timestamp_ms: Some(first),
        last_timestamp_ms: Some(last),
    };
    // Trained on the oldest part: the partly-trained month March is excluded too.
    let oldest = window(ms(2020, 1), ms(2020, 3));
    assert_eq!(
        months_outside_training(&keys, Some(&oldest)),
        (3..12).collect::<Vec<_>>()
    );
    // Trained on the most recent part: the months before it are the unseen ones.
    let recent = window(ms(2020, 10), ms(2020, 12));
    assert_eq!(
        months_outside_training(&keys, Some(&recent)),
        (0..9).collect::<Vec<_>>()
    );
    assert!(months_outside_training(&keys, None).is_empty());
}

/// The fits the search starts from read the Stage-1 rows of the history that is
/// searched (after either row cap), and nothing outside them moves them
/// (synthetic bars).
#[test]
fn pre_search_fits_read_only_the_searched_stage1_rows() {
    const ROWS: usize = 800;
    let fits = |config: &DiscoveryConfig, size_of: &dyn Fn(usize) -> f64| {
        let (timestamps, mut ohlcv) = alternating_close_ohlcv(ROWS);
        let mut data = ndarray::Array2::<f64>::zeros((ROWS, 16));
        for row in 0..ROWS {
            let size = (1.0 + (row % 7) as f64 / 10.0) * size_of(row);
            ohlcv.high[row] = ohlcv.close[row] + size;
            ohlcv.low[row] = ohlcv.close[row] - size;
            for column in 0..16 {
                data[[row, column]] = size * (column + 1) as f64 / 20.0;
            }
        }
        let names = (0..16).map(|column| format!("f{column}")).collect();
        let features = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
            timestamps, names, data,
        )
        .expect("feature fixture");
        let rows = SearchRows::resolve(&features, &ohlcv, config, false).expect("search rows");
        let fit = rows.stage1_ohlcv();
        let ladder = crate::genetic::derive_adaptive_threshold_ladder_from_features(
            &rows.stage1_features().expect("stage-1 features"),
        )
        .expect("ladder")
        .expect("distinct levels");
        let atr = crate::stop_target::median_atr_pips(&fit.high, &fit.low, &fit.close, 0.0001, 14)
            .expect("ATR");
        (fit.timestamp.expect("timestamps"), ladder, atr)
    };
    let timestamps = alternating_close_ohlcv(ROWS).0;
    for window in [Stage1Window::Earliest, Stage1Window::MostRecent] {
        // No cap, the global cap, the per-timeframe cap: rows searched.
        for (global, per_timeframe, kept) in [(0, 0, 800), (400, 0, 400), (0, 200, 200)] {
            let mut config = DiscoveryConfig::default();
            config.max_rows = global;
            config.timeframe_label = "M1".to_string();
            config.max_rows_by_timeframe =
                std::collections::HashMap::from([("M1".to_string(), per_timeframe)]);
            config.runtime_overrides.funnel_stage1_pct = 0.25;
            config.runtime_overrides.stage1_window = window;
            let stage1 = match window {
                Stage1Window::Earliest => ROWS - kept..ROWS - kept + kept / 4,
                Stage1Window::MostRecent => ROWS - kept / 4..ROWS,
            };
            let case = format!("{window:?}, {kept} rows");
            let reference = fits(&config, &|_| 1.0);
            assert_eq!(reference.0, timestamps[stage1.clone()], "{case}");
            let outside = fits(&config, &|row| {
                if stage1.contains(&row) { 1.0 } else { 3.0 }
            });
            assert_eq!(reference, outside, "{case}");
            let inside = fits(&config, &|row| {
                if stage1.contains(&row) { 3.0 } else { 1.0 }
            });
            assert_ne!(reference.1, inside.1, "{case}: ladder");
            assert_ne!(reference.2, inside.2, "{case}: ATR");
        }
    }
}

/// The commission of a USDJPY trade is worth more pips at 180 than at 120. A
/// price after Stage 1 must not reach the labels that choose the columns.
#[test]
fn prefilter_costs_use_the_last_stage1_price() {
    let config = DiscoveryConfig {
        evaluation_symbol: "USDJPY".to_string(),
        evaluation_account_currency: "USD".to_string(),
        evaluation_spread_pips: 1.0,
        evaluation_commission_per_trade: 7.0,
        ..DiscoveryConfig::default()
    };
    let cost = |inside: f64, after: f64| {
        let (_, mut ohlcv) = alternating_close_ohlcv(800);
        ohlcv.close.fill(150.0);
        ohlcv.close[199] = inside;
        ohlcv.close[799] = after;
        stage1_prefilter_geometry(&config, &ohlcv, &(0..200)).round_trip_cost_price
    };
    assert_eq!(cost(150.0, 120.0), cost(150.0, 180.0));
    assert!(cost(120.0, 150.0) < cost(180.0, 150.0));
}

/// Bars outside Stage 1 cannot change what the single-signal screen measures,
/// and so cannot change which genes the GA breeds from (synthetic bars).
#[test]
fn signal_screen_scores_read_only_the_stage1_bars() {
    const ROWS: usize = 800;
    const STAGE1: std::ops::Range<usize> = 0..200;
    let mut config = DiscoveryConfig::default();
    config.runtime_overrides.funnel_stage1_pct = 0.25;
    config.runtime_overrides.stage1_window = Stage1Window::Earliest;
    let scores = |factor_of: &dyn Fn(usize) -> f64| {
        let (timestamps, mut ohlcv) = alternating_close_ohlcv(ROWS);
        let mut data = ndarray::Array2::<f64>::zeros((ROWS, 3));
        for row in 0..ROWS {
            let wave = ((row as f64) * 0.35).sin() * factor_of(row);
            ohlcv.close[row] = 1.10 + wave * 0.004;
            ohlcv.open[row] = ohlcv.close[row];
            ohlcv.high[row] = ohlcv.close[row] + 0.0005;
            ohlcv.low[row] = ohlcv.close[row] - 0.0005;
            for column in 0..3 {
                data[[row, column]] = wave * (column + 1) as f64;
            }
        }
        let names = (0..3).map(|column| format!("f{column}")).collect();
        let features = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
            timestamps, names, data,
        )
        .expect("feature fixture");
        let rows = SearchRows::resolve(&features, &ohlcv, &config, false).expect("search rows");
        let mut costs = EvaluationConfig::for_symbol("EURUSD", "USD", Some(1.10), None, None);
        costs.pip_value = 0.0001;
        costs.pip_value_per_lot = 10.0;
        costs.spread_pips = 1.0;
        costs.commission_per_trade = 0.0;
        costs.swap_long_pips_per_day = 0.0;
        costs.swap_short_pips_per_day = 0.0;
        costs.pnl_conversion_fee_rate = 0.0;
        crate::genetic::search_engine::evaluate_genes_test_oracle(
            &rows.stage1_features().expect("stage-1 features"),
            &rows.stage1_ohlcv(),
            &crate::genetic::signal_screen::single_signal_genes(3, &[0]),
            &costs,
        )
        .expect("scores")
    };
    let reference = scores(&|_| 1.0);
    assert_eq!(reference.len(), 24);
    assert!(reference.iter().any(|metrics| metrics[8] > 0.0), "trades");
    assert_eq!(
        reference,
        scores(&|row| if STAGE1.contains(&row) { 1.0 } else { -3.0 })
    );
    assert_ne!(
        reference,
        scores(&|row| if STAGE1.contains(&row) { -3.0 } else { 1.0 })
    );
}

/// A normalized recipe fits on the Stage-1 rows of the searched history, and a
/// run refuses a fit made for other rows (synthetic bars).
#[test]
fn normalization_fits_exactly_the_searched_stage1_rows() {
    const ROWS: usize = 800;
    let recipe = |fit: Option<std::ops::Range<usize>>| neoethos_data::FeatureBuildOptions {
        normalization_training_rows: Some(0..ROWS),
        normalization_fit_rows: fit,
        ..Default::default()
    };
    let base = (0..1_000_i64).map(|row| row * 60_000).collect::<Vec<_>>();
    let mut config = DiscoveryConfig::default();
    config.runtime_overrides.funnel_stage1_pct = 0.25;
    let fit_rows =
        |config: &DiscoveryConfig| stage1_fit_rows(&recipe(None), config, &base).expect("fit rows");
    assert_eq!(fit_rows(&config), Some(0..200));
    config.max_rows = 400;
    assert_eq!(fit_rows(&config), Some(400..500));
    let mut full = config.clone();
    full.max_rows = 0;
    full.runtime_overrides.funnel_stage1_pct = 1.0;
    assert_eq!(fit_rows(&full), None);

    let (timestamps, ohlcv) = alternating_close_ohlcv(ROWS);
    let data =
        ndarray::Array2::from_shape_fn((ROWS, 2), |(row, column)| (row % (7 + column)) as f64);
    let names = vec!["a".to_string(), "b".to_string()];
    let raw = std::sync::Arc::new(
        neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
            timestamps, names, data,
        )
        .expect("feature fixture"),
    );
    let state = raw
        .fit_normalization(400..500, false, &Default::default())
        .expect("fit");
    let frame = raw.with_fitted_normalization(&state).expect("normalized");
    let rows = SearchRows::resolve(&frame, &ohlcv, &config, false).expect("search rows");
    assert!(
        rows.check_normalization_fit(Some(&recipe(Some(400..500))))
            .is_ok()
    );
    assert!(
        rows.check_normalization_fit(Some(&recipe(Some(0..200))))
            .is_err()
    );
    // A recipe saved before the Stage-1 fit still runs; it is only reported.
    assert!(rows.check_normalization_fit(Some(&recipe(None))).is_ok());
}

#[test]
fn a_fold_is_cut_only_where_it_skips_rows() {
    assert_eq!(
        cuts_between(&[4, 5, 6, 9, 10, 20]).as_ref(),
        [false, false, false, true, false, true]
    );
    assert!(cuts_between(&[]).is_empty());
}
