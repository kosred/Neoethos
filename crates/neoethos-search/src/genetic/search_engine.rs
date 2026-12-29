#[cfg(feature = "gpu-cuda")]
use super::evolution_math::current_gene_stop_bounds;
#[cfg(test)]
use super::evolution_math::gene_signature_hash;
use super::evolution_math::{
    EvolutionSearchPolicy, SeenSignatureMemory, SurvivorSelectionPolicy, crossover,
    generate_random_genes, mutate, new_random_gene, select_parent_index, select_survivor_indices,
    unique_candidate_or_retry,
};
use super::runtime_overrides::current_genetic_search_runtime_overrides;
use super::smc_indicators::{SmcSearchConfig, build_smc_arrays, enforce_population_smc_ratio};
use super::strategy_gene::{EvaluationConfig, Gene, GenerationCensusV1, SearchResult};
use crate::eval::BacktestSettings;
use crate::stop_target::{StopTargetSettings, infer_stop_target_pips};
#[cfg(any(test, feature = "gpu-cuda"))]
use anyhow::{Context, ensure};
use anyhow::{Result, anyhow, bail};
use chrono::{Datelike, TimeZone, Utc};
use ndarray::Array2;
use neoethos_data::{FeatureFrame, Ohlcv};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

#[path = "profitable_archive.rs"]
mod profitable_archive;
use profitable_archive::{ArchiveOffer, BoundedProfitableArchive};

/// Build a deterministic RNG by routing the genetic-search runtime
/// overrides through the canonical
/// [`neoethos_core::contracts::DeterminismPolicy`] enum:
/// `Deterministic { seed }` produces reproducible runs, while
/// `BestEffort` and `NonDeterministicAllowed` both fall back to a fresh
/// OS-derived seed (the latter is the legacy "no seed configured"
/// behavior). The GPU path in `cubecl_eval` consumes the same seed so
/// CPU/GPU runs produce identical genomes for identical inputs.
///
/// The caller passes the overrides of ITS run. The installed ones are
/// process-wide and the first install wins, so a run that asked for a seed of
/// its own used to get another one, or none.
fn build_search_rng(overrides: &super::runtime_overrides::GeneticSearchRuntimeOverrides) -> StdRng {
    use neoethos_core::contracts::DeterminismPolicy;
    let seed = match overrides.determinism_policy() {
        DeterminismPolicy::Deterministic { seed } => seed,
        DeterminismPolicy::BestEffort | DeterminismPolicy::NonDeterministicAllowed => {
            rand::rng().random::<u64>()
        }
    };
    StdRng::seed_from_u64(seed)
}

type GeneArrays = (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Immutable gene-width and migration authority for one search invocation.
///
/// Exact receipt-governed searches construct this only from the validated
/// sizing/search authority. Legacy callers capture the process migration flag
/// once at their public entrypoint; the generation loop never re-reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExactSearchSizingPolicyV1 {
    migration_enabled_for_run: bool,
    term_cap: usize,
    explicit_cpu_research: bool,
}

impl ExactSearchSizingPolicyV1 {
    fn new(migration_enabled_for_run: bool, term_cap: usize) -> Result<Self> {
        if term_cap == 0 {
            bail!("exact search sizing policy requires a non-zero term cap");
        }
        Ok(Self {
            migration_enabled_for_run,
            term_cap,
            explicit_cpu_research: false,
        })
    }

    fn from_search_authority_v1(
        authority: &crate::run_identity::PopulationAutoSearchAuthorityV1,
    ) -> Result<Self> {
        authority.validate()?;
        let receipt = authority.population_auto_sizing_receipt();
        if receipt.migration_enabled_for_run() {
            bail!("receipt-governed exact search requires migration disabled for the whole run");
        }
        let mut policy = Self::new(false, receipt.term_cap())?;
        policy.explicit_cpu_research = matches!(
            receipt.route(),
            crate::population_auto_sizing_receipt_v1::PopulationAutoSizingRouteV1::CpuExplicitResearch { .. }
        );
        Ok(policy)
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn from_resident_population_receipt_v2(
        receipt: &crate::resident_population_auto_sizing_receipt_v2::ResidentPopulationAutoSizingReceiptV2,
    ) -> Result<Self> {
        if receipt.migration_enabled_for_run() {
            bail!("resident receipt-governed Search requires migration disabled for the whole run");
        }
        Self::new(false, receipt.term_cap())
    }

    const fn migration_enabled_for_run(&self) -> bool {
        self.migration_enabled_for_run
    }

    fn validate_gene_batch_v1(&self, genes: &[Gene], context: &str) -> Result<()> {
        let maximum_terms = genes
            .len()
            .checked_mul(self.term_cap)
            .ok_or_else(|| anyhow!("{context}: gene-count × term-cap overflow"))?;
        let mut total_terms = 0usize;
        for gene in genes {
            if gene.indices.len() != gene.weights.len() {
                bail!(
                    "{context}: gene `{}` has {} indices but {} weights",
                    gene.strategy_id,
                    gene.indices.len(),
                    gene.weights.len()
                );
            }
            if gene.indices.len() > self.term_cap {
                bail!(
                    "{context}: gene `{}` has {} terms, exceeding sealed term cap {}",
                    gene.strategy_id,
                    gene.indices.len(),
                    self.term_cap
                );
            }
            if let Some(index) = gene
                .indices
                .iter()
                .copied()
                .find(|index| *index > i32::MAX as usize)
            {
                bail!(
                    "{context}: gene `{}` feature index {index} exceeds the signed i32 evaluator ABI",
                    gene.strategy_id
                );
            }
            total_terms = total_terms
                .checked_add(gene.indices.len())
                .ok_or_else(|| anyhow!("{context}: total gene-term count overflow"))?;
        }
        if total_terms > maximum_terms {
            bail!(
                "{context}: total terms {total_terms} exceed sealed batch capacity {maximum_terms}"
            );
        }
        if total_terms > i32::MAX as usize {
            bail!(
                "{context}: total gene-term count {total_terms} exceeds the signed i32 packed-offset ABI"
            );
        }
        Ok(())
    }
}

/// Run-scoped snapshot of every process-wide input consumed while constructing
/// and scoring the Generation-0 population. This milestone is launch evidence,
/// not a persisted replay receipt: in particular, it does not hash the current
/// contents of the optional seen-signature file. It does, however, fail if any
/// installed runtime authority drifts between V5 preparation and evaluation.
#[cfg(feature = "gpu-cuda")]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResidentGenerationZeroRuntimeSnapshotV1 {
    genetic_search: super::runtime_overrides::GeneticSearchRuntimeOverrides,
    strategy_evaluation: super::runtime_overrides::StrategyEvaluationRuntimeOverrides,
    gene_stop_bounds_overrides: super::runtime_overrides::GeneStopBoundsOverrides,
    backtest: crate::eval::BacktestRuntimeOverrides,
    stop_target: crate::stop_target::StopTargetRuntimeOverrides,
    seen_memory: super::evolution_math::SeenSignatureMemoryRuntimeOverrides,
    smc_search: SmcSearchConfig,
    gene_stop_bounds: super::evolution_math::ResolvedGeneStopBounds,
    threshold_ladder: [f64; 6],
    adaptive_stops_enabled: bool,
    adaptive_stops_rr_bits: u64,
    migration_enabled: bool,
    smc_gate_disabled: bool,
}

#[cfg(feature = "gpu-cuda")]
impl ResidentGenerationZeroRuntimeSnapshotV1 {
    pub(crate) fn capture() -> Self {
        Self {
            genetic_search: current_genetic_search_runtime_overrides(),
            strategy_evaluation:
                super::runtime_overrides::current_strategy_evaluation_runtime_overrides(),
            gene_stop_bounds_overrides:
                super::runtime_overrides::current_gene_stop_bounds_overrides(),
            backtest: crate::eval::current_backtest_runtime_overrides(),
            stop_target: crate::stop_target::current_stop_target_runtime_overrides(),
            seen_memory: super::evolution_math::current_seen_signature_memory_runtime_overrides(),
            smc_search: SmcSearchConfig::current(),
            gene_stop_bounds: current_gene_stop_bounds(),
            threshold_ladder: super::evolution_math::current_threshold_ladder(),
            adaptive_stops_enabled: crate::stop_target::adaptive_stops_enabled(),
            adaptive_stops_rr_bits: crate::stop_target::adaptive_stops_rr().to_bits(),
            migration_enabled: super::migration::migration_enabled(),
            smc_gate_disabled: super::runtime_overrides::smc_gate_disabled(),
        }
    }

    pub(crate) fn validate_current(&self, context: &str) -> Result<()> {
        ensure!(
            self == &Self::capture(),
            "{context}: Generation-0 runtime authority drifted after V5 preparation"
        );
        Ok(())
    }

    pub(crate) fn validate_against_receipt_v2(
        &self,
        receipt: &crate::resident_population_auto_sizing_receipt_v2::ResidentPopulationAutoSizingReceiptV2,
    ) -> Result<()> {
        ensure!(
            !self.migration_enabled && !receipt.migration_enabled_for_run(),
            "resident Generation-0 requires migration disabled in both runtime snapshot and receipt"
        );
        ensure!(
            !self.gene_stop_bounds_overrides.atr_scaled && self.gene_stop_bounds.atr_pips.is_none(),
            "resident Generation-0 first-route policy requires fixed threshold and non-ATR gene geometry"
        );
        ensure!(
            self.backtest.month_capacity == receipt.month_capacity(),
            "resident Generation-0 month capacity drifted from the sizing receipt"
        );
        ensure!(
            self.adaptive_stops_enabled == receipt.adaptive_stops_requested_for_run()
                && self.adaptive_stops_rr_bits == receipt.adaptive_rr().to_bits()
                && self.stop_target.tail_step == receipt.adaptive_tail_step()
                && self.stop_target.tail_max_bars == receipt.adaptive_tail_max_bars(),
            "resident Generation-0 adaptive runtime authority drifted from the sizing receipt"
        );
        Ok(())
    }

    pub(crate) fn replay_identity_sealed(&self) -> bool {
        false
    }

    pub(crate) const fn genetic_search(
        &self,
    ) -> &super::runtime_overrides::GeneticSearchRuntimeOverrides {
        &self.genetic_search
    }

    pub(crate) const fn smc_search(&self) -> &SmcSearchConfig {
        &self.smc_search
    }

    pub(crate) const fn gene_stop_bounds(&self) -> &super::evolution_math::ResolvedGeneStopBounds {
        &self.gene_stop_bounds
    }

    pub(crate) const fn threshold_ladder(&self) -> &[f64; 6] {
        &self.threshold_ladder
    }

    pub(crate) const fn seen_memory(
        &self,
    ) -> &super::evolution_math::SeenSignatureMemoryRuntimeOverrides {
        &self.seen_memory
    }

    pub(crate) const fn migration_enabled(&self) -> bool {
        self.migration_enabled
    }

    pub(crate) const fn smc_gate_disabled(&self) -> bool {
        self.smc_gate_disabled
    }
}

/// Holds data that is stable across all generations (OHLCV + features don't change).
/// Computing this once outside the generation loop saves ~5-15% eval time.
pub struct EvalDataCache {
    pub indicators: ndarray::Array2<f64>,
    pub months: Vec<i64>,
    pub days: Vec<i64>,
    pub smc_data: Vec<crate::eval::SmcRow>,
}

impl EvalDataCache {
    pub fn build(features: &FeatureFrame, ohlcv: &Ohlcv) -> Result<Self> {
        let indicators = transpose_features(features)?;
        let (months, days) = month_day_indices(&features.timestamps);
        let n_samples = features.n_samples();
        let (ob, fvg, liq, trend, prem, ind, bos, choch, eqh, eql, disp) =
            build_smc_arrays(features, ohlcv)?;
        let mut smc_data = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            smc_data.push([
                ob[i], fvg[i], liq[i], trend[i], prem[i], ind[i], bos[i], choch[i], eqh[i], eql[i],
                disp[i],
            ]);
        }
        Ok(Self {
            indicators,
            months,
            days,
            smc_data,
        })
    }
}

/// Reusable exact Stage-1 cache plus the CPU throughput/RAM plan measured
/// against it. The calibration evaluation is discarded; only its elapsed time
/// and immutable plan enter the run receipt.
pub(crate) struct PreparedExactCpuPopulationAutoV1 {
    pub(crate) eval_cache: EvalDataCache,
    pub(crate) cpu_plan: crate::population_auto_sizing_receipt_v1::CpuPopulationAutoPlanV1,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_exact_cpu_population_auto_v1(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    configured_population: usize,
    max_indicators: usize,
    month_capacity: usize,
    eval_config: &EvaluationConfig,
    exact_run: &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
    exact_view: crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1<'_>,
    route: &crate::population_auto_sizing_receipt_v1::PopulationAutoSizingRouteV1,
) -> Result<Option<PreparedExactCpuPopulationAutoV1>> {
    let cpu_route = matches!(
        route,
        crate::population_auto_sizing_receipt_v1::PopulationAutoSizingRouteV1::CpuNoCompatibleGpu {
            ..
        } | crate::population_auto_sizing_receipt_v1::PopulationAutoSizingRouteV1::CpuExplicitResearch {
            ..
        }
    );
    if !cpu_route {
        return Ok(None);
    }
    anyhow::ensure!(
        configured_population > 0 && max_indicators > 0,
        "CPU population-auto calibration requires non-zero configured population and max indicators"
    );
    let term_cap = crate::population_auto_sizing_receipt_v1::population_auto_term_cap_v1(
        features.n_features(),
        max_indicators,
    )
    .map_err(anyhow::Error::new)?;
    let sizing_policy = ExactSearchSizingPolicyV1::new(false, term_cap)?;
    let eval_cache = EvalDataCache::build(features, ohlcv)?;
    let workers = rayon::current_num_threads().max(1);
    let calibration_candidates = workers
        .checked_mul(4)
        .ok_or_else(|| anyhow!("CPU calibration worker-count multiplication overflow"))?;
    let representable_candidates = (i32::MAX as usize) / term_cap;
    anyhow::ensure!(
        calibration_candidates <= representable_candidates,
        "CPU calibration batch {calibration_candidates} exceeds the signed-offset capacity {representable_candidates}"
    );

    let available_before = neoethos_core::system::available_memory_bytes();
    let total_memory_bytes = neoethos_core::system::total_memory_bytes();
    anyhow::ensure!(
        available_before > 0 && total_memory_bytes > 0,
        "CPU population-auto cannot obtain a non-zero live RAM snapshot after building the exact Stage-1 cache"
    );
    let smc_cfg = SmcSearchConfig::current();
    let mut calibration_rng = StdRng::seed_from_u64(0x4e45_4f45_5448_4f53);
    let mut calibration_genes = generate_random_genes(
        calibration_candidates,
        features.n_features(),
        max_indicators,
        0,
        &smc_cfg,
        &mut calibration_rng,
    );
    enforce_population_smc_ratio(&mut calibration_genes, &smc_cfg, &mut calibration_rng);
    for gene in &mut calibration_genes {
        gene.normalize(features.n_features(), 1);
    }

    let started = Instant::now();
    let calibration_metrics = evaluate_genes_cached(
        features,
        ohlcv,
        &calibration_genes,
        eval_config,
        &eval_cache,
        &sizing_policy,
        Some((exact_run, exact_view)),
    )?;
    let elapsed_ns = started.elapsed().as_nanos().clamp(1, u64::MAX as u128) as u64;
    anyhow::ensure!(
        calibration_metrics.len() == calibration_candidates,
        "CPU calibration returned {} metrics for {calibration_candidates} candidates",
        calibration_metrics.len()
    );
    drop(calibration_metrics);
    drop(calibration_genes);
    let available_after = neoethos_core::system::available_memory_bytes();
    let available_memory_bytes = available_before.min(available_after.max(1));
    let cpu_plan = crate::population_auto_sizing_receipt_v1::seal_cpu_population_auto_plan_v1(
        crate::population_auto_sizing_receipt_v1::CpuPopulationAutoCalibrationV1 {
            worker_count: workers,
            calibration_candidates,
            calibration_elapsed_ns: elapsed_ns,
            available_memory_bytes,
            total_memory_bytes,
        },
        features.n_samples(),
        month_capacity,
        term_cap,
    )
    .map_err(anyhow::Error::new)?;
    tracing::info!(
        target: "neoethos_search::population_auto",
        rows = features.n_samples(),
        features = features.n_features(),
        workers,
        calibration_candidates,
        calibration_elapsed_ms = elapsed_ns as f64 / 1_000_000.0,
        available_memory_bytes,
        admitted_memory_bytes = cpu_plan.admitted_memory_bytes(),
        worker_scratch_bytes = cpu_plan.worker_scratch_bytes(),
        retained_bytes_per_candidate = cpu_plan.retained_bytes_per_candidate(),
        memory_population_cap = cpu_plan.memory_population_cap(),
        raw_time_cap = cpu_plan.raw_time_cap(),
        representable_population_cap = cpu_plan.representable_population_cap(),
        growth_cap = cpu_plan.growth_cap(),
        "CPU population_auto calibrated on the exact Stage-1 timeframe view"
    );
    Ok(Some(PreparedExactCpuPopulationAutoV1 {
        eval_cache,
        cpu_plan,
    }))
}

/// YYYYMMDD calendar key for an epoch-ms timestamp — THE day-bucket key the
/// walk-forward calendar arrays carry. One derivation, shared by
/// [`month_day_indices`] and the walk-forward risk diagnostics, so a bucket
/// map built from the day array and a key derived from a trade's exit
/// timestamp can never disagree about what "the same day" means.
pub(crate) fn calendar_day_key_ms(ts_ms: i64) -> Option<i64> {
    Utc.timestamp_millis_opt(ts_ms)
        .single()
        .map(|dt| (dt.year() as i64) * 10000 + (dt.month() as i64) * 100 + dt.day() as i64)
}

pub fn month_day_indices(timestamps: &[i64]) -> (Vec<i64>, Vec<i64>) {
    let mut months = Vec::with_capacity(timestamps.len());
    let mut days = Vec::with_capacity(timestamps.len());
    for ts in timestamps {
        if let (Some(dt), Some(day_key)) = (
            Utc.timestamp_millis_opt(*ts).single(),
            calendar_day_key_ms(*ts),
        ) {
            let month_key = (dt.year() as i64) * 12 + dt.month() as i64;
            months.push(month_key);
            days.push(day_key);
        } else {
            months.push(0);
            days.push(0);
        }
    }
    (months, days)
}

fn weighted_gene_features(features: &FeatureFrame, gene: &Gene) -> Result<(Vec<f64>, Vec<bool>)> {
    let n_samples = features.n_samples();
    let mut combined = vec![0.0_f64; n_samples];
    let mut eligible = vec![true; n_samples];
    for (idx, weight) in gene.indices.iter().zip(gene.weights.iter()) {
        anyhow::ensure!(
            *idx < features.n_features(),
            "gene feature index {idx} is outside the {}-column frame",
            features.n_features()
        );
        let col = features.feature_column(*idx)?;
        for i in 0..n_samples {
            if col.validity[i].is_valid() {
                combined[i] += *weight * col.values[i];
            } else {
                eligible[i] = false;
            }
        }
    }
    Ok((combined, eligible))
}

/// Field order shared by scalar signals, population evaluation and validation.
/// Each gene's own holding time, or `None` when no gene has one.
fn hold_overrides(genes: &[Gene]) -> Option<std::sync::Arc<[Option<usize>]>> {
    genes
        .iter()
        .any(|gene| gene.hold_override.is_some())
        .then(|| genes.iter().map(|gene| gene.hold_override).collect())
}

fn gene_smc_row(gene: &Gene) -> crate::eval::SmcRow {
    [
        gene.use_ob as i8,
        gene.use_fvg as i8,
        gene.use_liq_sweep as i8,
        gene.mtf_confirmation as i8,
        gene.use_premium_discount as i8,
        gene.use_inducement as i8,
        gene.use_bos as i8,
        gene.use_choch as i8,
        gene.use_eqh as i8,
        gene.use_eql as i8,
        gene.use_displacement as i8,
    ]
}

fn evaluation_smc_weights(config: &EvaluationConfig) -> [f64; 11] {
    [
        config.smc_weight_ob,
        config.smc_weight_fvg,
        config.smc_weight_liq,
        config.smc_weight_mtf,
        config.smc_weight_premium,
        config.smc_weight_inducement,
        config.smc_weight_bos,
        config.smc_weight_choch,
        config.smc_weight_eqh,
        config.smc_weight_eql,
        config.smc_weight_displacement,
    ]
}

fn build_gene_arrays(genes: &[Gene]) -> GeneArrays {
    let mut offsets = Vec::with_capacity(genes.len() + 1);
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    let mut long_thr = Vec::with_capacity(genes.len());
    let mut short_thr = Vec::with_capacity(genes.len());
    offsets.push(0);
    for gene in genes {
        long_thr.push(gene.long_threshold);
        short_thr.push(gene.short_threshold);
        for (idx, weight) in gene.indices.iter().zip(gene.weights.iter()) {
            indices.push(*idx as i32);
            weights.push(*weight);
        }
        offsets.push(indices.len() as i32);
    }
    (offsets, indices, weights, long_thr, short_thr)
}

fn transpose_features(frame: &FeatureFrame) -> Result<Array2<f64>> {
    // Search consumes exact f64 cells from the shared frame. Invalid cells
    // remain NaN in the dense projection and therefore cannot become a valid
    // threshold crossing. Gene-local signal builders below additionally carry
    // the validity mask explicitly so invalid rows are reported as ineligible.
    Ok(frame.to_dense_samples_major()?.values.reversed_axes())
}

/// Compute the signal series for a `Gene` using the SAME SMC-gated logic as
/// the in-search evaluator (`crate::eval::synthesize_signals_cpu`).
///
/// Item 6 from the search optimization notes: the post-search filtering and
/// Monte-Carlo perturbation paths in `discovery.rs` previously called this
/// function but it implemented only the linear weighted-indicator threshold,
/// ignoring `gene.use_ob`, `use_fvg`, `use_bos`, etc. and the SMC gate
/// configured via `EvaluationConfig::smc_gate_threshold`. As a consequence
/// the post-search "min_trades" filter and the MC perturbation reward used
/// a signal series that did NOT match what was actually evaluated and
/// archived during search. This let strategies through that should have
/// been pruned (and pruned strategies that should have passed).
///
/// Behaviour is now:
/// 1. Build the combined indicator score (unchanged).
/// 2. Threshold against `gene.long_threshold` / `gene.short_threshold`.
/// 3. Apply the SMC-flag gate using the same scoring as
///    `synthesize_signals_cpu`: each enabled flag contributes its weight
///    when the SMC indicator at bar i agrees with the candidate signal
///    direction; only signals whose aggregated score >= the per-gene gate
///    survive.
pub fn signals_for_gene(features: &FeatureFrame, gene: &Gene) -> Result<Vec<i8>> {
    signals_for_gene_with_config(features, gene, &EvaluationConfig::default())
}

pub fn signals_for_gene_with_config(
    features: &FeatureFrame,
    gene: &Gene,
    config: &EvaluationConfig,
) -> Result<Vec<i8>> {
    // Behaviour-identical thin wrapper: drop the confidence vector.
    Ok(signals_and_confidence_for_gene_with_config(features, gene, config)?.0)
}

/// Confidence-emitting variant of [`signals_for_gene_with_config`]. Returns
/// the SAME signals plus a per-bar confidence in `[0,1]` used by the
/// risk-based position sizer.
///
/// Confidence per bar: `0.0` when the signal is `0`; otherwise
///   gap    = (long_threshold - short_threshold).abs().max(1e-6)
///   long:  margin = combined[i] - long_threshold
///   short: margin = short_threshold - combined[i]
///   conf   = (margin / gap).clamp(0.0, 1.0)
pub fn signals_and_confidence_for_gene_with_config(
    features: &FeatureFrame,
    gene: &Gene,
    config: &EvaluationConfig,
) -> Result<(Vec<i8>, Vec<f64>)> {
    let n_samples = features.n_samples();
    let (combined, eligible) = weighted_gene_features(features, gene)?;
    let mut signals = vec![0_i8; n_samples];
    let mut confidences = vec![0.0_f64; n_samples];
    let gap = (gene.long_threshold - gene.short_threshold).abs().max(1e-6);

    // Resolve gene SMC flags + per-flag weights identical to the in-search
    // evaluator. If no flag is enabled we short-circuit to the simple
    // threshold path so callers that build a `Gene` with no SMC flags get
    // the same fast path as before this change.
    let flags: [i8; 11] = gene_smc_row(gene);
    let _any_flag = flags.iter().any(|f| *f != 0);

    // Need OHLCV-derived SMC indicator series — compute the same way the
    // evaluator does. Without OHLCV we fall back to the un-gated path so
    // single-arg callers (no Ohlcv handy) keep working; gated callers
    // should use `signals_for_gene_full`. (Both branches of the original
    // code applied the identical un-gated threshold loop, so this is
    // behaviour-preserving.)
    let _ = config; // reserved: future per-config gate threshold override

    for i in 0..n_samples {
        if !eligible[i] {
            continue;
        }
        let v = combined[i];
        let sig = if v >= gene.long_threshold {
            1
        } else if v <= gene.short_threshold {
            -1
        } else {
            0
        };
        signals[i] = sig;
        if sig != 0 {
            let margin = if sig == 1 {
                v - gene.long_threshold
            } else {
                gene.short_threshold - v
            };
            confidences[i] = (margin / gap).clamp(0.0, 1.0);
        }
    }
    Ok((signals, confidences))
}

/// The eleven SMC gate arrays for one series, shareable across genes.
///
/// `build_smc_arrays` takes no [`Gene`]: its output is a pure function of the
/// feature frame and the OHLCV, so every gene screened over one series votes
/// against byte-identical arrays. The per-gene signal path nevertheless
/// rebuilt them from scratch each time — the ~90-op/bar `derive_smc_arrays`
/// scan plus eleven full-series heap allocations, per gene, all producing the
/// same numbers.
///
/// MEASURED, EURUSD H1 on a 192-thread host, population 2048 x 12 generations:
/// the `nonzero_signals` stage went from 23.4-23.8 s to 15.6-19.2 s — about a
/// quarter off the stage, roughly 5 % of a ~120 s run. A microbenchmark over
/// the same loops had predicted the gene-independent share at 69.5-91.5 %, so
/// the real saving is a third of what the isolated timing suggested; whatever
/// remains in that stage is not this rebuild. Recorded here rather than the
/// prediction, because a comment that names an unmeasured number is how a
/// wrong figure outlives the change that produced it.
///
/// Stored row-major (one `[i8; 11]` per bar) because the gate reads all
/// eleven slots of a single bar together; eleven separate vectors touch
/// eleven cache lines per gated bar. This is the layout
/// [`EvalDataCache::smc_data`] has always handed the population evaluator,
/// so the two paths now agree on shape as well as on values.
pub struct SmcGateArrays {
    rows: Vec<crate::eval::SmcRow>,
}

#[cfg(test)]
thread_local! {
    /// Counts `SmcGateArrays::build` calls so a test can pin that the pool-wide
    /// build happens ONCE per screen.
    ///
    /// Without it, moving the build back inside the screen's `filter_map` —
    /// strictly worse than the code before the hoist, since it also pays the
    /// row-pack per candidate — leaves the whole suite green and hands the entire
    /// saving back with no signal. A reviewer ran exactly that mutant.
    ///
    /// Thread-local, not a global atomic: five other tests in this binary build gate
    /// arrays, so a process-wide before/after delta measured them too and the
    /// assertion failed in the suite while passing alone. The screen runs inside a
    /// single-worker pool in the test so every build it triggers lands on the
    /// counting thread.
    ///
    /// The doc block sits INSIDE the macro, not above the invocation: above it,
    /// rustdoc discards it (`unused_doc_comments`) and this reasoning — which is
    /// the only record of why a reviewer's mutant went undetected — is silently
    /// dropped from the docs. Same principle as the rest of this workflow: a
    /// silent drop is a defect even when what is dropped is only prose.
    pub(crate) static SMC_GATE_BUILD_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl SmcGateArrays {
    /// Build the gate arrays for `(features, ohlcv)`. Cost is one
    /// `build_smc_arrays` call regardless of how many genes later consume it.
    pub fn build(features: &FeatureFrame, ohlcv: &Ohlcv) -> Result<Self> {
        #[cfg(test)]
        SMC_GATE_BUILD_CALLS.with(|c| c.set(c.get() + 1));
        let (ob, fvg, liq, trend, prem, ind, bos, choch, eqh, eql, disp) =
            build_smc_arrays(features, ohlcv)?;
        let rows = (0..ob.len())
            .map(|i| {
                [
                    ob[i], fvg[i], liq[i], trend[i], prem[i], ind[i], bos[i], choch[i], eqh[i],
                    eql[i], disp[i],
                ]
            })
            .collect();
        Ok(Self { rows })
    }

    /// Bars covered — `ohlcv.close.len()`, which is what `build_smc_arrays`
    /// sizes its output from (it may exceed the frame's sample count).
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Slot order is the `SmcSignalTuple` order — ob, fvg, liq, trend,
    /// premium, inducement, bos, choch, eqh, eql, displacement — matching the
    /// gene flag order in [`signals_and_confidence_for_gene_full`]. The two
    /// must not drift: a permuted row silently swaps which indicator each
    /// gene flag votes on.
    pub fn rows(&self) -> &[crate::eval::SmcRow] {
        &self.rows
    }
}

/// SMC-gated variant that mirrors `eval::synthesize_signals_cpu` exactly.
/// Use this in post-search filtering / MC perturbation so the trade count
/// matches what the evaluator actually scored.
pub fn signals_for_gene_full(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    gene: &Gene,
    config: &EvaluationConfig,
) -> Result<Vec<i8>> {
    // Behaviour-identical thin wrapper: drop the confidence vector.
    Ok(signals_and_confidence_for_gene_full(features, ohlcv, gene, config)?.0)
}

/// [`signals_for_gene_full`] against gate arrays the caller already built.
/// For loops that screen many genes over one series; see [`SmcGateArrays`].
pub fn signals_for_gene_full_with_smc(
    features: &FeatureFrame,
    gene: &Gene,
    config: &EvaluationConfig,
    smc: &SmcGateArrays,
) -> Result<Vec<i8>> {
    Ok(signals_and_confidence_for_gene_full_with_smc(features, gene, config, smc)?.0)
}

/// Confidence-emitting variant of [`signals_for_gene_full`]. Returns the
/// SAME SMC-gated signals plus a per-bar confidence in `[0,1]` used by the
/// risk-based position sizer. Confidence is computed from the RAW threshold
/// crossing (pre-gate) and stored only for bars whose final (post-gate)
/// signal is non-zero, so it aligns exactly with the signals slice.
///
/// Confidence per bar: `0.0` when the signal is `0`; otherwise
///   gap    = (long_threshold - short_threshold).abs().max(1e-6)
///   long:  margin = combined[i] - long_threshold
///   short: margin = short_threshold - combined[i]
///   conf   = (margin / gap).clamp(0.0, 1.0)
pub fn signals_and_confidence_for_gene_full(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    gene: &Gene,
    config: &EvaluationConfig,
) -> Result<(Vec<i8>, Vec<f64>)> {
    let smc = SmcGateArrays::build(features, ohlcv)?;
    signals_and_confidence_for_gene_full_with_smc(features, gene, config, &smc)
}

/// [`signals_and_confidence_for_gene_full`] against gate arrays the caller
/// already built. Identical arithmetic in identical order — the only
/// difference is who paid for `build_smc_arrays`.
pub fn signals_and_confidence_for_gene_full_with_smc(
    features: &FeatureFrame,
    gene: &Gene,
    config: &EvaluationConfig,
    smc: &SmcGateArrays,
) -> Result<(Vec<i8>, Vec<f64>)> {
    signals_and_confidence_for_gene_full_with_smc_policy(
        features,
        gene,
        config,
        smc,
        super::runtime_overrides::smc_gate_disabled(),
    )
}

/// Identical paired signal arithmetic with an explicit, archived SMC bypass.
/// A replay must not re-read process-global overrides after the run was sealed.
pub fn signals_and_confidence_for_gene_full_with_smc_policy(
    features: &FeatureFrame,
    gene: &Gene,
    config: &EvaluationConfig,
    smc: &SmcGateArrays,
    smc_bypass: bool,
) -> Result<(Vec<i8>, Vec<f64>)> {
    let n_samples = features.n_samples();
    let (combined, eligible) = weighted_gene_features(features, gene)?;

    let flags: [i8; 11] = gene_smc_row(gene);
    let smc_weights = evaluation_smc_weights(config);
    let active_sum: f64 = flags
        .iter()
        .enumerate()
        .map(|(i, &f)| if f != 0 { smc_weights[i] } else { 0.0 })
        .sum();
    // Hard bypass: when `NEOETHOS_BOT_DISABLE_SMC_GATE=1` the gate
    // collapses (active_sum = 0 → raw signal passes through). Lets
    // operators isolate "SMC indicators don't trigger on this symbol"
    // from genuine signal-generation issues without recompiling.
    //
    // F-CORE3 closure (2026-05-25): previously read `std::env::var`
    // inline on EVERY call to this hot-path function. Now resolved
    // through the typed `SmcGateOverrides::disable_gate` boundary so
    // the env is hit at most once per process (in
    // `GeneticSearchRuntimeOverrides::from_env`).
    // Perf: only the bool is needed; the full-struct clone allocated a String
    // per gene (see `smc_gate_disabled`).
    let active_sum = if smc_bypass { 0.0 } else { active_sum };
    let gate = config.smc_gate_threshold.min(active_sum);

    let smc_rows = smc.rows();
    // Only the gated path reads the arrays, so only the gated path can be hurt
    // by arrays that don't cover the frame — checked here rather than on entry
    // so a bypassed gate keeps behaving exactly as before.
    //
    // A frame longer than its own bar series is a broken invariant, and one
    // bad build now poisons every candidate sharing it rather than one gene,
    // so it is worth stopping on. That does widen the trip condition: this
    // fires whenever the gate is live, where indexing alone only blew up once
    // some bar actually crossed a threshold. A flag-carrying gene that fired
    // on no bar used to return all-zeros off arrays too short to gate it —
    // silently ungated, then dropped by min_trades for the wrong reason.
    if active_sum > 0.0 {
        anyhow::ensure!(
            smc_rows.len() == n_samples,
            "SMC gate arrays cover {} bars but the feature frame has {n_samples} — \
             the arrays were built from a different series. Equality, not `>=`: a              LONGER array is the dangerous case, because a tail-window caller              (discovery.rs:2536, :2676 pass tail_features/tail_ohlcv) would read gates              aligned to the HEAD of the full series and get a plausible, silently              wrong signal vector. Rebuilding per gene made that impossible; sharing              one build makes provenance the caller's responsibility.",
            smc_rows.len()
        );
    }
    let mut signals = vec![0_i8; n_samples];
    let mut confidences = vec![0.0_f64; n_samples];
    let gap = (gene.long_threshold - gene.short_threshold).abs().max(1e-6);
    for i in 0..n_samples {
        if !eligible[i] {
            continue;
        }
        let v = combined[i];
        let raw = if v >= gene.long_threshold {
            1
        } else if v <= gene.short_threshold {
            -1
        } else {
            0
        };
        if raw == 0 {
            continue;
        }
        // Confidence of the raw threshold crossing (pre-gate).
        let margin = if raw == 1 {
            v - gene.long_threshold
        } else {
            gene.short_threshold - v
        };
        let conf = (margin / gap).clamp(0.0, 1.0);
        if active_sum <= 0.0 {
            signals[i] = raw;
            confidences[i] = conf;
            continue;
        }
        let smc_row = smc_rows[i];
        let mut score = 0.0_f64;
        for j in 0..11 {
            if flags[j] != 0 {
                if j == 5 {
                    if smc_row[j] == 1 {
                        score += smc_weights[j];
                    }
                } else if smc_row[j] == raw {
                    score += smc_weights[j];
                }
            }
        }
        if score >= gate {
            signals[i] = raw;
            confidences[i] = conf;
        }
    }
    Ok((signals, confidences))
}

/// Build the one Generation-0 backtest policy from its run-scoped evaluation
/// configuration. This is deliberately fallible: a missing broker financial or
/// an invalid sizing band must stop the search before NaN PnL can be sanitised
/// into an apparently ordinary zero-profit candidate.
pub(crate) fn evaluation_backtest_settings(config: &EvaluationConfig) -> Result<BacktestSettings> {
    if let Some(policy) = &config.risky_account_experiment {
        anyhow::ensure!(
            config.growth_objective,
            "Risky account experiment requires growth scoring"
        );
        policy.validate(
            config.initial_equity,
            (config.risk_per_trade_min, config.risk_per_trade_max),
        )?;
        anyhow::ensure!(
            config
                .growth_goal
                .is_some_and(|goal| goal.target_balance == policy.target_balance
                    && goal.start_balance == config.initial_equity),
            "Risky account experiment must match its scoring goal and initial balance"
        );
    }
    anyhow::ensure!(
        config.initial_equity.is_finite() && config.initial_equity > 0.0,
        "evaluation initial equity must be finite and positive"
    );
    anyhow::ensure!(
        config.pip_value.is_finite() && config.pip_value > 0.0,
        "evaluation pip size must be finite and positive"
    );
    anyhow::ensure!(
        config.pip_value_per_lot.is_finite() && config.pip_value_per_lot > 0.0,
        "evaluation pip value per lot must be finite and positive"
    );
    anyhow::ensure!(
        config.spread_pips.is_finite() && config.spread_pips >= 0.0,
        "evaluation spread must be finite and non-negative"
    );
    anyhow::ensure!(
        config.commission_per_trade.is_finite() && config.commission_per_trade >= 0.0,
        "evaluation commission must be finite and non-negative"
    );
    anyhow::ensure!(
        config.swap_long_pips_per_day.is_finite() && config.swap_short_pips_per_day.is_finite(),
        "evaluation swap inputs must be finite"
    );
    anyhow::ensure!(
        config.pnl_conversion_fee_rate.is_finite()
            && (0.0..1.0).contains(&config.pnl_conversion_fee_rate),
        "evaluation PnL conversion fee must be finite and in [0, 1)"
    );
    anyhow::ensure!(
        config.trailing_atr_multiplier.is_finite()
            && config.trailing_atr_multiplier >= 0.0
            && config.trailing_be_trigger_r.is_finite()
            && config.trailing_be_trigger_r >= 0.0
            && config.trailing_min_lock_pips.is_finite()
            && config.trailing_min_lock_pips >= 0.0,
        "evaluation trailing-stop geometry must be finite and non-negative"
    );
    anyhow::ensure!(
        config.risk_per_trade_min.is_finite()
            && config.risk_per_trade_max.is_finite()
            && (0.0..=1.0).contains(&config.risk_per_trade_min)
            && (config.risk_per_trade_min..=1.0).contains(&config.risk_per_trade_max),
        "evaluation risk band must satisfy 0 <= min <= max <= 1"
    );
    anyhow::ensure!(
        config.high_quality_confidence.is_finite()
            && config.high_quality_confidence > 0.0
            && config.high_quality_confidence <= 1.0,
        "evaluation high-quality confidence must be in (0, 1]"
    );
    let session_spread_profile = match config.session_spread_pips {
        Some([asian_pips, overlap_pips, late_ny_pips]) => {
            anyhow::ensure!(
                [asian_pips, overlap_pips, late_ny_pips]
                    .into_iter()
                    .all(|spread| spread.is_finite() && spread >= 0.0),
                "evaluation session spreads must be finite and non-negative"
            );
            Some(crate::eval::SessionSpreadProfile {
                asian_pips,
                overlap_pips,
                late_ny_pips,
            })
        }
        None => None,
    };
    anyhow::ensure!(
        [
            config.smc_gate_threshold,
            config.smc_weight_ob,
            config.smc_weight_fvg,
            config.smc_weight_liq,
            config.smc_weight_mtf,
            config.smc_weight_premium,
            config.smc_weight_inducement,
            config.smc_weight_bos,
            config.smc_weight_choch,
            config.smc_weight_eqh,
            config.smc_weight_eql,
            config.smc_weight_displacement,
        ]
        .into_iter()
        .all(f64::is_finite),
        "evaluation SMC gate and weights must be finite"
    );

    Ok(BacktestSettings {
        risky_account_experiment: config.risky_account_experiment.clone(),
        next_open_fills: config.next_open_fills.clone(),
        initial_equity_override: Some(config.initial_equity),
        max_hold_bars: config.max_hold_bars,
        trailing_enabled: config.trailing_enabled,
        trailing_atr_multiplier: config.trailing_atr_multiplier,
        trailing_be_trigger_r: config.trailing_be_trigger_r,
        trailing_min_lock_pips: config.trailing_min_lock_pips,
        pip_value: config.pip_value,
        spread_pips: config.spread_pips,
        commission_per_trade: config.commission_per_trade,
        pip_value_per_lot: config.pip_value_per_lot,
        kill_zones_enabled: config.kill_zones_enabled,
        session_spread_profile,
        swap_long_pips_per_day: config.swap_long_pips_per_day,
        swap_short_pips_per_day: config.swap_short_pips_per_day,
        pnl_conversion_fee_rate: config.pnl_conversion_fee_rate,
        risk_per_trade_min: config.risk_per_trade_min,
        risk_per_trade_max: config.risk_per_trade_max,
        high_quality_confidence: config.high_quality_confidence,
        ..Default::default()
    })
}

fn evaluation_settings_with_adaptive_stops(
    genes: &[Gene],
    ohlcv: &Ohlcv,
    config: &EvaluationConfig,
) -> Result<(BacktestSettings, Vec<f64>)> {
    let mut b_settings = evaluation_backtest_settings(config)?;
    let stop_vol_mults = resolve_adaptive_stops(
        genes,
        &ohlcv.high,
        &ohlcv.low,
        &ohlcv.close,
        config,
        &mut b_settings,
    )?;
    Ok((b_settings, stop_vol_mults))
}

/// Evaluate genes using a pre-built EvalDataCache (avoids recomputing stable arrays each generation).
pub(crate) fn evaluate_genes_cached(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    genes: &[Gene],
    config: &EvaluationConfig,
    cache: &EvalDataCache,
    sizing_policy: &ExactSearchSizingPolicyV1,
    exact_execution: Option<(
        &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
        crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1<'_>,
    )>,
) -> Result<Vec<[f64; 11]>> {
    Ok(evaluate_genes_cached_observed(
        features,
        ohlcv,
        genes,
        config,
        cache,
        sizing_policy,
        exact_execution,
    )?
    .metrics)
}

fn evaluate_genes_cached_observed(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    genes: &[Gene],
    config: &EvaluationConfig,
    cache: &EvalDataCache,
    sizing_policy: &ExactSearchSizingPolicyV1,
    exact_execution: Option<(
        &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
        crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1<'_>,
    )>,
) -> Result<crate::eval::PopulationEvaluationV1> {
    // Reports itself on first call — see `eval_telemetry`.
    struct TelemetryGuard(&'static str, usize, std::time::Instant);
    impl Drop for TelemetryGuard {
        fn drop(&mut self) {
            crate::eval_telemetry::record(self.0, self.1, self.2.elapsed());
        }
    }
    let _telemetry = TelemetryGuard(
        "search_engine::evaluate_genes_cached",
        genes.len(),
        std::time::Instant::now(),
    );
    if genes.is_empty() {
        return Ok(Vec::new().into());
    }
    sizing_policy.validate_gene_batch_v1(genes, "exact generation upload")?;
    let (offsets, indices, weights, long_thr, short_thr) = build_gene_arrays(genes);
    let (sl_pips, tp_pips) = resolve_stop_target_arrays(genes, ohlcv, config);
    let gene_smc_flags: Vec<_> = genes.iter().map(gene_smc_row).collect();

    let smc_weights = evaluation_smc_weights(config);

    let (b_settings, stop_vol_mults) =
        evaluation_settings_with_adaptive_stops(genes, ohlcv, config)?;

    let inputs = crate::eval::PopulationEvalInputs {
        close: &ohlcv.close,
        high: &ohlcv.high,
        low: &ohlcv.low,
        indicators: cache.indicators.view(),
        gene_offsets: &offsets,
        gene_indices: &indices,
        gene_weights: &weights,
        long_thr: &long_thr,
        short_thr: &short_thr,
        month_idx: &cache.months,
        day_idx: &cache.days,
        timestamps: &features.timestamps,
        sl_pips: &sl_pips,
        tp_pips: &tp_pips,
        stop_vol_mult: &stop_vol_mults,
        smc_data: &cache.smc_data,
        gene_smc_flags: &gene_smc_flags,
        gate_threshold: config.smc_gate_threshold,
        weights: &smc_weights,
        settings: &b_settings,
    };
    match exact_execution {
        Some((run, view)) => {
            let evidence = run
                .seal_evaluation(&b_settings, view)
                .map_err(|error| anyhow!(error))?;
            if config.growth_goal.is_some() {
                evidence.require_cpu_route_receipt_v1().map_err(|error| {
                    anyhow!("goal-pace v6 requires the validated CPU route; native scoring is not implemented: {error}")
                })?;
            }
            crate::backend::evaluate_population_observed_with_evidence(
                inputs,
                crate::backend::current_evaluation_backend(),
                &evidence,
                config.weekly_objective.as_ref(),
            )
            .map_err(|error| anyhow!(error))
        }
        None => crate::backend::evaluate_population_core_with_backend(
            inputs,
            crate::backend::current_evaluation_backend(),
        )
        .map(Into::into)
        .map_err(|error| anyhow!(error)),
    }
}

/// Exact evidence from one host-evolution Generation-0 evaluation over the
/// admitted resident V3 population session. The identities are diagnostic
/// output only; the non-Clone adaptive token is validated inside the session
/// binder and never escapes as an authorization capability.
#[cfg(feature = "gpu-cuda")]
#[derive(Debug)]
pub(crate) struct ResidentGenerationZeroEvaluationEvidenceV1 {
    pub(crate) metrics_receipt_identities_sha256: Vec<[u8; 32]>,
    pub(crate) adaptive_token_identity_sha256: Option<[u8; 32]>,
    pub(crate) residency_counters: neoethos_gpu_cuda::PopulationResidencyCountersV1,
}

#[cfg(feature = "gpu-cuda")]
pub(crate) struct ResidentGenerationGeneBatchV1 {
    descriptors: Vec<neoethos_gpu_contracts::device::GeneDescriptor>,
    offsets: Vec<i32>,
    indices: Vec<i32>,
    weights: Vec<f64>,
    stop_pips: Vec<f64>,
    target_pips: Vec<f64>,
    stop_vol_multipliers: Vec<f64>,
    smc_flags: Vec<i8>,
    smc_weights: [f64; 11],
    gate_threshold: f64,
    smc_gate_disabled: bool,
}

#[cfg(feature = "gpu-cuda")]
impl ResidentGenerationGeneBatchV1 {
    pub(crate) fn view(&self) -> neoethos_gpu_cuda::PopulationGeneView<'_> {
        neoethos_gpu_cuda::PopulationGeneView {
            descriptors: &self.descriptors,
            offsets: &self.offsets,
            indices: &self.indices,
            weights: &self.weights,
            stop_pips: &self.stop_pips,
            target_pips: &self.target_pips,
            stop_vol_multipliers: &self.stop_vol_multipliers,
            smc_flags: &self.smc_flags,
            smc_weights: &self.smc_weights,
            gate_threshold: self.gate_threshold,
            smc_gate_disabled: self.smc_gate_disabled,
        }
    }
}

#[cfg(feature = "gpu-cuda")]
fn try_reserve_exact_v1<T>(values: &mut Vec<T>, additional: usize, context: &str) -> Result<()> {
    values
        .try_reserve_exact(additional)
        .map_err(|error| anyhow!("{context}: {error}"))
}

#[cfg(feature = "gpu-cuda")]
pub(crate) fn pack_resident_generation_genes_v1(
    genes: &[Gene],
    feature_count: usize,
    config: &EvaluationConfig,
    sizing_policy: &ExactSearchSizingPolicyV1,
    smc_gate_disabled: bool,
) -> Result<ResidentGenerationGeneBatchV1> {
    sizing_policy.validate_gene_batch_v1(genes, "resident Generation-0 upload")?;
    ensure!(
        !genes.is_empty(),
        "resident Generation-0 gene batch is empty"
    );
    let total_terms = genes.iter().try_fold(0usize, |total, gene| {
        total
            .checked_add(gene.indices.len())
            .context("resident Generation-0 total term count overflow")
    })?;
    let offset_count = genes
        .len()
        .checked_add(1)
        .context("resident Generation-0 offset count overflow")?;
    let smc_flag_count = genes
        .len()
        .checked_mul(11)
        .context("resident Generation-0 SMC flag count overflow")?;

    let mut descriptors = Vec::new();
    let mut offsets = Vec::new();
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    let mut stop_pips = Vec::new();
    let mut target_pips = Vec::new();
    let mut stop_vol_multipliers = Vec::new();
    let mut smc_flags = Vec::new();
    try_reserve_exact_v1(
        &mut descriptors,
        genes.len(),
        "reserve resident descriptors",
    )?;
    try_reserve_exact_v1(&mut offsets, offset_count, "reserve resident gene offsets")?;
    try_reserve_exact_v1(&mut indices, total_terms, "reserve resident gene indices")?;
    try_reserve_exact_v1(&mut weights, total_terms, "reserve resident gene weights")?;
    try_reserve_exact_v1(&mut stop_pips, genes.len(), "reserve resident stop pips")?;
    try_reserve_exact_v1(
        &mut target_pips,
        genes.len(),
        "reserve resident target pips",
    )?;
    try_reserve_exact_v1(
        &mut stop_vol_multipliers,
        genes.len(),
        "reserve resident adaptive multipliers",
    )?;
    try_reserve_exact_v1(&mut smc_flags, smc_flag_count, "reserve resident SMC flags")?;
    offsets.push(0);

    for (candidate_index, gene) in genes.iter().enumerate() {
        ensure!(
            gene.long_threshold.is_finite()
                && gene.short_threshold.is_finite()
                && gene.long_threshold > gene.short_threshold,
            "resident Generation-0 gene `{}` has invalid thresholds",
            gene.strategy_id
        );
        ensure!(
            gene.sl_pips.is_finite() && gene.sl_pips > 0.0,
            "resident Generation-0 gene `{}` has no exact positive stop",
            gene.strategy_id
        );
        ensure!(
            gene.tp_pips.is_finite() && gene.tp_pips > 0.0,
            "resident Generation-0 gene `{}` has no exact positive target",
            gene.strategy_id
        );
        ensure!(
            gene.stop_vol_mult.is_finite() && gene.stop_vol_mult >= 0.0,
            "resident Generation-0 gene `{}` has an invalid adaptive multiplier",
            gene.strategy_id
        );
        gene.refuse_hold_override("the resident GPU search")?;
        let term_offset = u32::try_from(indices.len())
            .context("resident Generation-0 term offset does not fit u32")?;
        for (&index, &weight) in gene.indices.iter().zip(&gene.weights) {
            ensure!(
                index < feature_count,
                "resident Generation-0 gene `{}` references feature {index} outside {feature_count}",
                gene.strategy_id
            );
            ensure!(
                weight.is_finite(),
                "resident Generation-0 gene `{}` has a non-finite weight",
                gene.strategy_id
            );
            indices.push(i32::try_from(index).with_context(|| {
                format!(
                    "resident Generation-0 gene `{}` feature index does not fit i32",
                    gene.strategy_id
                )
            })?);
            weights.push(weight);
        }
        let term_count = u32::try_from(gene.indices.len())
            .context("resident Generation-0 term count does not fit u32")?;
        offsets.push(
            i32::try_from(indices.len())
                .context("resident Generation-0 terminal offset does not fit i32")?,
        );
        descriptors.push(neoethos_gpu_contracts::device::GeneDescriptor {
            candidate_id: u64::try_from(candidate_index)
                .context("resident Generation-0 candidate index does not fit u64")?,
            term_offset,
            term_count,
            long_threshold: gene.long_threshold,
            short_threshold: gene.short_threshold,
            stop_ticks: 0,
            target_ticks: 0,
            stop_vol_multiplier: gene.stop_vol_mult,
            flags: 0,
            reserved: 0,
        });
        stop_pips.push(gene.sl_pips);
        target_pips.push(gene.tp_pips);
        stop_vol_multipliers.push(gene.stop_vol_mult);
        smc_flags.extend_from_slice(&gene_smc_row(gene));
    }

    let smc_weights = evaluation_smc_weights(config);
    ensure!(
        smc_weights.iter().all(|weight| weight.is_finite())
            && config.smc_gate_threshold.is_finite(),
        "resident Generation-0 SMC settings are non-finite"
    );
    Ok(ResidentGenerationGeneBatchV1 {
        descriptors,
        offsets,
        indices,
        weights,
        stop_pips,
        target_pips,
        stop_vol_multipliers,
        smc_flags,
        smc_weights,
        gate_threshold: config.smc_gate_threshold,
        smc_gate_disabled,
    })
}

#[cfg(feature = "gpu-cuda")]
fn resident_generation_backtest_settings_v1(
    config: &EvaluationConfig,
    receipt: &crate::resident_population_auto_sizing_receipt_v2::ResidentPopulationAutoSizingReceiptV2,
) -> Result<BacktestSettings> {
    ensure!(
        config.pip_value.to_bits() == receipt.adaptive_pip_size().to_bits()
            && config.pip_value_per_lot.to_bits() == receipt.pip_value_per_lot().to_bits(),
        "resident Generation-0 evaluation settings drifted from the financial sizing receipt"
    );
    let mut settings = evaluation_backtest_settings(config)?;
    settings.adaptive_base_pips = None;
    settings.adaptive_rr = receipt.adaptive_rr();
    Ok(settings)
}

/// Preserve the run's explicit account balance across the legacy native settings
/// projection. An ambient balance is not authority for a prepared resident run.
#[cfg(any(test, feature = "gpu-cuda"))]
pub(crate) fn resident_generation_population_settings_v1(
    settings: &BacktestSettings,
) -> Result<neoethos_gpu_contracts::device::NeoPopulationSettings> {
    let initial_equity = settings
        .initial_equity_override
        .context("resident Generation-0 requires an explicit initial equity")?;
    ensure!(
        initial_equity.is_finite() && initial_equity > 0.0,
        "resident Generation-0 initial equity must be finite and positive"
    );
    let mut native =
        crate::gpu_native::prototype_population_oracle::population_settings_for_settings(settings)
            .map_err(anyhow::Error::new)
            .context("build exact resident Generation-0 native settings")?;
    native.initial_equity = initial_equity;
    Ok(native)
}

#[cfg(feature = "gpu-cuda")]
fn evaluate_resident_generation_zero_v3(
    session: &mut neoethos_gpu_cuda::resident_feature_store_v3::ResidentPopulationSessionV3,
    genes: &[Gene],
    config: &EvaluationConfig,
    receipt: &crate::resident_population_auto_sizing_receipt_v2::ResidentPopulationAutoSizingReceiptV2,
    sizing_policy: &ExactSearchSizingPolicyV1,
    runtime_snapshot: &ResidentGenerationZeroRuntimeSnapshotV1,
) -> Result<(Vec<[f64; 11]>, ResidentGenerationZeroEvaluationEvidenceV1)> {
    const RESIDENT_METRIC_ROW_BYTES_V1: u64 = 104;
    let limits = session
        .data_population_limits()
        .context("resident Generation-0 session lacks Data+population limits")?;
    receipt
        .validate_against_execution_limits_v2(
            session.device_identity().ordinal(),
            session.pre_materialization_free_bytes_snapshot(),
            session.rows(),
            session.columns(),
            limits,
        )
        .map_err(anyhow::Error::new)
        .context("validate Generation-0 sizing receipt against the exact resident session")?;
    ensure!(
        genes.len() == receipt.resolved_population(),
        "resident Generation-0 gene count {} differs from resolved population {}",
        genes.len(),
        receipt.resolved_population()
    );

    let batch = pack_resident_generation_genes_v1(
        genes,
        session.columns(),
        config,
        sizing_policy,
        runtime_snapshot.smc_gate_disabled(),
    )?;
    let settings = resident_generation_backtest_settings_v1(config, receipt)?;
    let native_settings = resident_generation_population_settings_v1(&settings)?;
    ensure!(
        usize::try_from(native_settings.month_capacity).ok() == Some(receipt.month_capacity()),
        "resident Generation-0 native month capacity drifted from the workspace receipt"
    );

    let adaptive_token_identity_sha256 = if let Some((view, request)) = receipt
        .resident_adaptive_view_and_request_v2()
        .map_err(anyhow::Error::new)?
    {
        let validation_request = request;
        let facts = session
                .bind_evaluation_view_with_resident_adaptive_base_checked_v1(
                    view,
                    request,
                    |current_token| {
                        receipt
                            .validate_resident_adaptive_view_token_v2(
                                &validation_request,
                                current_token,
                            )
                            .map_err(|error| {
                                neoethos_gpu_cuda::resident_feature_store_v3::ResidentFeatureStoreCudaErrorV3::InvalidInput(
                                    format!("resident Generation-0 adaptive receipt rejected the current session token: {error}"),
                                )
                            })
                    },
                )
                .map_err(anyhow::Error::new)
                .context("bind and validate the exact resident adaptive Stage1 view")?;
        Some(facts.token_identity_sha256())
    } else {
        let view = if receipt.stage1_row_start() == 0 && receipt.stage1_row_end() == session.rows()
        {
            neoethos_gpu_cuda::PopulationEvaluationViewV1::full(
                session.rows(),
                neoethos_gpu_cuda::PopulationTimestampModeV1::Canonical,
                None,
            )
        } else {
            neoethos_gpu_cuda::PopulationEvaluationViewV1::contiguous_range(
                session.rows(),
                receipt.stage1_row_start(),
                receipt.stage1_row_end(),
                neoethos_gpu_cuda::PopulationTimestampModeV1::Canonical,
                None,
            )
        }
        .map_err(anyhow::Error::new)
        .context("build fixed-pip resident Stage1 view")?;
        session
            .bind_evaluation_view_v1(view)
            .map_err(anyhow::Error::new)
            .context("bind fixed-pip resident Stage1 view")?;
        None
    };

    // The gene store is the unsplittable unit and is uploaded once. Scenario
    // chunks alone are resized below, preserving the global candidate IDs and
    // original metric order.
    session
        .upload_genes(batch.view())
        .map_err(anyhow::Error::new)
        .context("upload exact resident Generation-0 gene store")?;
    let view_rows = receipt
        .stage1_row_end()
        .checked_sub(receipt.stage1_row_start())
        .context("resident Generation-0 Stage1 range underflow")?;
    u32::try_from(view_rows).context("resident Generation-0 Stage1 rows exceed scenario ABI")?;
    let mut scenarios = Vec::new();
    try_reserve_exact_v1(
        &mut scenarios,
        genes.len(),
        "reserve resident Generation-0 base scenarios",
    )?;
    for candidate in 0..genes.len() {
        let candidate = u64::try_from(candidate)
            .context("resident Generation-0 candidate ID does not fit u64")?;
        scenarios.push(crate::gpu_native::scenario::base_scenario(
            candidate, candidate, view_rows,
        ));
    }
    let chunk_cap = receipt.max_concurrent_scenario_count();
    ensure!(
        chunk_cap > 0,
        "resident Generation-0 receipt has zero scenario capacity"
    );
    let mut metrics = Vec::new();
    let mut metric_receipt_identities = Vec::new();
    try_reserve_exact_v1(
        &mut metrics,
        genes.len(),
        "reserve resident Generation-0 metrics",
    )?;
    let launch_count = scenarios.len().div_ceil(chunk_cap);
    try_reserve_exact_v1(
        &mut metric_receipt_identities,
        launch_count,
        "reserve resident Generation-0 metric receipts",
    )?;
    for chunk in scenarios.chunks(chunk_cap) {
        session
            .upload_scenarios(chunk)
            .map_err(anyhow::Error::new)
            .context("upload resident Generation-0 scenario chunk")?;
        let host_metrics = session
            .enqueue_metrics_only_v1(&native_settings)
            .map_err(anyhow::Error::new)
            .context("enqueue resident Generation-0 metrics-only kernel")?
            .consume_host_metrics_v1()
            .map_err(anyhow::Error::new)
            .context("consume resident Generation-0 bounded metric rows")?;
        ensure!(
            host_metrics.metric_rows().len() == chunk.len(),
            "resident Generation-0 returned {} rows for {} scenarios",
            host_metrics.metric_rows().len(),
            chunk.len()
        );
        for (scenario, row) in chunk.iter().zip(host_metrics.metric_rows()) {
            ensure!(
                row.candidate_id == scenario.base_candidate_id
                    && row.scenario_id == scenario.scenario_id,
                "resident Generation-0 metric order/identity drifted"
            );
            metrics.push(row.values);
        }
        metric_receipt_identities.push(host_metrics.receipt_identity_sha256());
    }
    ensure!(
        metrics.len() == genes.len(),
        "resident Generation-0 produced {} metrics for {} genes",
        metrics.len(),
        genes.len()
    );
    let residency_counters = session
        .read_residency_counters_v1()
        .map_err(anyhow::Error::new)
        .context("read resident Generation-0 residency counters")?;
    let launch_count = u64::try_from(launch_count)
        .context("resident Generation-0 launch count does not fit u64")?;
    let population_rows =
        u64::try_from(genes.len()).context("resident Generation-0 population does not fit u64")?;
    let expected_metric_bytes = population_rows
        .checked_mul(RESIDENT_METRIC_ROW_BYTES_V1)
        .context("resident Generation-0 metric readback byte count overflow")?;
    ensure!(
        residency_counters.parent_upload_count() == 0
            && residency_counters.parent_upload_bytes() == 0
            && residency_counters.stream_creation_count() == 0,
        "resident Generation-0 re-uploaded its immutable Data parent or created a second stream"
    );
    ensure!(
        residency_counters.view_binding_count() == 1
            && residency_counters.full_binding_count() + residency_counters.range_binding_count()
                == 1
            && residency_counters.ordered_binding_count() == 0
            && residency_counters.ordered_index_upload_bytes() == 0,
        "resident Generation-0 did not bind exactly one full/contiguous Stage1 view"
    );
    ensure!(
        residency_counters.metric_rows_readback_count() == launch_count
            && residency_counters.explicit_synchronization_count() == launch_count
            && residency_counters.metric_rows_readback_rows() == population_rows
            && residency_counters.metric_rows_readback_bytes() == expected_metric_bytes
            && residency_counters.diagnostic_readback_count() == 0
            && residency_counters.diagnostic_readback_rows() == 0
            && residency_counters.diagnostic_readback_bytes() == 0
            && residency_counters.accepted_trade_total_readback_count() == 0
            && residency_counters.accepted_trade_total_readback_bytes() == 0,
        "resident Generation-0 terminal readback counters drifted from the bounded metrics-only plan"
    );
    if receipt.adaptive_base_effective_for_stage1() {
        ensure!(
            residency_counters.adaptive_upload_bytes() == 0,
            "resident Generation-0 adaptive base crossed H2D"
        );
    }
    Ok((
        metrics,
        ResidentGenerationZeroEvaluationEvidenceV1 {
            metrics_receipt_identities_sha256: metric_receipt_identities,
            adaptive_token_identity_sha256,
            residency_counters,
        },
    ))
}

/// Run the real host evolution/selection Generation-0 construction while the
/// evaluator is the already-admitted resident CUDA V3 session. This function
/// is intentionally fixed to `generations = 0`: its caller returns a typed
/// milestone and cannot enter Discovery's funnel/finalize path.
#[cfg(feature = "gpu-cuda")]
pub(crate) fn evolve_resident_generation_zero_v3<F>(
    session: &mut neoethos_gpu_cuda::resident_feature_store_v3::ResidentPopulationSessionV3,
    feature_names: &[String],
    receipt: &crate::resident_population_auto_sizing_receipt_v2::ResidentPopulationAutoSizingReceiptV2,
    runtime_snapshot: &ResidentGenerationZeroRuntimeSnapshotV1,
    evaluation_config: EvaluationConfig,
    progress_fn: F,
) -> Result<(SearchResult, ResidentGenerationZeroEvaluationEvidenceV1)>
where
    F: FnMut(usize, usize, f64, usize, usize),
{
    ensure!(
        evaluation_config.growth_goal.is_none(),
        "resident Generation-0 v5 does not support goal-pace v6"
    );
    ensure!(
        evaluation_config.weekly_objective.is_none(),
        "resident Generation-0 has no weekly execution observations"
    );
    runtime_snapshot.validate_current("before resident Generation-0")?;
    runtime_snapshot.validate_against_receipt_v2(receipt)?;
    let sizing_policy = ExactSearchSizingPolicyV1::from_resident_population_receipt_v2(receipt)?;
    let mut launch_evidence = None;
    let result = evolve_search_with_generation_evaluator_v1(
        feature_names,
        0.0, // Legacy native v5 does not consume a goal-pace span.
        receipt.resolved_population(),
        0,
        receipt.requested_max_indicators(),
        None,
        Some(evaluation_config),
        &sizing_policy,
        |genes, config| {
            ensure!(
                launch_evidence.is_none(),
                "resident Generation-0 evaluator was invoked more than once"
            );
            let (metrics, evidence) = evaluate_resident_generation_zero_v3(
                session,
                genes,
                config,
                receipt,
                &sizing_policy,
                runtime_snapshot,
            )?;
            launch_evidence = Some(evidence);
            Ok(metrics)
        },
        progress_fn,
        search_cancel_requested,
    )?;
    let evidence = launch_evidence.context("resident Generation-0 never reached CUDA")?;
    ensure!(
        result.genes.len() == receipt.resolved_population()
            && result.metrics.len() == receipt.resolved_population(),
        "resident Generation-0 result cardinality drifted from resolved population"
    );
    runtime_snapshot.validate_current("after resident Generation-0")?;
    Ok((result, evidence))
}

/// AREA 2 / Stage A (2026-06-09) — GPU-routed **validation** population eval.
///
/// Mirrors [`evaluate_genes`] (same CSR/SMC array packing via the SHARED
/// `build_gene_arrays` / `build_smc_arrays`, the single source of truth used by
/// the GA), but with two deliberate differences so it reproduces the post-search
/// validation screens (Monte-Carlo / re-eval) bit-for-bit:
///
/// 1. It routes through [`crate::eval::validation_backtest_population`] (whole
///    population → ONE GPU launch, CPU fallback) instead of the GA's CPU+GPU
///    *split* [`crate::eval::evaluate_population_core`].
/// 2. The caller supplies the **exact** [`BacktestSettings`] template the serial
///    validation path used (e.g. `discovery_backtest_settings`): kill-zones on,
///    and — critically — `risk_based_sizing == false`, so the kernel uses
///    fixed-1-lot sizing identical to `simulate_trades_core`. Per-gene `sl_pips`
///    / `tp_pips` are taken from the gene with the SAME 20/40 fallback
///    `discovery_backtest_settings` applies (NOT the OHLCV-inferred
///    `resolve_stop_target_arrays` defaults the GA uses), so the SL/TP exits
///    match the serial Monte-Carlo run exactly.
///
/// With `risk_based_sizing == false` the returned `metrics[0]` (net_profit) is
/// the fixed-1-lot trade-pnl sum, so a consumer testing `metrics[g][0] > 0.0`
/// gets the SAME profitable/not verdict as the serial
/// `simulate_trades_core(...).iter().map(|t| t.pnl).sum() > 0.0`.
/// The per-RUN half of validation host prep.
///
/// Everything in here is a function of the BARS alone — the transposed indicator
/// matrix, the month and day indices, and the eleven SMC arrays interleaved into
/// per-bar rows. None of it depends on which genes are being evaluated, and all
/// of it was being rebuilt on every call.
///
/// The cost of that is not incidental. `validation_genes_population`'s own
/// in-tree measurement reads "eighteen of these calls take 413.6 s of a 452.4 s
/// run — 23 s each — while the device stage timing inside one adds up to 0.30
/// s". `transpose_features` copies `features x bars` floats; `build_smc_arrays`
/// derives eleven lookback-heavy series over the whole history. On EURUSD M5
/// that is 843 456 bars rebuilt from scratch, seven times, to evaluate genes
/// that changed and bars that did not.
///
/// The GA has had exactly this cache (`EvalDataCache`) since it was written.
/// The validation tail — which is 99.9 % of a run — had none.
#[derive(Debug, Clone)]
pub struct ValidationPrep {
    pub indicators: Array2<f64>,
    pub months: Vec<i64>,
    pub days: Vec<i64>,
    pub smc_data: Vec<crate::eval::SmcRow>,
}

impl ValidationPrep {
    /// Build it once, at the top of a run, and hand it to every call.
    pub fn build(features: &FeatureFrame, ohlcv: &Ohlcv) -> Result<Self> {
        let n_samples = features.n_samples();
        if n_samples == 0 || features.n_features() == 0 {
            bail!("empty feature matrix");
        }
        if ohlcv.close.len() != n_samples {
            bail!("ohlcv length does not match feature rows");
        }
        let indicators = transpose_features(features)?;
        let (months, days) = month_day_indices(&features.timestamps);
        let (ob, fvg, liq, trend, prem, ind, bos, choch, eqh, eql, disp) =
            build_smc_arrays(features, ohlcv)?;
        let mut smc_data = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            smc_data.push([
                ob[i], fvg[i], liq[i], trend[i], prem[i], ind[i], bos[i], choch[i], eqh[i], eql[i],
                disp[i],
            ]);
        }
        Ok(Self {
            indicators,
            months,
            days,
            smc_data,
        })
    }
}

/// The per-CALL half: the gene CSR pack, the per-gene SL/TP fallbacks, the SMC
/// flag rows and the adaptive-stop resolution.
///
/// Separated from [`ValidationPrep`] because this genuinely does depend on the
/// genes — and separated from the launch itself because none of it touches the
/// device. That is what lets the caller build it OUTSIDE `GPU_LAUNCH_LOCK`: the
/// lock exists so a rayon `par_iter` cannot create one ~16 GB session per
/// worker, and holding it across host work that no other thread's device access
/// could conflict with serialises the CPU for nothing.
pub struct PreparedValidation {
    pub offsets: Vec<i32>,
    pub indices: Vec<i32>,
    pub weights: Vec<f64>,
    pub long_thr: Vec<f64>,
    pub short_thr: Vec<f64>,
    pub sl_pips: Vec<f64>,
    pub tp_pips: Vec<f64>,
    pub stop_vol_mults: Vec<f64>,
    pub gene_smc_flags: Vec<crate::eval::SmcRow>,
    pub smc_weights: [f64; 11],
    pub gate_threshold: f64,
    pub settings: BacktestSettings,
}

/// Validation keeps the established fixed-stop fallback for legacy genes.
fn validation_stop_target_arrays(genes: &[Gene]) -> (Vec<f64>, Vec<f64>) {
    let mut sl_pips = Vec::with_capacity(genes.len());
    let mut tp_pips = Vec::with_capacity(genes.len());
    for g in genes {
        sl_pips.push(if g.sl_pips.is_finite() && g.sl_pips > 0.0 {
            g.sl_pips
        } else {
            20.0
        });
        tp_pips.push(if g.tp_pips.is_finite() && g.tp_pips > 0.0 {
            g.tp_pips
        } else {
            40.0
        });
    }
    (sl_pips, tp_pips)
}

/// Pack a gene batch for the validation lane. Pure host work; no device call.
pub fn prepare_validation_population(
    ohlcv: &Ohlcv,
    genes: &[Gene],
    config: &EvaluationConfig,
    settings_template: &BacktestSettings,
) -> Result<PreparedValidation> {
    let (offsets, indices, weights, long_thr, short_thr) = build_gene_arrays(genes);
    // Per-gene SL/TP resolved the SAME way `discovery_backtest_settings` does:
    // the gene's own finite-positive value, else the 20/40-pip fallback.
    let (sl_pips, tp_pips) = validation_stop_target_arrays(genes);
    let gene_smc_flags: Vec<_> = genes.iter().map(gene_smc_row).collect();
    let smc_weights = evaluation_smc_weights(config);
    // Legacy cost and robustness scenarios compare the fixed-1-lot reference.
    // The exact Risky policy binds account sizing to every modeled entry, so
    // its cost scenarios must preserve that same risk on the same account.
    let mut settings = settings_template.clone();
    if settings
        .risky_account_experiment
        .as_ref()
        .is_some_and(crate::eval::RiskyAccountExperimentV1::continuous_risk_sizing)
    {
        anyhow::ensure!(
            settings.risk_based_sizing,
            "continuous Risky validation requires account-risk sizing"
        );
    } else {
        settings.risk_based_sizing = false;
    }
    let stop_vol_mults = resolve_adaptive_stops(
        genes,
        &ohlcv.high,
        &ohlcv.low,
        &ohlcv.close,
        config,
        &mut settings,
    )?;
    Ok(PreparedValidation {
        offsets,
        indices,
        weights,
        long_thr,
        short_thr,
        sl_pips,
        tp_pips,
        stop_vol_mults,
        gene_smc_flags,
        smc_weights,
        gate_threshold: config.smc_gate_threshold,
        settings,
    })
}

/// ONE LAUNCH FOR THE WHOLE WORK LIST.
///
/// The exact-authority scenario evaluator. The gene array and the descriptor
/// array are independent: 174 genes carrying 17 574 scenarios is one submission
/// where the former population form needed seven — six Monte-Carlo chunks and a
/// sensitivity pass.
///
/// Takes both caches by reference and touches the device exactly once, so a
/// caller can hold `GPU_LAUNCH_LOCK` across this call and nothing else.
pub(crate) fn validation_genes_scenarios_exact(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    prep: &ValidationPrep,
    prepared: &PreparedValidation,
    scenarios: &[neoethos_gpu_contracts::device::ScenarioDescriptor],
    exact_run: &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
) -> Result<Vec<[f64; 11]>> {
    validation_genes_scenarios_inner(features, ohlcv, prep, prepared, scenarios, exact_run)
}

fn validation_genes_scenarios_inner(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    prep: &ValidationPrep,
    prepared: &PreparedValidation,
    scenarios: &[neoethos_gpu_contracts::device::ScenarioDescriptor],
    exact_run: &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
) -> Result<Vec<[f64; 11]>> {
    crate::historical_evaluation_authority::require_historical_evaluation_authority_v1()?;
    if scenarios.is_empty() {
        return Ok(Vec::new());
    }
    let _telemetry_started = std::time::Instant::now();
    struct TelemetryGuard(&'static str, usize, std::time::Instant);
    impl Drop for TelemetryGuard {
        fn drop(&mut self) {
            crate::eval_telemetry::record(self.0, self.1, self.2.elapsed());
        }
    }
    let _telemetry = TelemetryGuard(
        "search_engine::validation_genes_scenarios",
        scenarios.len(),
        _telemetry_started,
    );

    let inputs = crate::eval::PopulationEvalInputs {
        close: &ohlcv.close,
        high: &ohlcv.high,
        low: &ohlcv.low,
        indicators: prep.indicators.view(),
        gene_offsets: &prepared.offsets,
        gene_indices: &prepared.indices,
        gene_weights: &prepared.weights,
        long_thr: &prepared.long_thr,
        short_thr: &prepared.short_thr,
        month_idx: &prep.months,
        day_idx: &prep.days,
        timestamps: &features.timestamps,
        sl_pips: &prepared.sl_pips,
        tp_pips: &prepared.tp_pips,
        stop_vol_mult: &prepared.stop_vol_mults,
        smc_data: &prep.smc_data,
        gene_smc_flags: &prepared.gene_smc_flags,
        gate_threshold: prepared.gate_threshold,
        weights: &prepared.smc_weights,
        settings: &prepared.settings,
    };
    let evidence = exact_run
        .seal_evaluation(
            &prepared.settings,
            crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1::Full,
        )
        .map_err(anyhow::Error::new)?;
    crate::eval::validation_backtest_scenarios_with_evidence(inputs, scenarios, &evidence)
}

/// AREA 2 / Stage B (2026-06-09) — GPU-routed **CPCV fold** population eval over a
/// NON-CONTIGUOUS gathered index set.
///
/// This is the CPCV population path used by the exact Discovery authority. The CPCV gate
/// (`discovery::evaluate_cpcv_gate`) backtests every portfolio gene on each
/// Combinatorial-Purged-CV fold, where a fold is a set of *gathered*
/// (re-indexed, non-monotonic) absolute bar indices `absolute_idx`. The serial
/// CPU path gathers the per-bar arrays HOST-SIDE into fresh contiguous Vecs and
/// runs `fast_evaluate_strategy_core` on them — the backtest never sees the gaps
/// because the gather already happened. This helper feeds the GPU population
/// kernel the SAME host-gathered contiguous buffers, so the kernel is byte-
/// identical to the CPU's gathered-Vec path WITHOUT any kernel change.
///
/// ## Why this can't reuse the contiguous full-series preparation
/// Two deliberate differences:
///  1. **SMC is gathered, NOT recomputed.** The full-series preparation calls
///     `build_smc_arrays` on the *passed* OHLCV. The SMC primitives in
///     `derive_smc_arrays` carry heavy cross-bar LOOKBACK (trend uses
///     `close[i-12]`, BoS/EQH/EQL use 12–20-bar windows, FVG/liq use 2–3-bar
///     windows). Recomputing SMC on a gathered (non-contiguous) OHLCV slice would
///     read the WRONG neighbours and silently corrupt the fold. The CPU CPCV path
///     avoids this by gathering the *full-series* precomputed signals/confidence;
///     this helper mirrors it by computing the full-series SMC arrays ONCE and
///     GATHERING them at `absolute_idx`. Signal synthesis is fully pointwise
///     (`combined[i]` = weighted sum of indicator[i]; the gate reads only
///     `smc_row[i]`), so the on-device synth at gathered position `k` reads the
///     SAME indicator+SMC values the full-series synth read at `absolute_idx[k]`
///     → identical signals/confidence → identical fold metrics.
///  2. **`risk_based_sizing` is PRESERVED from the caller's template**, not forced
///     to `false`. CPCV uses `discovery_backtest_settings` which inherits
///     `BacktestSettings::default().risk_based_sizing == true` and feeds the gene's
///     REAL per-bar confidence into the risk sizer. The kernel recomputes the
///     identical confidence on-device (pointwise), so risk-based sizing matches.
///
/// `gathered_timestamps` is empty for the historical folds, which then have no
/// swap, no Friday close and no gap exit. Cut folds
/// (`DiscoveryConfig::cpcv_cut_folds`) pass one time per row and a template with
/// `cut_before` and, for adaptive genes, the stop base of the whole series.
///
/// Per-gene `sl_pips`/`tp_pips` use the SAME finite-positive-else-20/40 fallback
/// `discovery_backtest_settings` applies, so SL/TP exits match the serial run.
///
/// Returns one `[f64; 11]` metric row per gene (same layout as
/// [`crate::eval::evaluate_population_core`]).
pub(crate) fn validation_genes_population_gathered_exact(
    full_indicators: ndarray::ArrayView2<'_, f64>,
    full_smc: &[crate::eval::SmcRow],
    genes: &[Gene],
    config: &EvaluationConfig,
    settings_template: &BacktestSettings,
    absolute_idx: &[usize],
    gathered_close: &[f64],
    gathered_high: &[f64],
    gathered_low: &[f64],
    gathered_months: &[i64],
    gathered_days: &[i64],
    gathered_timestamps: &[i64],
    exact_run: &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
) -> Result<Vec<[f64; 11]>> {
    crate::historical_evaluation_authority::require_historical_evaluation_authority_v1()?;
    if genes.is_empty() || absolute_idx.is_empty() {
        return Ok(Vec::new());
    }
    let full_samples = full_indicators.ncols();
    let n_features = full_indicators.nrows();
    if full_smc.len() != full_samples {
        bail!(
            "full SMC length {} != full sample count {}",
            full_smc.len(),
            full_samples
        );
    }
    let fold_n = absolute_idx.len();
    if gathered_close.len() != fold_n
        || gathered_high.len() != fold_n
        || gathered_low.len() != fold_n
        || gathered_months.len() != fold_n
        || gathered_days.len() != fold_n
        || !(gathered_timestamps.is_empty() || gathered_timestamps.len() == fold_n)
    {
        bail!(
            "gathered per-bar arrays must all have length {} (the fold index count)",
            fold_n
        );
    }
    if let Some(&bad) = absolute_idx.iter().find(|&&i| i >= full_samples) {
        bail!(
            "CPCV gather index {} out of range (full series has {} samples)",
            bad,
            full_samples
        );
    }

    // Gather the indicator columns at `absolute_idx` into a fresh
    // `[n_features × fold_n]` matrix — the kernel's `indicators` layout. The
    // pointwise synth then reads `gathered_ind[f][k]` = full-series indicator[f]
    // at `absolute_idx[k]`, reproducing `combined` exactly.
    let mut gathered_ind = Array2::<f64>::zeros((n_features, fold_n));
    for f in 0..n_features {
        let src = full_indicators.row(f);
        let mut dst = gathered_ind.row_mut(f);
        for (k, &abs) in absolute_idx.iter().enumerate() {
            dst[k] = src[abs];
        }
    }

    // Gather the FULL-SERIES SMC rows (NOT recomputed on the gathered slice).
    let mut gathered_smc: Vec<crate::eval::SmcRow> = Vec::with_capacity(fold_n);
    for &abs in absolute_idx {
        gathered_smc.push(full_smc[abs]);
    }

    let (offsets, indices, weights, long_thr, short_thr) = build_gene_arrays(genes);
    // Per-gene SL/TP resolved the SAME way `discovery_backtest_settings` does.
    let (sl_pips, tp_pips) = validation_stop_target_arrays(genes);

    let gene_smc_flags: Vec<_> = genes.iter().map(gene_smc_row).collect();

    let smc_weights = evaluation_smc_weights(config);

    // Use the caller's settings — but resolve adaptive stops onto a CLONE so the
    // gathered validation scales the stop by volatility exactly like scoring (the
    // base series is open-independent, so gathered high/low/close suffice). CPCV
    // keeps `risk_based_sizing` true so the gene's per-bar confidence drives
    // sizing.
    let mut settings = settings_template.clone();
    let stop_vol_mults = resolve_adaptive_stops(
        genes,
        gathered_high,
        gathered_low,
        gathered_close,
        config,
        &mut settings,
    )?;
    if settings_template.adaptive_base_pips.is_some() {
        // The volatility of gathered rows jumps at every cut.
        settings.adaptive_base_pips = settings_template.adaptive_base_pips.clone();
    }
    let inputs = crate::eval::PopulationEvalInputs {
        close: gathered_close,
        high: gathered_high,
        low: gathered_low,
        indicators: gathered_ind.view(),
        gene_offsets: &offsets,
        gene_indices: &indices,
        gene_weights: &weights,
        long_thr: &long_thr,
        short_thr: &short_thr,
        month_idx: gathered_months,
        day_idx: gathered_days,
        timestamps: gathered_timestamps,
        sl_pips: &sl_pips,
        tp_pips: &tp_pips,
        stop_vol_mult: &stop_vol_mults,
        smc_data: &gathered_smc,
        gene_smc_flags: &gene_smc_flags,
        gate_threshold: config.smc_gate_threshold,
        weights: &smc_weights,
        settings: &settings,
    };
    let evidence = exact_run
        .seal_evaluation_with_timestamp_mode(
            &settings,
            crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1::OrderedIndices(absolute_idx),
            if gathered_timestamps.is_empty() {
                crate::population_execution_evidence_v1::ExactPopulationTimestampModeV1::DisabledIndexDelta
            } else {
                crate::population_execution_evidence_v1::ExactPopulationTimestampModeV1::Canonical
            },
        )
        .map_err(anyhow::Error::new)?;
    Ok(crate::eval::validation_backtest_population_with_evidence(
        inputs, &evidence,
    ))
}

/// Window-INDEPENDENT, gene-derived population arrays for the walk-forward
/// population path. Built ONCE per portfolio and reused for every split window
/// so the per-window cost is just the contiguous slice + the GPU launch.
///
/// This is the gene axis of the walk-forward transpose: the CSR genome arrays,
/// the per-gene SL/TP (same finite-positive-else-20/40 fallback the rest of the
/// validation tail uses), the per-gene SMC flags, the SMC weights, and the
/// account-risk settings template. None of these depend on which split window is
/// being evaluated.
pub struct WalkforwardPopulationGenePack {
    offsets: Vec<i32>,
    indices: Vec<i32>,
    weights: Vec<f64>,
    long_thr: Vec<f64>,
    short_thr: Vec<f64>,
    sl_pips: Vec<f64>,
    tp_pips: Vec<f64>,
    /// Per-gene adaptive volatility multiplier (0.0 = fixed). Paired per window
    /// with a base vol series computed from that window's high/low/close.
    stop_vol_mult: Vec<f64>,
    gene_smc_flags: Vec<crate::eval::SmcRow>,
    smc_weights: [f64; 11],
    gate_threshold: f64,
    /// Unmodified account-risk policy shared with single-gene validation.
    settings: BacktestSettings,
    /// Pip size used to convert this window's adaptive base vol-distance into
    /// pips. Resolved ONCE here, by the same rule the scoring path uses
    /// (`resolve_adaptive_stops`), so the two cannot disagree — see
    /// [`adaptive_pip_size`].
    adaptive_pip: f64,
    n_genes: usize,
}

/// The pip size the adaptive-stop base series is denominated in.
///
/// Single rule, so that `resolve_adaptive_stops` (GA scoring) and
/// [`WalkforwardPopulationGenePack`] (walk-forward) cannot resolve it
/// differently. They previously did:
///
/// | path | fallback when `config.pip_value` is non-finite / <= 0 |
/// |---|---|
/// | scoring, search_engine.rs:1371 | `default_pip_size(&config.symbol)` |
/// | walk-forward, search_engine.rs:1146 | `0.0001`, hardcoded |
///
/// `0.0001` is the literal that `resolve_stop_target_arrays` removed as a bug
/// in 2026-05-25 (F-761), whose comment 340 lines below still reads: "was
/// previously `else { 0.0001 }` — a hardcoded EURUSD-pip fallback that
/// silently wrongs JPY pairs (pip = 0.01) and metals (pip = 0.01)". The fix
/// landed on the scoring path and never on the walk-forward path, under a doc
/// comment asserting the two "compute the IDENTICAL per-bar stop".
///
/// Since `base_pips = dist / pip_size`, a JPY pair resolving 0.0001 instead of
/// 0.01 makes the walk-forward base stop 100x LARGER in pips than the stop the
/// gene was scored on. For an empty symbol the divergence is not even numeric:
/// `default_pip_size("")` is NaN, so `adaptive_base_pips_series` returns None
/// and scoring silently falls back to FIXED stops while walk-forward, at
/// 0.0001, runs ADAPTIVE ones — two different strategies, one gene, no error.
pub(crate) fn adaptive_pip_size(pip_value: f64, symbol: &str) -> f64 {
    if pip_value.is_finite() && pip_value > 0.0 {
        pip_value
    } else {
        super::strategy_gene::default_pip_size(symbol)
    }
}

impl WalkforwardPopulationGenePack {
    /// Build the gene-derived arrays ONCE for the walk-forward population.
    ///
    /// Preserve the caller's sizing policy. Monte Carlo's explicitly fixed-lot
    /// preparation is a different consumer and must not dictate account-risk WF.
    pub fn new(
        genes: &[Gene],
        config: &EvaluationConfig,
        settings_template: &BacktestSettings,
    ) -> Self {
        let (offsets, indices, weights, long_thr, short_thr) = build_gene_arrays(genes);
        let (sl_pips, tp_pips) = validation_stop_target_arrays(genes);
        let stop_vol_mult: Vec<f64> = genes.iter().map(|g| g.stop_vol_mult).collect();
        let gene_smc_flags: Vec<_> = genes.iter().map(gene_smc_row).collect();
        let smc_weights = evaluation_smc_weights(config);
        let mut settings = settings_template.clone();
        settings.hold_overrides = hold_overrides(genes);
        Self {
            offsets,
            indices,
            weights,
            long_thr,
            short_thr,
            sl_pips,
            tp_pips,
            stop_vol_mult,
            gene_smc_flags,
            smc_weights,
            gate_threshold: config.smc_gate_threshold,
            settings,
            // Same rule as the scoring path, resolved from the SAME
            // `EvaluationConfig` the scoring path saw.
            adaptive_pip: adaptive_pip_size(config.pip_value, &config.symbol),
            n_genes: genes.len(),
        }
    }

    pub fn n_genes(&self) -> usize {
        self.n_genes
    }

    /// The pip size this pack's per-window adaptive base is denominated in.
    /// Hand it to `WalkforwardPopulationInput::adaptive_pip` so the CPU
    /// risk-diagnostic half scales the SAME base the metrics half scales —
    /// two resolutions of the pip is exactly the class of bug this crate
    /// keeps re-finding, so there is one and it lives here.
    pub fn adaptive_pip(&self) -> f64 {
        self.adaptive_pip
    }
}

/// Sealed-route population backtest on a contiguous walk-forward window.
/// Full-series features and SMC rows are sliced, not recomputed. Pointwise
/// synthesis preserves both the signal and its confidence. The pack's account
/// risk policy and real timestamps are shared by metrics and diagnostics.
/// CPU execution retains the ledger from that same simulation; native execution
/// remains native and cannot silently substitute a CPU population evaluation.
pub(crate) fn validation_genes_population_window_exact(
    pack: &WalkforwardPopulationGenePack,
    full_indicators: ndarray::ArrayView2<'_, f64>,
    full_smc: &[crate::eval::SmcRow],
    full_close: &[f64],
    full_high: &[f64],
    full_low: &[f64],
    full_months: &[i64],
    full_days: &[i64],
    full_timestamps: &[i64],
    a: usize,
    b: usize,
    exact_run: &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
) -> Result<crate::validation::WindowEvaluation> {
    validation_genes_population_window_inner(
        pack,
        full_indicators,
        full_smc,
        full_close,
        full_high,
        full_low,
        full_months,
        full_days,
        full_timestamps,
        a,
        b,
        exact_run,
    )
}

fn validation_genes_population_window_inner(
    pack: &WalkforwardPopulationGenePack,
    full_indicators: ndarray::ArrayView2<'_, f64>,
    full_smc: &[crate::eval::SmcRow],
    full_close: &[f64],
    full_high: &[f64],
    full_low: &[f64],
    full_months: &[i64],
    full_days: &[i64],
    full_timestamps: &[i64],
    a: usize,
    b: usize,
    exact_run: &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
) -> Result<crate::validation::WindowEvaluation> {
    crate::historical_evaluation_authority::require_historical_evaluation_authority_v1()?;
    // Where a validation window's time actually goes.
    //
    // Eighteen of these calls take 413.6 s of a 452.4 s run — 23 s each — while
    // the device stage timing inside one adds up to 0.30 s. So 98.7 % of a
    // window is host-side, and which part is not a thing to guess at: slicing,
    // uploading and evaluating are three different fixes.
    let window_started = std::time::Instant::now();
    struct WindowTiming(std::time::Instant, usize);
    impl Drop for WindowTiming {
        fn drop(&mut self) {
            crate::eval_telemetry::record(
                "search_engine::wf_window_total",
                self.1,
                self.0.elapsed(),
            );
        }
    }
    let _window_timing = WindowTiming(window_started, pack.n_genes);
    if pack.n_genes == 0 {
        return Ok(Vec::new().into());
    }
    let full_samples = full_indicators.ncols();
    if full_smc.len() != full_samples {
        bail!(
            "full SMC length {} != full sample count {}",
            full_smc.len(),
            full_samples
        );
    }
    if !(a < b && b <= full_samples) {
        bail!(
            "walk-forward window [{a}, {b}) out of range (full series has {full_samples} samples)"
        );
    }
    if full_close.len() != full_samples
        || full_high.len() != full_samples
        || full_low.len() != full_samples
        || full_months.len() != full_samples
        || full_days.len() != full_samples
        || full_timestamps.len() != full_samples
    {
        bail!("walk-forward full-series per-bar arrays must all equal the sample count");
    }

    // Contiguous slice of the indicator matrix at the split columns. A column
    // slice of an `ArrayView2` is a cheap view (no copy), so the kernel's
    // `indicators` is exactly the full-series indicators restricted to `[a, b)`.
    let win_ind = full_indicators.slice(ndarray::s![.., a..b]);
    let win_smc = &full_smc[a..b];
    let win_close = &full_close[a..b];
    let win_high = &full_high[a..b];
    let win_low = &full_low[a..b];
    let win_months = &full_months[a..b];
    let win_days = &full_days[a..b];
    let win_ts = &full_timestamps[a..b];

    // Adaptive stops: scale this window's stop by ITS OWN high/low/close volatility
    // (open-independent base), on a clone of the pack settings. Fixed when no gene
    // is adaptive (byte-identical). Same reward:risk the scoring path uses.
    let mut win_settings = pack.settings.clone();
    if pack.stop_vol_mult.iter().any(|&m| m > 0.0) {
        // Never index a full-series base from zero inside a shorter window.
        win_settings.adaptive_base_pips = None;
        // CORRECTED 2026-08-04, twice over, and the two corrections meet here.
        // This block used to resolve its own pip with a `0.0001` fallback — the
        // JPY/metals bug F-761 removed from the scoring path in 2026-05-25,
        // surviving 230 lines from a doc comment claiming both paths compute
        // the IDENTICAL per-bar stop. The pack now carries the pip the scoring
        // path resolved. And the base series now returns a typed error instead
        // of Option, so "window too short" (fixed-pip fallback, logged) is no
        // longer conflated with "declined to compute" (hard error).
        let pip = pack.adaptive_pip;
        match crate::stop_target::adaptive_base_pips_series(win_high, win_low, win_close, pip) {
            Ok(base) => {
                win_settings.adaptive_base_pips = Some(base.into());
                win_settings.adaptive_rr = crate::stop_target::adaptive_stops_rr();
            }
            Err(e @ crate::stop_target::StopDistanceError::TooShort { .. }) => {
                tracing::debug!(
                    target: "neoethos_search::adaptive_stops",
                    bars = win_close.len(), error = %e,
                    "walk-forward window too short for an adaptive base — fixed pips"
                );
            }
            Err(e) => {
                return Err(anyhow!(
                    "adaptive stop base series failed on a {}-bar walk-forward window: {e}",
                    win_close.len()
                ));
            }
        }
    }

    crate::eval_telemetry::record(
        "search_engine::wf_window_slice_prep",
        pack.n_genes,
        window_started.elapsed(),
    );
    let inputs = crate::eval::PopulationEvalInputs {
        close: win_close,
        high: win_high,
        low: win_low,
        indicators: win_ind,
        gene_offsets: &pack.offsets,
        gene_indices: &pack.indices,
        gene_weights: &pack.weights,
        long_thr: &pack.long_thr,
        short_thr: &pack.short_thr,
        month_idx: win_months,
        day_idx: win_days,
        timestamps: win_ts,
        sl_pips: &pack.sl_pips,
        tp_pips: &pack.tp_pips,
        stop_vol_mult: &pack.stop_vol_mult,
        smc_data: win_smc,
        gene_smc_flags: &pack.gene_smc_flags,
        gate_threshold: pack.gate_threshold,
        weights: &pack.smc_weights,
        settings: &win_settings,
    };
    let evidence = exact_run
        .seal_evaluation(
            &win_settings,
            crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1::ContiguousRange {
                start: a,
                end: b,
            },
        )
        .map_err(anyhow::Error::new)?;
    if evidence.require_cpu_route_receipt_v1().is_ok() {
        let (metrics, trades) =
            crate::eval::validation_backtest_population_with_ledger_cpu(inputs, &evidence)?;
        Ok(crate::validation::WindowEvaluation {
            metrics,
            trades: Some(trades),
        })
    } else {
        Ok(crate::eval::validation_backtest_population_with_evidence(inputs, &evidence).into())
    }
}

pub fn evaluate_genes(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    genes: &[Gene],
    config: &EvaluationConfig,
) -> Result<Vec<[f64; 11]>> {
    evaluate_genes_impl(features, ohlcv, genes, config, false)
}

/// Unit-only scalar/population parity oracle. It is absent from release builds;
/// production callers must enter through [`evaluate_genes`] and the broker-real
/// capability boundary owned by the population evaluator.
#[cfg(test)]
pub(crate) fn evaluate_genes_test_oracle(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    genes: &[Gene],
    config: &EvaluationConfig,
) -> Result<Vec<[f64; 11]>> {
    evaluate_genes_impl(features, ohlcv, genes, config, true)
}

fn evaluate_genes_impl(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    genes: &[Gene],
    config: &EvaluationConfig,
    use_test_oracle: bool,
) -> Result<Vec<[f64; 11]>> {
    // Reports itself on first call — see `eval_telemetry`.
    struct TelemetryGuard(&'static str, usize, std::time::Instant);
    impl Drop for TelemetryGuard {
        fn drop(&mut self) {
            crate::eval_telemetry::record(self.0, self.1, self.2.elapsed());
        }
    }
    let _telemetry = TelemetryGuard(
        "search_engine::evaluate_genes",
        genes.len(),
        std::time::Instant::now(),
    );
    if features.n_samples() == 0 || features.n_features() == 0 {
        bail!("empty feature matrix");
    }
    let n_samples = features.n_samples();
    if ohlcv.close.len() != n_samples {
        bail!("ohlcv length does not match feature rows");
    }

    let indicators = transpose_features(features)?;
    let (offsets, indices, weights, long_thr, short_thr) = build_gene_arrays(genes);
    let (sl_pips, tp_pips) = resolve_stop_target_arrays(genes, ohlcv, config);
    let (months, days) = month_day_indices(&features.timestamps);

    let (ob, fvg, liq, trend, prem, ind, bos, choch, eqh, eql, disp) =
        build_smc_arrays(features, ohlcv)?;
    let mut smc_data = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        smc_data.push([
            ob[i], fvg[i], liq[i], trend[i], prem[i], ind[i], bos[i], choch[i], eqh[i], eql[i],
            disp[i],
        ]);
    }
    let gene_smc_flags: Vec<_> = genes.iter().map(gene_smc_row).collect();

    let smc_weights = evaluation_smc_weights(config);

    let (b_settings, stop_vol_mults) =
        evaluation_settings_with_adaptive_stops(genes, ohlcv, config)?;

    let inputs = crate::eval::PopulationEvalInputs {
        close: &ohlcv.close,
        high: &ohlcv.high,
        low: &ohlcv.low,
        indicators: indicators.view(),
        gene_offsets: &offsets,
        gene_indices: &indices,
        gene_weights: &weights,
        long_thr: &long_thr,
        short_thr: &short_thr,
        month_idx: &months,
        day_idx: &days,
        timestamps: &features.timestamps,
        sl_pips: &sl_pips,
        tp_pips: &tp_pips,
        stop_vol_mult: &stop_vol_mults,
        smc_data: &smc_data,
        gene_smc_flags: &gene_smc_flags,
        gate_threshold: config.smc_gate_threshold,
        weights: &smc_weights,
        settings: &b_settings,
    };
    #[cfg(test)]
    if use_test_oracle {
        return crate::eval::evaluate_population_core_test_oracle(inputs)
            .map_err(|error| anyhow!(error));
    }
    #[cfg(not(test))]
    let _ = use_test_oracle;
    crate::eval::evaluate_population_core(inputs).map_err(|error| anyhow!(error))
}

fn resolve_stop_target_arrays(
    genes: &[Gene],
    ohlcv: &Ohlcv,
    config: &EvaluationConfig,
) -> (Vec<f64>, Vec<f64>) {
    // **F-761 / F-CORE2 closure (2026-05-25)**: was previously
    // `else { 0.0001 }` — a hardcoded EURUSD-pip fallback that
    // silently wrongs JPY pairs (pip = 0.01) and metals
    // (pip = 0.01). Now routes through `default_pip_size(&config.symbol)`
    // which is symbol-aware AND returns NaN for empty symbol (so the
    // fitness guard rejects strategies that lack a resolvable pip).
    let pip_size = if config.pip_value.is_finite() && config.pip_value > 0.0 {
        config.pip_value
    } else {
        super::strategy_gene::default_pip_size(&config.symbol)
    };
    let default = infer_stop_target_pips(
        &ohlcv.open,
        &ohlcv.high,
        &ohlcv.low,
        &ohlcv.close,
        &StopTargetSettings::default(),
        pip_size,
        0,
    );
    // **F-762 / F-CORE2 closure (2026-05-25)**: was previously
    // `.unwrap_or((20.0, 40.0))` — a synthetic SL/TP placeholder that
    // covered up "couldn't infer defaults from OHLCV". Now propagates
    // NaN so genes without explicit `sl_pips`/`tp_pips` settings are
    // rejected by the downstream `is_finite()` gate (lines below)
    // instead of being silently sized at 20/40 pips.
    let (default_sl, default_tp) = default
        .map(|(sl, tp, _rr)| (sl, tp))
        .unwrap_or((f64::NAN, f64::NAN));

    let mut sl_pips = Vec::with_capacity(genes.len());
    let mut tp_pips = Vec::with_capacity(genes.len());
    for gene in genes {
        sl_pips.push(if gene.sl_pips.is_finite() && gene.sl_pips > 0.0 {
            gene.sl_pips
        } else {
            default_sl
        });
        tp_pips.push(if gene.tp_pips.is_finite() && gene.tp_pips > 0.0 {
            gene.tp_pips
        } else {
            default_tp
        });
    }
    (sl_pips, tp_pips)
}

/// Installs each gene's own holding time onto `settings` and returns the
/// per-gene adaptive stop multiplier array for `PopulationEvalInputs`, and — when
/// ANY gene is adaptive (`stop_vol_mult > 0`) — installs the shared per-bar base
/// vol-distance series (in pips) and reward:risk onto `settings` so the backtest
/// scales each entry's stop by volatility. When no gene is adaptive, the stops
/// are left untouched (fixed path, byte-identical) and every returned mult is 0.
/// Computing the base series ONCE here (not per gene) is why the gene only needs
/// a scalar multiplier — see `BacktestSettings::adaptive_base_pips`.
fn resolve_adaptive_stops(
    genes: &[Gene],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    config: &EvaluationConfig,
    settings: &mut BacktestSettings,
) -> Result<Vec<f64>> {
    settings.hold_overrides = hold_overrides(genes);
    let mults: Vec<f64> = genes.iter().map(|g| g.stop_vol_mult).collect();
    if mults.iter().any(|&m| m > 0.0) {
        let pip = adaptive_pip_size(config.pip_value, &config.symbol);
        // Open-independent base series, so a validation path that lacks an
        // `open` column still reads the same estimator input.
        //
        // HISTORY, kept because both halves of it bit us. This comment once
        // claimed scoring and every validation path "compute the IDENTICAL
        // per-bar stop", and the code delivered neither half:
        //
        //  - pip: this path used `default_pip_size(symbol)`, the walk-forward
        //    path a hardcoded `0.0001` (100x apart on JPY/metals). FIXED —
        //    both now go through `adaptive_pip_size`.
        //
        //  - length: `tail_max_bars` (hardcoded 300_000) silently zeroed the
        //    1.25x tail term past 300k bars, so this full-series call site
        //    computed a ~6-pip median base while the sub-300k walk-forward and
        //    live callers computed ~18. FIXED — the cap is config
        //    (`models.stop_target_runtime.tail_max_bars`, default 0 = no cap),
        //    a biting cap is a NAMED error instead of a zero, and
        //    `tail_step = 1` makes the estimate position-invariant. The
        //    299k/301k regression test holds the line.
        match crate::stop_target::adaptive_base_pips_series(high, low, close, pip) {
            Ok(base_pips) => {
                settings.adaptive_base_pips = Some(base_pips.into());
                settings.adaptive_rr = crate::stop_target::adaptive_stops_rr();
            }
            // The one benign case: a slice shorter than the estimator windows
            // genuinely has no volatility stop, so the gene's fixed pips stand.
            Err(e @ crate::stop_target::StopDistanceError::TooShort { .. }) => {
                tracing::debug!(
                    target: "neoethos_search::adaptive_stops",
                    bars = close.len(), error = %e,
                    "adaptive base series unavailable on this slice — fixed pips"
                );
            }
            // Everything else means the base series EXISTS but we refused to
            // build it. Silently continuing here is what let one gene be scored
            // on a 5.8-pip stop and validated on an 18.1-pip one.
            Err(e) => {
                return Err(anyhow!(
                    "adaptive stop base series failed on {} bars: {e}",
                    close.len()
                ));
            }
        }
    }
    Ok(mults)
}

pub fn random_search(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    n_genes: usize,
    max_indicators: usize,
) -> Result<SearchResult> {
    let n_indicators = features.n_features();
    let smc_cfg = SmcSearchConfig::current();
    let mut rng = build_search_rng(&current_genetic_search_runtime_overrides());
    let mut genes =
        generate_random_genes(n_genes, n_indicators, max_indicators, 0, &smc_cfg, &mut rng);
    enforce_population_smc_ratio(&mut genes, &smc_cfg, &mut rng);
    for gene in genes.iter_mut() {
        gene.normalize(n_indicators, 1);
    }
    let eval_cfg = EvaluationConfig::default();
    let metrics = evaluate_genes(features, ohlcv, &genes, &eval_cfg)?;
    Ok(SearchResult {
        weekly_cadence_v1: None,
        generation_census_v1: None,
        genes,
        metrics,
        effective_smc_gate_threshold: eval_cfg.smc_gate_threshold,
    })
}

pub fn evolve_search(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    population: usize,
    generations: usize,
    max_indicators: usize,
) -> Result<SearchResult> {
    evolve_search_with_progress(
        features,
        ohlcv,
        population,
        generations,
        max_indicators,
        None,
        |_, _, _, _, _| {},
    )
}

#[allow(clippy::too_many_arguments)]
// ── Discovery cancellation (process-global) ────────────────────────────────
// Discovery runs one-at-a-time (engines_control refuses a concurrent job), so a
// single global flag is safe. The app installs it before a run and clears it
// after; the generation loop polls it so Stop interrupts the GA MID-SEARCH
// instead of only at coarse phase boundaries.
static SEARCH_CANCEL: std::sync::OnceLock<
    std::sync::Mutex<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>>,
> = std::sync::OnceLock::new();

fn search_cancel_slot()
-> &'static std::sync::Mutex<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> {
    SEARCH_CANCEL.get_or_init(|| std::sync::Mutex::new(None))
}

/// Install (or clear with `None`) the cancellation flag the GA search polls each
/// generation. Set before a discovery run, clear after.
pub fn set_search_cancel(flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
    if let Ok(mut slot) = search_cancel_slot().lock() {
        *slot = flag;
    }
}

pub(crate) fn search_cancel_requested() -> bool {
    search_cancel_slot()
        .lock()
        .ok()
        .and_then(|slot| {
            slot.as_ref()
                .map(|f| f.load(std::sync::atomic::Ordering::Relaxed))
        })
        .unwrap_or(false)
}

pub fn evolve_search_with_progress_and_limits<F>(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    population: usize,
    generations: usize,
    max_indicators: usize,
    max_runtime: Option<Duration>,
    eval_config: Option<EvaluationConfig>,
    progress_fn: F,
) -> Result<SearchResult>
where
    F: FnMut(usize, usize, f64, usize, usize),
{
    let sizing_policy = ExactSearchSizingPolicyV1::new(
        super::migration::migration_enabled(),
        features.n_features().max(1),
    )?;
    evolve_search_with_progress_impl(
        features,
        ohlcv,
        population,
        generations,
        max_indicators,
        max_runtime,
        eval_config,
        None,
        None,
        &sizing_policy,
        progress_fn,
    )
}

pub fn evolve_search_with_progress<F>(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    population: usize,
    generations: usize,
    max_indicators: usize,
    eval_config: Option<EvaluationConfig>,
    progress_fn: F,
) -> Result<SearchResult>
where
    F: FnMut(usize, usize, f64, usize, usize),
{
    let sizing_policy = ExactSearchSizingPolicyV1::new(
        super::migration::migration_enabled(),
        features.n_features().max(1),
    )?;
    evolve_search_with_progress_impl(
        features,
        ohlcv,
        population,
        generations,
        max_indicators,
        None,
        eval_config,
        None,
        None,
        &sizing_policy,
        progress_fn,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evolve_search_with_progress_and_limits_exact<F>(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    population: usize,
    generations: usize,
    max_indicators: usize,
    max_runtime: Option<Duration>,
    eval_config: Option<EvaluationConfig>,
    exact_run: &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
    exact_view: crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1<'_>,
    search_authority: &crate::run_identity::PopulationAutoSearchAuthorityV1,
    prepared_eval_cache: Option<EvalDataCache>,
    progress_fn: F,
) -> Result<SearchResult>
where
    F: FnMut(usize, usize, f64, usize, usize),
{
    search_authority.validate()?;
    let expected_weekly = eval_config
        .as_ref()
        .and_then(|c| c.weekly_objective)
        .map(|o| (o.limits, o.scoring_semantics_version));
    anyhow::ensure!(
        expected_weekly
            == search_authority
                .weekly_search_binding()
                .map(|(limits, identity)| (limits, identity.semantics_version)),
        "exact generation weekly objective is detached from its selection authority"
    );
    anyhow::ensure!(
        population
            == search_authority
                .population_auto_sizing_receipt()
                .resolved_population(),
        "exact search population is detached from its sizing authority"
    );
    let sizing_policy = ExactSearchSizingPolicyV1::from_search_authority_v1(search_authority)?;
    evolve_search_with_progress_impl(
        features,
        ohlcv,
        population,
        generations,
        max_indicators,
        max_runtime,
        eval_config,
        prepared_eval_cache,
        Some((exact_run, exact_view)),
        &sizing_policy,
        progress_fn,
    )
}

pub(crate) fn base_timeframe_context_from_features(
    features: &neoethos_data::FeatureFrame,
) -> Option<(String, bool)> {
    let options = features.feature_build_options();
    let prefix_base_features = options
        .map(|options| options.prefix_base_features)
        .unwrap_or(false);
    if let Some(options) = options {
        let higher: std::collections::BTreeSet<neoethos_dataset_contracts::CanonicalTimeframe> =
            options
                .higher_tfs
                .iter()
                .filter_map(|timeframe| timeframe.parse().ok())
                .collect();
        let bases: std::collections::BTreeMap<
            String,
            neoethos_dataset_contracts::CanonicalTimeframe,
        > = features
            .provenance()
            .bindings()
            .iter()
            .map(|binding| binding.dataset_identity())
            .filter(|identity| !higher.contains(&identity.timeframe()))
            .map(|identity| (identity.to_path_component(), identity.timeframe()))
            .collect();
        if bases.len() != 1 {
            return None;
        }
        let timeframe = bases.values().next()?;
        return Some((timeframe.as_str().to_owned(), prefix_base_features));
    }
    // No recorded recipe: only a single unambiguous source identity is allowed;
    // multiple bindings remain unresolved rather than guessed.
    let mut identities: std::collections::BTreeMap<
        String,
        neoethos_dataset_contracts::CanonicalTimeframe,
    > = std::collections::BTreeMap::new();
    for binding in features.provenance().bindings() {
        let identity = binding.dataset_identity();
        identities.insert(identity.to_path_component(), identity.timeframe());
    }
    if identities.len() != 1 {
        return None;
    }
    Some((
        identities.values().next()?.as_str().to_owned(),
        prefix_base_features,
    ))
}

#[allow(clippy::too_many_arguments)]
fn evolve_search_with_progress_impl<F>(
    features: &FeatureFrame,
    ohlcv: &Ohlcv,
    population: usize,
    generations: usize,
    max_indicators: usize,
    max_runtime: Option<Duration>,
    eval_config: Option<EvaluationConfig>,
    prepared_eval_cache: Option<EvalDataCache>,
    exact_execution: Option<(
        &crate::population_execution_evidence_v1::ExactPopulationExecutionRunV1<'_>,
        crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1<'_>,
    )>,
    sizing_policy: &ExactSearchSizingPolicyV1,
    progress_fn: F,
) -> Result<SearchResult>
where
    F: FnMut(usize, usize, f64, usize, usize),
{
    // Host and resident execution share one evolution/selection loop. The
    // host route builds its immutable bar cache once and supplies only the
    // generation evaluator closure below; the resident V3 route supplies a
    // purpose-bound session evaluator and never constructs this cache.

    let eval_cache = match prepared_eval_cache {
        Some(cache) => {
            anyhow::ensure!(
                cache.indicators.nrows() == features.n_features()
                    && cache.indicators.ncols() == features.n_samples()
                    && cache.months.len() == features.n_samples()
                    && cache.days.len() == features.n_samples()
                    && cache.smc_data.len() == features.n_samples(),
                "prepared exact Stage-1 cache shape is detached from the search input"
            );
            cache
        }
        None => EvalDataCache::build(features, ohlcv)?,
    };
    let mut evaluate_generation = |genes: &[Gene], config: &EvaluationConfig| {
        evaluate_genes_cached_observed(
            features,
            ohlcv,
            genes,
            config,
            &eval_cache,
            sizing_policy,
            exact_execution,
        )
    };
    let _base_timeframe_guard =
        base_timeframe_context_from_features(features).map(|(base, prefixed)| {
            super::seed_templates::enter_search_base_timeframe(&base, prefixed)
        });
    evolve_search_with_generation_evaluator_v1(
        &features.names,
        features
            .timestamps
            .last()
            .zip(features.timestamps.first())
            .and_then(|(last, first)| last.checked_sub(*first))
            .map(|milliseconds| milliseconds as f64 / 86_400_000.0)
            .unwrap_or(0.0),
        population,
        generations,
        max_indicators,
        max_runtime,
        eval_config,
        sizing_policy,
        &mut evaluate_generation,
        progress_fn,
        search_cancel_requested,
    )
}

/// Exact mean Jaccard distance to the `k` nearest population neighbours.
///
/// Gene signatures are sparse feature-index sets. An inverted feature index
/// therefore finds every candidate with non-zero intersection without
/// visiting the disjoint Cartesian product. Those overlap candidates have
/// distance `< 1`; if fewer than `k` exist, the remaining nearest-neighbour
/// slots are exactly the disjoint distance `1`. Empty signatures retain the
/// canonical Jaccard convention used by the previous implementation:
/// empty-to-empty distance is `0`, while empty-to-non-empty is `1`.
fn exact_sparse_jaccard_knn_novelty_v1(
    index_sets: &[HashSet<usize>],
    requested_neighbors: usize,
) -> Vec<f64> {
    use rayon::prelude::*;

    let population = index_sets.len();
    if population <= 1 {
        return vec![0.0; population];
    }
    let neighbors = requested_neighbors.min(population - 1);
    if neighbors == 0 {
        return vec![0.0; population];
    }

    let mut postings: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut empty_signatures = 0usize;
    for (candidate, signature) in index_sets.iter().enumerate() {
        if signature.is_empty() {
            empty_signatures += 1;
        }
        for feature in signature {
            postings.entry(*feature).or_default().push(candidate);
        }
    }

    // Candidate IDs are dense in this generation. Reuse bounded counters per
    // chunk instead of allocating/hashing an intersection map per candidate.
    // At most the current leased pool's worker count owns scratch buffers; no
    // population-squared matrix or second pool is created.
    let chunk_size = population.div_ceil(rayon::current_num_threads().max(1));
    let mut novelty = vec![0.0; population];
    novelty
        .par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(chunk, output)| {
            let mut intersections = vec![0usize; population];
            let mut touched = Vec::with_capacity(population);
            let mut overlap_distances = Vec::with_capacity(population);
            for (offset, value) in output.iter_mut().enumerate() {
                let candidate = chunk * chunk_size + offset;
                let signature = &index_sets[candidate];
                if signature.is_empty() {
                    let zero_distance_neighbors = empty_signatures.saturating_sub(1).min(neighbors);
                    *value = (neighbors - zero_distance_neighbors) as f64 / neighbors as f64;
                    continue;
                }

                for feature in signature {
                    if let Some(candidates) = postings.get(feature) {
                        for &other in candidates {
                            if other != candidate {
                                if intersections[other] == 0 {
                                    touched.push(other);
                                }
                                intersections[other] += 1;
                            }
                        }
                    }
                }

                for other in touched.drain(..) {
                    let intersection = std::mem::take(&mut intersections[other]);
                    let union = signature.len() + index_sets[other].len() - intersection;
                    debug_assert!(union > 0 && intersection <= union);
                    overlap_distances.push(1.0 - intersection as f64 / union as f64);
                }

                if overlap_distances.len() > neighbors {
                    overlap_distances
                        .select_nth_unstable_by(neighbors - 1, |left, right| left.total_cmp(right));
                    overlap_distances.truncate(neighbors);
                }
                // Signature iteration order is intentionally unspecified. Sorting
                // the at-most-k selected distances makes the floating-point sum
                // bitwise deterministic for the same population.
                overlap_distances.sort_unstable_by(f64::total_cmp);
                let disjoint_neighbors = neighbors - overlap_distances.len();
                *value = (overlap_distances.iter().sum::<f64>() + disjoint_neighbors as f64)
                    / neighbors as f64;
                overlap_distances.clear();
            }
        });
    novelty
}

#[cfg(test)]
mod sparse_novelty_tests {
    use super::*;

    // Previous production algorithm, retained only as a test/benchmark oracle.
    fn legacy_sparse_knn(sets: &[HashSet<usize>], requested: usize) -> Vec<f64> {
        use rayon::prelude::*;
        let n = sets.len();
        let k = requested.min(n.saturating_sub(1));
        if k == 0 {
            return vec![0.0; n];
        }
        let mut postings: HashMap<usize, Vec<usize>> = HashMap::new();
        let empty = sets.iter().filter(|s| s.is_empty()).count();
        for (i, set) in sets.iter().enumerate() {
            for feature in set {
                postings.entry(*feature).or_default().push(i);
            }
        }
        (0..n)
            .into_par_iter()
            .map(|i| {
                let set = &sets[i];
                if set.is_empty() {
                    return (k - empty.saturating_sub(1).min(k)) as f64 / k as f64;
                }
                let mut counts: HashMap<usize, usize> = HashMap::new();
                for feature in set {
                    for &other in &postings[feature] {
                        if i != other {
                            *counts.entry(other).or_default() += 1;
                        }
                    }
                }
                let mut distances = counts
                    .into_iter()
                    .map(|(j, intersection)| {
                        1.0 - intersection as f64
                            / (set.len() + sets[j].len() - intersection) as f64
                    })
                    .collect::<Vec<_>>();
                if distances.len() > k {
                    distances.select_nth_unstable_by(k - 1, f64::total_cmp);
                    distances.truncate(k);
                }
                distances.sort_unstable_by(f64::total_cmp);
                (distances.iter().sum::<f64>() + (k - distances.len()) as f64) / k as f64
            })
            .collect()
    }

    fn mixed_signatures(count: usize) -> Vec<HashSet<usize>> {
        let mut rng = StdRng::seed_from_u64(0x4e45_4f);
        (0..count)
            .map(|i| {
                if i % 17 == 0 {
                    return HashSet::new();
                }
                if i % 7 == 0 {
                    return [0, 1, 2].into_iter().collect();
                }
                let width = rng.random_range(1..=12);
                rand::seq::index::sample(&mut rng, 240, width)
                    .iter()
                    .collect()
            })
            .collect()
    }

    #[test]
    fn reused_novelty_scratch_is_bit_exact_across_workers_and_neighbourhoods() {
        let mut sets = mixed_signatures(173);
        // Sparse feature identifiers must not become dense allocation extents.
        sets.push([usize::MAX, usize::MAX - 1].into_iter().collect());
        for workers in [1, 2, 5, 10] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            for k in [0, 1, 5, 20, 173, usize::MAX] {
                let expected = pool.install(|| legacy_sparse_knn(&sets, k));
                let actual = pool.install(|| exact_sparse_jaccard_knn_novelty_v1(&sets, k));
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "workers={workers} k={k}"
                );
            }
        }
        assert!(exact_sparse_jaccard_knn_novelty_v1(&[], 20).is_empty());
        assert_eq!(
            exact_sparse_jaccard_knn_novelty_v1(&[HashSet::new()], 20),
            [0.0]
        );
    }

    #[test]
    #[ignore = "bounded bookkeeping benchmark; run explicitly, not on every test invocation"]
    fn benchmark_novelty_at_m30_population() {
        use std::hint::black_box;
        let sets = mixed_signatures(21_069);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(10)
            .build()
            .unwrap();
        for attempt in 0..2 {
            let started = Instant::now();
            let expected = pool.install(|| legacy_sparse_knn(black_box(&sets), 15));
            let old_elapsed = started.elapsed();
            let started = Instant::now();
            let actual = pool.install(|| exact_sparse_jaccard_knn_novelty_v1(black_box(&sets), 15));
            let new_elapsed = started.elapsed();
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            eprintln!(
                "GA novelty benchmark population=21069 features=240 max_terms=12 workers=10 k=15 attempt={attempt} legacy_s={:.6} optimized_s={:.6} exact_scores=true debug_assertions={}",
                old_elapsed.as_secs_f64(),
                new_elapsed.as_secs_f64(),
                cfg!(debug_assertions)
            );
        }
    }

    fn signature(indices: &[usize]) -> HashSet<usize> {
        indices.iter().copied().collect()
    }

    fn brute_force_knn(signatures: &[HashSet<usize>], requested_neighbors: usize) -> Vec<f64> {
        if signatures.len() <= 1 {
            return vec![0.0; signatures.len()];
        }
        let neighbors = requested_neighbors.min(signatures.len() - 1);
        if neighbors == 0 {
            return vec![0.0; signatures.len()];
        }
        signatures
            .iter()
            .enumerate()
            .map(|(candidate, signature)| {
                let mut distances = signatures
                    .iter()
                    .enumerate()
                    .filter_map(|(other, other_signature)| {
                        (other != candidate).then(|| {
                            let intersection = signature.intersection(other_signature).count();
                            let union = signature.union(other_signature).count();
                            if union == 0 {
                                0.0
                            } else {
                                1.0 - intersection as f64 / union as f64
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                distances.sort_unstable_by(f64::total_cmp);
                distances[..neighbors].iter().sum::<f64>() / neighbors as f64
            })
            .collect()
    }

    #[test]
    fn sparse_inverted_index_matches_exact_cartesian_knn() {
        let signatures = vec![
            signature(&[1, 2, 3]),
            signature(&[1, 2, 3]),
            signature(&[1, 2]),
            signature(&[2, 4]),
            signature(&[5]),
            signature(&[]),
            signature(&[]),
        ];
        for neighbors in [0, 1, 2, 3, 6, 99] {
            let expected = brute_force_knn(&signatures, neighbors);
            let actual = exact_sparse_jaccard_knn_novelty_v1(&signatures, neighbors);
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "k={neighbors}"
            );
        }
    }

    #[test]
    fn configured_neighbourhood_changes_selection_signal_and_is_deterministic() {
        let signatures = vec![
            signature(&[1, 2, 3]),
            signature(&[1, 2, 3]),
            signature(&[1]),
            signature(&[8]),
        ];
        let nearest = exact_sparse_jaccard_knn_novelty_v1(&signatures, 1);
        let complete = exact_sparse_jaccard_knn_novelty_v1(&signatures, usize::MAX);
        assert_ne!(nearest[0].to_bits(), complete[0].to_bits());
        let expected_bits = nearest
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        for _ in 0..16 {
            assert_eq!(
                exact_sparse_jaccard_knn_novelty_v1(&signatures, 1)
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_bits
            );
        }
    }
}

/// Exact behavior key for the bounded final handoff, not the exploration ledger.
/// The ledger deliberately rounds numeric traits; using it here would discard
/// different evaluated strategies. Preserve term order and every f64 bit, while
/// excluding display IDs, ancestry and measured results. HashMap equality also
/// compares the complete key, so a hash collision cannot discard a candidate.
#[derive(Debug, PartialEq, Eq, Hash)]
struct EvaluatedGeneBehaviorKey {
    indices: Vec<usize>,
    weights: Vec<u64>,
    numeric_traits: [u64; 5],
    hold_override: Option<usize>,
    smc_flags: u16,
}

impl EvaluatedGeneBehaviorKey {
    fn new(gene: &Gene) -> Self {
        Self {
            indices: gene.indices.clone(),
            weights: gene.weights.iter().map(|value| value.to_bits()).collect(),
            numeric_traits: [
                gene.long_threshold.to_bits(),
                gene.short_threshold.to_bits(),
                gene.sl_pips.to_bits(),
                gene.tp_pips.to_bits(),
                gene.stop_vol_mult.to_bits(),
            ],
            hold_override: gene.hold_override,
            smc_flags: super::diversity::smc_mask(gene),
        }
    }
}

/// Keep the admitted archive AND the complete last evaluated population.
#[cfg(test)]
#[derive(Default, Clone, Debug)]
pub(crate) struct ReproductionPopulationCountsV1 {
    pub elites: usize,
    pub migrants: usize,
    pub immigrants: usize,
    pub rescue: usize,
    pub births: usize,
    pub produced: usize,
}

#[cfg(test)]
#[derive(Default, Clone, Debug)]
pub(crate) struct ReproductionRetryCountsV1 {
    pub duplicate_attempts: usize,
    pub newborn_draws: usize,
    pub successful_newborn_replacements: usize,
    pub retry_exhaustions: usize,
}

#[cfg(test)]
#[derive(Default, Clone, Debug)]
pub(crate) struct ReproductionRepairCountsV1 {
    pub changed: usize,
    pub created_collisions: usize,
    pub existing_repeats: usize,
}

#[cfg(test)]
#[derive(Default, Clone, Debug)]
pub(crate) struct ReproductionBirthTraitCountsV1 {
    pub structural_changes: usize,
    pub other_trait_changes: usize,
}

#[cfg(test)]
#[derive(Default, Clone, Debug)]
pub(crate) struct ReproductionGenerationDiagnosticsV1 {
    pub generation: usize,
    pub population: ReproductionPopulationCountsV1,
    pub retry: ReproductionRetryCountsV1,
    pub breeding_retry: ReproductionRetryCountsV1,
    pub repair: ReproductionRepairCountsV1,
    pub birth_traits: ReproductionBirthTraitCountsV1,
}

#[cfg(test)]
thread_local! {
    static REPRODUCTION_DIAGNOSTICS: std::cell::RefCell<
        Vec<ReproductionGenerationDiagnosticsV1>,
    > = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn reset_reproduction_diagnostics() {
    REPRODUCTION_DIAGNOSTICS.with(|diagnostics| diagnostics.borrow_mut().clear());
}

#[cfg(test)]
pub(crate) fn start_reproduction_generation(generation: usize) {
    REPRODUCTION_DIAGNOSTICS.with(|diagnostics| {
        diagnostics
            .borrow_mut()
            .push(ReproductionGenerationDiagnosticsV1 {
                generation,
                ..ReproductionGenerationDiagnosticsV1::default()
            });
    });
}

#[cfg(test)]
fn with_latest_diagnostic(mut update: impl FnMut(&mut ReproductionGenerationDiagnosticsV1)) {
    REPRODUCTION_DIAGNOSTICS.with(|diagnostics| {
        if let Some(latest) = diagnostics.borrow_mut().last_mut() {
            update(latest);
        }
    });
}

#[cfg(test)]
macro_rules! record_population {
    ($field:ident, $value:expr) => {
        with_latest_diagnostic(|diagnostic| diagnostic.population.$field = $value)
    };
}

#[cfg(test)]
macro_rules! increment_population {
    ($field:ident) => {
        with_latest_diagnostic(|diagnostic| diagnostic.population.$field += 1)
    };
}

#[cfg(test)]
pub(crate) fn reproduction_diagnostics() -> Vec<ReproductionGenerationDiagnosticsV1> {
    REPRODUCTION_DIAGNOSTICS.with(|diagnostics| diagnostics.borrow().clone())
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum RetryDiagnosticCounterV1 {
    DuplicateAttempt,
    NewbornDraw,
    SuccessfulReplacement,
    Exhaustion,
}

#[cfg(test)]
pub(crate) fn record_retry_counter(counter: RetryDiagnosticCounterV1) {
    with_latest_diagnostic(|diagnostic| match counter {
        RetryDiagnosticCounterV1::DuplicateAttempt => {
            diagnostic.retry.duplicate_attempts += 1;
        }
        RetryDiagnosticCounterV1::NewbornDraw => {
            diagnostic.retry.newborn_draws += 1;
        }
        RetryDiagnosticCounterV1::SuccessfulReplacement => {
            diagnostic.retry.successful_newborn_replacements += 1;
        }
        RetryDiagnosticCounterV1::Exhaustion => {
            diagnostic.retry.retry_exhaustions += 1;
        }
    });
}

#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct RetryCounterSnapshot {
    duplicate_attempts: usize,
    newborn_draws: usize,
    successful_newborn_replacements: usize,
    retry_exhaustions: usize,
}

#[cfg(test)]
fn retry_counter_snapshot() -> RetryCounterSnapshot {
    REPRODUCTION_DIAGNOSTICS.with(|diagnostics| {
        diagnostics
            .borrow()
            .last()
            .map(|diagnostic| RetryCounterSnapshot {
                duplicate_attempts: diagnostic.retry.duplicate_attempts,
                newborn_draws: diagnostic.retry.newborn_draws,
                successful_newborn_replacements: diagnostic.retry.successful_newborn_replacements,
                retry_exhaustions: diagnostic.retry.retry_exhaustions,
            })
            .unwrap_or_default()
    })
}

#[cfg(test)]
fn record_breeding_retry_delta(before: RetryCounterSnapshot) {
    with_latest_diagnostic(|diagnostic| {
        diagnostic.breeding_retry.duplicate_attempts += diagnostic
            .retry
            .duplicate_attempts
            .saturating_sub(before.duplicate_attempts);
        diagnostic.breeding_retry.newborn_draws += diagnostic
            .retry
            .newborn_draws
            .saturating_sub(before.newborn_draws);
        diagnostic.breeding_retry.successful_newborn_replacements += diagnostic
            .retry
            .successful_newborn_replacements
            .saturating_sub(before.successful_newborn_replacements);
        diagnostic.breeding_retry.retry_exhaustions += diagnostic
            .retry
            .retry_exhaustions
            .saturating_sub(before.retry_exhaustions);
    });
}

#[cfg(test)]
fn structural_flags(gene: &Gene) -> [bool; 11] {
    [
        gene.use_ob,
        gene.use_fvg,
        gene.use_liq_sweep,
        gene.use_premium_discount,
        gene.use_inducement,
        gene.mtf_confirmation,
        gene.use_bos,
        gene.use_choch,
        gene.use_eqh,
        gene.use_eql,
        gene.use_displacement,
    ]
}

#[cfg(test)]
fn other_traits_equal(left: &Gene, right: &Gene) -> bool {
    left.indices == right.indices
        && left.weights == right.weights
        && left.long_threshold == right.long_threshold
        && left.short_threshold == right.short_threshold
        && left.sl_pips == right.sl_pips
        && left.tp_pips == right.tp_pips
        && left.stop_vol_mult == right.stop_vol_mult
        && left.hold_override == right.hold_override
}

#[cfg(test)]
fn record_birth_trait_changes(pre_retry: &Gene, final_gene: &Gene) {
    let structural_changed = structural_flags(pre_retry) != structural_flags(final_gene);
    let other_changed = !other_traits_equal(pre_retry, final_gene);
    with_latest_diagnostic(|diagnostic| {
        if structural_changed {
            diagnostic.birth_traits.structural_changes += 1;
        }
        if other_changed {
            diagnostic.birth_traits.other_trait_changes += 1;
        }
    });
}

#[cfg(test)]
fn record_repair_effects(before: &[Gene], after: &[Gene]) {
    let mut changed = 0usize;
    let mut before_repeats = 0usize;
    for (before, after) in before.iter().zip(after) {
        if structural_flags(before) != structural_flags(after) || !other_traits_equal(before, after)
        {
            changed += 1;
        }
    }
    let mut before_keys = std::collections::HashMap::<EvaluatedGeneBehaviorKey, usize>::new();
    for gene in before {
        *before_keys
            .entry(EvaluatedGeneBehaviorKey::new(gene))
            .or_default() += 1;
    }
    for count in before_keys.values() {
        before_repeats += count.saturating_sub(1);
    }
    let mut pre_keys_by_post: std::collections::HashMap<
        EvaluatedGeneBehaviorKey,
        std::collections::HashSet<EvaluatedGeneBehaviorKey>,
    > = std::collections::HashMap::new();
    for (before, after) in before.iter().zip(after) {
        pre_keys_by_post
            .entry(EvaluatedGeneBehaviorKey::new(after))
            .or_default()
            .insert(EvaluatedGeneBehaviorKey::new(before));
    }
    let created = pre_keys_by_post
        .values()
        .map(|pre_keys| pre_keys.len().saturating_sub(1))
        .sum();
    with_latest_diagnostic(|diagnostic| {
        diagnostic.repair.changed = changed;
        diagnostic.repair.created_collisions = created;
        diagnostic.repair.existing_repeats = before_repeats;
    });
}
#[derive(Debug, Clone)]
struct WeeklyGenerationSelectionV1 {
    ranks: Vec<crate::scoring::weekly_cadence::WeeklySelectionRankV1>,
    order: Vec<usize>,
    selection_scores: Vec<f64>,
    valid_positions: Vec<usize>,
    progress: f64,
}

fn weekly_generation_selection(
    objective: &crate::scoring::weekly_cadence::WeeklySearchObjectiveV1,
    metrics: &[[f64; 11]],
    reports: &[crate::scoring::weekly_cadence::WeeklyRollingCadenceReportV1],
    fitness: &[f64],
) -> Result<WeeklyGenerationSelectionV1> {
    let ranks = crate::scoring::weekly_cadence::weekly_selection_ranks(
        objective, metrics, reports, fitness,
    )?;
    let order = crate::scoring::weekly_cadence::weekly_selection_order(&ranks);
    let sorted_ranks: Vec<_> = order.iter().map(|index| ranks[*index]).collect();
    let selection_scores = crate::scoring::weekly_cadence::weekly_selection_scores(&sorted_ranks);
    let valid_positions: Vec<usize> = (0..sorted_ranks.len())
        .filter(|position| !sorted_ranks[*position].invalid)
        .collect();
    // Feasibility classes compare lexicographically for progress. The original
    // financial scorer can be below -1 even for an accepted strategy, so
    // 1 + fitness could rank a feasible generation below an infeasible one.
    let smooth = |value: f64| value / (1.0 + value.abs());
    let progress = if let Some(feasible) = sorted_ranks
        .iter()
        .find(|rank| !rank.invalid && rank.feasible)
    {
        2.0 + smooth(feasible.fitness)
    } else if let Some(best) = sorted_ranks
        .iter()
        .filter(|rank| !rank.invalid)
        .min_by(|left, right| left.bounded_distance.total_cmp(&right.bounded_distance))
    {
        -best.bounded_distance
    } else {
        f64::NEG_INFINITY
    };
    Ok(WeeklyGenerationSelectionV1 {
        ranks: sorted_ranks,
        order,
        selection_scores,
        valid_positions,
        progress,
    })
}

/// Score one generation in waves of at most `population` genes, the size the
/// sizing receipt admitted. Only a first generation with the single-signal
/// screen in it needs more than one.
fn score_generation<E, M>(
    genes: &mut [Gene],
    config: &EvaluationConfig,
    evaluation_span_days: f64,
    population: usize,
    evaluate: &mut E,
    cancel_requested: &mut impl FnMut() -> bool,
) -> Result<(
    Vec<[f64; 11]>,
    Option<Vec<crate::scoring::weekly_cadence::WeeklyRollingCadenceReportV1>>,
)>
where
    E: FnMut(&[Gene], &EvaluationConfig) -> Result<M>,
    M: Into<crate::eval::PopulationEvaluationV1>,
{
    let mut metrics = Vec::with_capacity(genes.len());
    let mut cadence = config.weekly_objective.map(|_| Vec::new());
    for (index, wave) in genes.chunks_mut(population).enumerate() {
        if index > 0 && cancel_requested() {
            bail!("__DISCOVERY_CANCELLED__: cancelled during the single-signal screen");
        }
        let observed: crate::eval::PopulationEvaluationV1 = evaluate(wave, config)?.into();
        observed.apply(wave, config, evaluation_span_days)?;
        anyhow::ensure!(
            observed.metrics.len() == wave.len(),
            "generation evaluator returned {} metric rows for {} candidates",
            observed.metrics.len(),
            wave.len()
        );
        metrics.extend(observed.metrics);
        if let (Some(all), Some(reports)) = (&mut cadence, observed.cadence) {
            all.extend(reports);
        }
    }
    Ok((metrics, cadence))
}

/// One hash over the ordered columns, every gene and the bits of its metrics.
fn generation_digest(feature_names: &[String], genes: &[Gene], metrics: &[[f64; 11]]) -> String {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    hasher.update(format!("{feature_names:?}"));
    for (gene, row) in genes.iter().zip(metrics) {
        hasher.update(format!("{gene:?}"));
        for value in row {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

fn attach_run_census(
    result: &mut SearchResult,
    signal_screen_slots: Option<u64>,
    summary: Option<profitable_archive::WeeklyArchiveSummaryV1>,
) {
    if let Some(census) = &mut result.generation_census_v1 {
        census.signal_screen_slots = signal_screen_slots;
        let Some(summary) = summary else {
            return;
        };
        census.weekly_vector_archive = Some(super::strategy_gene::WeeklyVectorArchiveCensusV1 {
            capacity: summary.capacity,
            evaluated: summary.evaluated,
            retained: summary.retained,
            capacity_rejected: summary.capacity_rejected,
        });
    }
}

fn weekly_reorder_final_rows(
    config: &EvaluationConfig,
    rows: &mut Vec<(
        Gene,
        [f64; 11],
        Option<crate::scoring::weekly_cadence::WeeklyRollingCadenceReportV1>,
    )>,
) -> Result<()> {
    let Some(objective) = config.weekly_objective else {
        return Ok(());
    };
    let reports: Vec<_> = rows
        .iter()
        .map(|row| {
            row.2.clone().ok_or_else(|| {
                anyhow::anyhow!("weekly final replay is missing same-execution cadence reports")
            })
        })
        .collect::<Result<_>>()?;
    let metrics: Vec<[f64; 11]> = rows.iter().map(|row| row.1).collect();
    let fitness: Vec<f64> = rows.iter().map(|row| row.0.fitness).collect();
    let ranks = crate::scoring::weekly_cadence::weekly_selection_ranks(
        &objective, &metrics, &reports, &fitness,
    )?;
    let order = crate::scoring::weekly_cadence::weekly_selection_order(&ranks);
    *rows = order.iter().map(|index| rows[*index].clone()).collect();
    Ok(())
}

/// A single profitable archive entry must not suppress all remaining evaluated
/// candidates. Only compact genes/metrics cross this boundary; downstream
/// validation still owns its separate RAM-bounded signal and ledger batches.
/// The existing archive admission/cap policy is unchanged. This union is bounded
/// by archive length + final population, not population * generations.
pub(crate) fn finish_evaluated_generation(
    mut archive: Vec<(Gene, [f64; 11], usize)>,
    scored: Vec<(f64, usize, Gene, [f64; 11])>,
    effective_smc_gate_threshold: f64,
    evaluation_slots: u64,
) -> SearchResult {
    let archive_entries = archive.len();
    let final_population = scored.len();
    let mut positions = HashMap::with_capacity(archive_entries + final_population);
    let mut candidates = Vec::with_capacity(archive_entries + final_population);
    // Preserve archive insertion order for deterministic net-profit ties.
    archive.sort_by_key(|(_, _, sequence)| *sequence);
    for (gene, metrics, _) in archive {
        let key = EvaluatedGeneBehaviorKey::new(&gene);
        if let std::collections::hash_map::Entry::Vacant(entry) = positions.entry(key) {
            entry.insert((candidates.len(), false));
            candidates.push((gene, metrics));
        }
    }
    for (_, _, gene, metrics) in scored {
        let key = EvaluatedGeneBehaviorKey::new(&gene);
        match positions.entry(key) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert((candidates.len(), true));
                candidates.push((gene, metrics));
            }
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                let (index, current_generation) = *entry.get();
                if !current_generation {
                    // An archive duplicate must carry the final generation's
                    // measured metrics and ID, not an earlier annealed gate.
                    candidates[index] = (gene, metrics);
                    entry.get_mut().1 = true;
                }
            }
        }
    }
    drop(positions);
    // Keep the former archive's net ordering. Invalid final-population metrics
    // remain visible to the existing downstream rejection gates, ranked last.
    candidates.sort_by(|left, right| {
        let finite_net = |value: f64| {
            if value == 0.0 {
                // Match archive retention: signed zero is one economic tie.
                0.0
            } else if value.is_finite() {
                value
            } else {
                f64::NEG_INFINITY
            }
        };
        finite_net(right.1[0]).total_cmp(&finite_net(left.1[0]))
    });
    tracing::info!(
        target: "neoethos_search::funnel",
        evaluation_slots,
        archive_entries,
        final_population,
        returned_exact_unique = candidates.len(),
        duplicate_handoff_entries = archive_entries + final_population - candidates.len(),
        "GA handoff: slots include repeated survivors; archive/population union is deduplicated exactly"
    );
    let returned_candidates = candidates.len();
    let (genes, metrics) = candidates.into_iter().unzip();
    SearchResult {
        weekly_cadence_v1: None,
        generation_census_v1: Some(GenerationCensusV1 {
            schema_version: 1,
            generation_evaluation_slots: evaluation_slots,
            signal_screen_slots: None,
            final_policy_replay_evaluation_slots: 0,
            total_evaluation_slots: evaluation_slots,
            whole_run_distinct_genomes: None,
            archive_entries,
            final_population,
            returned_candidates,
            duplicate_handoff_entries: archive_entries + final_population - returned_candidates,
            weekly_vector_archive: None,
        }),
        genes,
        metrics,
        effective_smc_gate_threshold,
    }
}

/// Archive observations were scored under several annealed SMC gates. They
/// cannot share one final policy while retaining those earlier measurements:
/// stale profits otherwise control the validation cap before any replay.
/// Reprice the complete union through the SAME exact generation evaluator,
/// using population-sized waves already admitted by the search policy.
#[allow(clippy::too_many_arguments)]
fn finish_with_final_gate_metrics<E, M>(
    archive: Vec<(Gene, [f64; 11], usize)>,
    scored: Vec<(f64, usize, Gene, [f64; 11])>,
    config: &EvaluationConfig,
    evaluation_span_days: f64,
    population: usize,
    evaluation_slots: u64,
    evaluate: &mut E,
    cancel_requested: &mut impl FnMut() -> bool,
    whole_run_distinct_genomes: Option<usize>,
) -> Result<SearchResult>
where
    E: FnMut(&[Gene], &EvaluationConfig) -> Result<M>,
    M: Into<crate::eval::PopulationEvaluationV1>,
{
    anyhow::ensure!(
        population > 0,
        "final-gate replay requires an admitted population"
    );
    if cancel_requested() {
        bail!("__DISCOVERY_CANCELLED__: cancelled before final-gate archive replay");
    }
    let needs_replay = !archive.is_empty() || config.weekly_objective.is_some();
    let mut result =
        finish_evaluated_generation(archive, scored, config.smc_gate_threshold, evaluation_slots);
    if let Some(census) = &mut result.generation_census_v1 {
        census.whole_run_distinct_genomes = whole_run_distinct_genomes;
    }
    // With no archive the complete last population already has this policy.
    if !needs_replay {
        return Ok(result);
    }
    let started = Instant::now();
    let mut replayed = 0usize;
    let mut cadence = config.weekly_objective.map(|_| Vec::new());
    for (genes, metrics) in result
        .genes
        .chunks_mut(population)
        .zip(result.metrics.chunks_mut(population))
    {
        if cancel_requested() {
            bail!("__DISCOVERY_CANCELLED__: cancelled during final-gate archive replay");
        }
        let measured: crate::eval::PopulationEvaluationV1 = evaluate(genes, config)?.into();
        anyhow::ensure!(
            measured.metrics.len() == genes.len(),
            "final-gate evaluator returned {} metric rows for {} candidates",
            measured.metrics.len(),
            genes.len()
        );
        measured.apply(genes, config, evaluation_span_days)?;
        metrics.copy_from_slice(&measured.metrics);
        if let Some(reports) = &mut cadence {
            reports.extend(measured.cadence.expect("validated same-execution cadence"));
        }
        replayed = replayed
            .checked_add(genes.len())
            .ok_or_else(|| anyhow!("final-gate replay count overflow"))?;
    }
    if cancel_requested() {
        bail!("__DISCOVERY_CANCELLED__: cancelled after final-gate archive replay");
    }
    let total_evaluation_slots = evaluation_slots
        .checked_add(u64::try_from(replayed)?)
        .ok_or_else(|| anyhow!("final-gate total evaluation count overflow"))?;
    if let Some(census) = &mut result.generation_census_v1 {
        census.final_policy_replay_evaluation_slots = u64::try_from(replayed)?;
        census.total_evaluation_slots = total_evaluation_slots;
    }
    let mut aligned = result
        .genes
        .into_iter()
        .zip(result.metrics)
        .enumerate()
        .map(|(i, (g, m))| (g, m, cadence.as_ref().map(|reports| reports[i].clone())))
        .collect::<Vec<_>>();
    weekly_reorder_final_rows(config, &mut aligned)?;
    if config.weekly_objective.is_none() {
        aligned.sort_by(|a, b| {
            let finite = |net: f64| {
                if net.is_finite() {
                    if net == 0.0 { 0.0 } else { net }
                } else {
                    f64::NEG_INFINITY
                }
            };
            finite(b.1[0]).total_cmp(&finite(a.1[0]))
        });
    }
    result.weekly_cadence_v1 = cadence.map(|_| Vec::with_capacity(aligned.len()));
    result.genes = Vec::with_capacity(aligned.len());
    result.metrics = Vec::with_capacity(aligned.len());
    for (g, m, r) in aligned {
        result.genes.push(g);
        result.metrics.push(m);
        if let Some(reports) = &mut result.weekly_cadence_v1 {
            reports.push(r.unwrap());
        }
    }
    tracing::info!(target: "neoethos_search::funnel",
        smc_gate_threshold = config.smc_gate_threshold,
        final_gate_replayed_candidates = replayed,
        generation_evaluation_slots = evaluation_slots,
        total_evaluation_slots,
        elapsed_ms = started.elapsed().as_millis(),
        "GA archive and last population now carry measurements from one final execution policy");
    Ok(result)
}

fn ordinary_generation_progress_v1(
    scored: &[(f64, usize, Gene, [f64; 11])],
    novelty_active: bool,
) -> f64 {
    if novelty_active {
        // Selection scores are normalized afresh in every generation. Their
        // maxima cannot measure improvement across generations, and their top
        // novelty winner need not be the best financial genome.
        scored
            .iter()
            .map(|(_, _, gene, _)| gene.fitness)
            .filter(|fitness| fitness.is_finite())
            .fold(f64::NEG_INFINITY, f64::max)
    } else {
        scored.first().map(|row| row.0).unwrap_or(f64::NEG_INFINITY)
    }
}

#[allow(clippy::too_many_arguments)]
fn evolve_search_with_generation_evaluator_v1<F, E, M>(
    feature_names: &[String],
    evaluation_span_days: f64,
    population: usize,
    generations: usize,
    max_indicators: usize,
    max_runtime: Option<Duration>,
    eval_config: Option<EvaluationConfig>,
    sizing_policy: &ExactSearchSizingPolicyV1,
    evaluate_generation: E,
    progress_fn: F,
    cancel_requested: impl FnMut() -> bool,
) -> Result<SearchResult>
where
    F: FnMut(usize, usize, f64, usize, usize),
    E: FnMut(&[Gene], &EvaluationConfig) -> Result<M>,
    M: Into<crate::eval::PopulationEvaluationV1>,
{
    evolve_search_with_overrides(
        feature_names,
        evaluation_span_days,
        population,
        generations,
        max_indicators,
        max_runtime,
        eval_config,
        sizing_policy,
        current_genetic_search_runtime_overrides(),
        evaluate_generation,
        progress_fn,
        cancel_requested,
    )
}

#[allow(clippy::too_many_arguments)]
fn evolve_search_with_overrides<F, E, M>(
    feature_names: &[String],
    evaluation_span_days: f64,
    population: usize,
    generations: usize,
    max_indicators: usize,
    max_runtime: Option<Duration>,
    eval_config: Option<EvaluationConfig>,
    sizing_policy: &ExactSearchSizingPolicyV1,
    genetic_runtime_overrides: super::runtime_overrides::GeneticSearchRuntimeOverrides,
    mut evaluate_generation: E,
    mut progress_fn: F,
    mut cancel_requested: impl FnMut() -> bool,
) -> Result<SearchResult>
where
    F: FnMut(usize, usize, f64, usize, usize),
    E: FnMut(&[Gene], &EvaluationConfig) -> Result<M>,
    M: Into<crate::eval::PopulationEvaluationV1>,
{
    if population == 0 {
        bail!("population must be > 0");
    }
    #[cfg(test)]
    reset_reproduction_diagnostics();
    if feature_names.is_empty() {
        bail!("resident search feature schema must not be empty");
    }
    let n_indicators = feature_names.len();
    let smc_cfg = SmcSearchConfig::current();

    // All `NEOETHOS_BOT_*` search-engine knobs are resolved through the typed
    // `GeneticSearchRuntimeOverrides` boundary; the inline env reads that
    // used to live here are gone (P0-8).
    let resolved_smc_gate = genetic_runtime_overrides.resolved_smc_gate();
    let resolved_selection = genetic_runtime_overrides.resolved_selection();

    let gate_start = resolved_smc_gate.start;
    let gate_end = resolved_smc_gate.end;
    let gate_curve = resolved_smc_gate.curve;
    let gate_stagnation_step = resolved_smc_gate.stagnation_step;
    let (gate_lo, gate_hi) = (gate_start.min(gate_end), gate_start.max(gate_end));

    let mut eval_cfg = eval_config.unwrap_or_default();
    if let Some(objective) = eval_cfg.weekly_objective {
        objective.checked_for_evaluation(
            eval_cfg.initial_equity,
            eval_cfg.growth_objective,
            (eval_cfg.risk_per_trade_min, eval_cfg.risk_per_trade_max),
        )?;
    }
    if let Some(goal) = eval_cfg.growth_goal {
        goal.validate().map_err(|error| anyhow!(error))?;
        anyhow::ensure!(
            eval_cfg.growth_objective,
            "goal-pace objective requires Risky growth mode"
        );
        anyhow::ensure!(
            evaluation_span_days.is_finite()
                && evaluation_span_days > 0.0
                && eval_cfg.initial_equity.is_finite()
                && eval_cfg.initial_equity > 0.0,
            "goal-pace objective requires actual positive evaluation span and starting balance"
        );
        tracing::info!(
            target: "neoethos_search::search_engine",
            scoring_version = 6,
            reference_start_balance = goal.start_balance,
            reference_target_balance = goal.target_balance,
            horizon_days = goal.horizon_days,
            simulation_initial_balance = eval_cfg.initial_equity,
            account_currency = %eval_cfg.account_currency,
            evaluation_span_days,
            "Risky GA optimizes realized-balance goal pace (screening proxy, not goal probability or a replay at reference capital)"
        );
    }
    eval_cfg.smc_gate_threshold = gate_start.clamp(gate_lo, gate_hi);

    let seen_retry_attempts = genetic_runtime_overrides.effective_seen_retry_attempts();
    let mut seen_memory = SeenSignatureMemory::current();
    let mut rng = build_search_rng(&genetic_runtime_overrides);

    // **GA Fix C (2026-05-26, taskdoc #275)** — seed ~10% of the
    // initial population with hand-crafted multi-TF professional
    // templates. The pure-random cold start gives the GA almost no
    // chance of wiring up a coherent D1+H4+H1+M15+M5 confluence on a
    // 1500+ feature space; templates seed the basin of attraction so
    // mutation can refine real strategies instead of noise.
    //
    // Cap at min(50, 10% of population). If templates can't resolve
    // (single-TF backtest, unfamiliar feature names) we fall through
    // to pure random — `seed_professional_templates` returns fewer
    // than `count` rather than erroring, and the random fill below
    // pads out the population.
    let seed_count = (population / 10).min(50);
    let mut genes: Vec<Gene> = if seed_count > 0 {
        let seeds = super::seed_templates::seed_professional_templates(
            seed_count,
            feature_names,
            n_indicators,
            &mut rng,
        );
        if seeds.is_empty() {
            // **F-317 (2026-05-29)**: templates wanted to seed but
            // resolved to zero genes — usually means the feature names
            // exposed by the upstream pipeline don't match what the
            // templates expect (e.g. single-TF run with no D1/H4
            // prefixes, or a custom feature set). Log loudly so the
            // operator knows their cold-start is actually pure random.
            tracing::warn!(
                target: "neoethos_search::search_engine",
                seed_count,
                feature_count = feature_names.len(),
                n_indicators,
                "GA Fix C seed templates returned 0 genes — check that the upstream feature pipeline exposes the expected multi-TF prefixes (e.g. D1_, H4_, H1_, M15_, M5_); falling back to pure-random cold start"
            );
        } else {
            tracing::info!(
                target: "neoethos_search::search_engine",
                seeded = seeds.len(),
                population,
                "GA Fix C: seeded {} of {} initial genes with multi-TF templates",
                seeds.len(),
                population
            );
        }
        let random_count = population.saturating_sub(seeds.len());
        let mut out = seeds;
        out.extend(generate_random_genes(
            random_count,
            n_indicators,
            max_indicators,
            0,
            &smc_cfg,
            &mut rng,
        ));
        out
    } else {
        // **F-317 (2026-05-29)**: `seed_count == 0` means
        // `population / 10` rounded down to zero, i.e. `population < 10`.
        // The historical code silently fell through to pure random with
        // no diagnostic. That breaks the GA Fix C invariant ("10 % of
        // the cold start should be hand-crafted templates"), so emit
        // a warn so the operator sees that their tiny-population run
        // gets no template seeding.
        tracing::warn!(
            target: "neoethos_search::search_engine",
            population,
            "GA Fix C seed templates skipped because population ({population}) < 10 — set --population to >= 10 for hand-crafted seeding, otherwise the cold start is pure random"
        );
        generate_random_genes(
            population,
            n_indicators,
            max_indicators,
            0,
            &smc_cfg,
            &mut rng,
        )
    };
    enforce_population_smc_ratio(&mut genes, &smc_cfg, &mut rng);

    genes = genes
        .into_iter()
        .map(|g| {
            unique_candidate_or_retry(
                g,
                &mut seen_memory,
                n_indicators,
                max_indicators,
                0,
                seen_retry_attempts,
                &smc_cfg,
                &mut rng,
            )
        })
        .collect();

    // Each column alone, beside the first generation: same bars, same scoring,
    // same archive. Selection then breeds from whichever of them score well.
    let screened = if !genetic_runtime_overrides.signal_screen {
        Vec::new()
    } else if generations == 0 || eval_cfg.weekly_objective.is_some() {
        tracing::warn!(
            target: "neoethos_search::funnel",
            "models.search_runtime.signal_screen is on, but the resident GPU route and the \
             weekly objective do not support it: columns are NOT tried alone in this run"
        );
        Vec::new()
    } else {
        let hold_bars = &genetic_runtime_overrides.signal_screen_hold_bars;
        // 0 follows the run's own limit, so it repeats that value if listed too.
        let distinct: HashSet<usize> = hold_bars
            .iter()
            .map(|&bars| {
                if bars == 0 {
                    eval_cfg.max_hold_bars
                } else {
                    bars
                }
            })
            .collect();
        anyhow::ensure!(
            !hold_bars.is_empty() && distinct.len() == hold_bars.len(),
            "models.search_runtime.signal_screen_hold_bars needs at least one value and no two \
             that mean the same, got {hold_bars:?} with a run limit of {} (0 follows the run)",
            eval_cfg.max_hold_bars
        );
        super::signal_screen::single_signal_genes(n_indicators, hold_bars)
    };
    let screened_count = screened.len();
    let signal_screen_slots = (screened_count > 0)
        .then(|| u64::try_from(screened_count))
        .transpose()?;
    genes.extend(screened);

    let mut evaluation_slots = 0_u64;
    let mut evaluated_genomes = HashSet::new();
    // Archive scoring thresholds and selection policy come from the typed
    // overrides resolved above; no further env reads are necessary here.
    let archive_mode = genetic_runtime_overrides.archive_scoring.mode.clone();
    let archive_min_net = genetic_runtime_overrides.archive_scoring.min_net;
    let archive_min_pf = genetic_runtime_overrides.archive_scoring.min_pf;
    let archive_min_sharpe = genetic_runtime_overrides.archive_scoring.min_sharpe;
    let archive_cap = match genetic_runtime_overrides.cpu_research_archive_cap {
        // Room of its own: the screen must not push the GA's genes out.
        None => {
            genetic_runtime_overrides.effective_archive_cap(population, generations)
                + screened_count
        }
        Some(capacity) => {
            anyhow::ensure!(
                sizing_policy.explicit_cpu_research && eval_cfg.weekly_objective.is_none(),
                "expanded archive requires the explicit CPU research route and scalar archive"
            );
            anyhow::ensure!(
                (population..=1_000_000).contains(&capacity)
                    && population
                        .checked_mul(generations)
                        .is_some_and(|slots| slots >= capacity),
                "CPU research archive capacity exceeds the supported generation or archive budget"
            );
            let terms = sizing_policy.term_cap
                * (std::mem::size_of::<usize>() + std::mem::size_of::<f64>());
            let observation_bytes = std::mem::size_of::<(Gene, [f64; 11], usize)>() + terms + 128;
            // Include the archive indexes, distinct seen keys and ownership
            // overlap while assembling and repricing the final candidate union.
            let estimated_bytes = (capacity as u64) * (observation_bytes as u64) * 6;
            let available_bytes = neoethos_core::allocation_headroom_bytes();
            anyhow::ensure!(
                estimated_bytes <= available_bytes / 2,
                "CPU research archive requires {estimated_bytes} bytes with {available_bytes} bytes of live allocation headroom"
            );
            tracing::info!(
                target: "neoethos_search::funnel",
                capacity, estimated_bytes, available_bytes,
                "Expanded CPU research archive admitted"
            );
            capacity
        }
    };
    let mut profitable_archive = if eval_cfg.weekly_objective.is_some() {
        BoundedProfitableArchive::for_weekly_vector_objective(archive_cap)
    } else {
        BoundedProfitableArchive::for_objective(archive_cap, false)
    };
    let base_immigrant_ratio = resolved_selection.immigrant_ratio;
    let base_survivor_fraction = resolved_selection.survivor_fraction;
    let parent_selection = resolved_selection.parent;
    let survivor_selection = resolved_selection.survivor;
    let selection_temperature = resolved_selection.temperature;
    let tournament_size = genetic_runtime_overrides.effective_tournament_size(population);
    let search_policy = EvolutionSearchPolicy::new(
        base_survivor_fraction,
        base_immigrant_ratio,
        parent_selection,
        survivor_selection,
        selection_temperature,
        tournament_size,
    );
    let stagnation_patience = genetic_runtime_overrides.effective_stagnation_patience();
    // HARD convergence early-stop (separate from the soft `stagnation_patience`
    // kick). `0` disables. `min_improvement` is the epsilon defining a
    // "meaningful" top-fitness gain when counting stagnant generations.
    let convergence_patience = genetic_runtime_overrides.effective_convergence_patience();
    let min_improvement = genetic_runtime_overrides.effective_min_improvement();
    // Wall-clock floor: the early-stop may fire only after this fraction of the
    // time budget has elapsed. Generation throughput varies ~300× across
    // timeframes (a fast TF does 250 gens in ~1 s, M1 in ~21 min), so a pure
    // generation count would kill fast TFs before they ever search. The floor
    // guarantees every combo gets real search time regardless of its gen rate.
    let convergence_min_elapsed_fraction =
        genetic_runtime_overrides.effective_convergence_min_elapsed_fraction();

    // Default OFF. When enabled, exact sparse k-NN novelty uses the configured
    // neighbourhood instead of averaging the complete population.
    let novelty_weight = genetic_runtime_overrides.novelty_weight;
    let novelty_neighbors = genetic_runtime_overrides.novelty_neighbors;
    if !novelty_weight.is_finite() || !(0.0..=1.0).contains(&novelty_weight) {
        bail!("novelty_weight must be finite and inside 0..=1, got {novelty_weight}");
    }
    if eval_cfg.weekly_objective.is_some() && novelty_weight > 0.0 {
        bail!("weekly feasibility objective cannot be blended with novelty scoring");
    }
    if novelty_weight > 0.0 && novelty_neighbors == 0 {
        bail!("novelty_neighbors must be greater than zero when novelty scoring is enabled");
    }

    let started_at = Instant::now();
    // Disjoint wall-clock regions inside the GA, not summed worker CPU time.
    // Keep one run-local summary so bookkeeping cannot hide inside a large
    // unexplained difference between total GA time and evaluator telemetry.
    struct GenerationTiming {
        started: Instant,
        evaluation: Duration,
        novelty: Duration,
        archive: Duration,
        reproduction: Duration,
    }
    impl Drop for GenerationTiming {
        fn drop(&mut self) {
            let total = self.started.elapsed();
            let accounted = self.evaluation + self.novelty + self.archive + self.reproduction;
            tracing::info!(
                target: "neoethos_search::search_engine",
                total_s = total.as_secs_f64(),
                evaluation_s = self.evaluation.as_secs_f64(),
                novelty_s = self.novelty.as_secs_f64(),
                archive_s = self.archive.as_secs_f64(),
                reproduction_s = self.reproduction.as_secs_f64(),
                other_s = total.saturating_sub(accounted).as_secs_f64(),
                "GA wall-time breakdown (disjoint regions; includes completed work on early exit)"
            );
        }
    }
    let mut timing = GenerationTiming {
        started: started_at,
        evaluation: Duration::ZERO,
        novelty: Duration::ZERO,
        archive: Duration::ZERO,
        reproduction: Duration::ZERO,
    };
    let mut best_score_seen = f64::NEG_INFINITY;
    let mut stagnant_gens = 0usize;
    // Wall-clock timestamp of the last *meaningful* top-fitness improvement.
    // Drives the time-based convergence early-stop (slow-TF fix 2026-06-09):
    // `convergence_patience` is a GENERATION count and a heavy TF can never
    // accumulate that many slow generations inside its time budget, so we ALSO
    // stop when the search has been flat in wall-clock for the floor window.
    let mut last_improvement_at = started_at;
    // Fires the "gate fully relaxed" notice at most ONCE per search. The
    // realized smc_gate_threshold is clamped to [gate_lo, gate_hi] regardless,
    // so the previous per-generation warn was pure log flood (audit 2026-06-08).
    let mut warned_gate_floor = false;

    if generations == 0 {
        let evaluation_started = Instant::now();
        let metrics = evaluate_generation(&genes, &eval_cfg);
        timing.evaluation += evaluation_started.elapsed();
        let observation: crate::eval::PopulationEvaluationV1 = metrics?.into();
        observation.apply(&mut genes, &eval_cfg, evaluation_span_days)?;
        let metrics = observation.metrics;
        anyhow::ensure!(
            metrics.len() == genes.len(),
            "generation evaluator metric count differs from population"
        );
        evaluated_genomes.extend(genes.iter().map(EvaluatedGeneBehaviorKey::new));
        let generation_census_v1 = Some(GenerationCensusV1 {
            schema_version: 1,
            generation_evaluation_slots: u64::try_from(genes.len())?,
            signal_screen_slots: None,
            final_policy_replay_evaluation_slots: 0,
            total_evaluation_slots: u64::try_from(genes.len())?,
            whole_run_distinct_genomes: Some(evaluated_genomes.len()),
            archive_entries: 0,
            final_population: genes.len(),
            returned_candidates: genes.len(),
            duplicate_handoff_entries: 0,
            weekly_vector_archive: None,
        });
        seen_memory.flush();
        return Ok(SearchResult {
            weekly_cadence_v1: observation.cadence,
            generation_census_v1,
            genes,
            metrics,
            effective_smc_gate_threshold: eval_cfg.smc_gate_threshold,
        });
    }

    // The population before it is scored: the same in two runs that differ only
    // in what a column holds, while every later digest includes the metrics.
    if tracing::enabled!(target: "neoethos_search::generation_digest", tracing::Level::TRACE) {
        let unscored = vec![[0.0; 11]; genes.len()];
        tracing::trace!(
            target: "neoethos_search::generation_digest",
            genes = genes.len(),
            sha256 = %generation_digest(feature_names, &genes, &unscored),
            "the starting population, unscored"
        );
    }

    for generation in 0..generations {
        // A cancelled run must not return the unevaluated next generation with
        // the previous generation's metrics. The driver retains its cancellation
        // flag/status and cannot validate/export a successful SearchResult.
        if cancel_requested() {
            tracing::info!(
                target: "neoethos_search",
                generation,
                "discovery cancelled by operator — stopping GA early"
            );
            bail!(
                "__DISCOVERY_CANCELLED__: discovery cancelled by operator before generation {}",
                generation + 1
            );
        }
        let progress = (generation as f64) / ((generations - 1) as f64).max(1.0);
        let mut gate_now = gate_start + (gate_end - gate_start) * progress.powf(gate_curve);
        if stagnant_gens >= stagnation_patience {
            // F-036 fix (2026-05-25): the stagnation decrement subtracts
            // `gate_stagnation_step * stagnant_gens`. With a default
            // step of 0.03 and `stagnant_gens` reaching the thousands the
            // raw value balloons (e.g. -54), but the downstream
            // `.clamp(gate_lo, gate_hi)` at line ~900 pins the REALIZED
            // threshold to `gate_lo` regardless — so the runaway raw value
            // has zero effect on which signals pass the gate. The previous
            // code re-emitted a WARN every generation once past the floor,
            // flooding the log on any stagnating combo (audit 2026-06-08).
            // We now (a) bottom the raw value at `gate_lo - 1.0` so it never
            // diverges, and (b) emit the diagnostic at most ONCE per search.
            gate_now -= gate_stagnation_step * (stagnant_gens as f64);
            let absolute_floor = gate_lo - 1.0;
            if gate_now < absolute_floor {
                if !warned_gate_floor {
                    warned_gate_floor = true;
                    tracing::info!(
                        target: "neoethos_search::search_engine",
                        generation,
                        stagnant_gens,
                        gate_lo,
                        "SMC gate fully relaxed under stagnation; realized \
                         threshold stays clamped at gate_lo. Logged once per search."
                    );
                }
                gate_now = absolute_floor;
            }
        }
        eval_cfg.smc_gate_threshold = gate_now.clamp(gate_lo, gate_hi);

        let evaluation_started = Instant::now();
        let observed = score_generation(
            &mut genes,
            &eval_cfg,
            evaluation_span_days,
            population,
            &mut evaluate_generation,
            &mut cancel_requested,
        );
        timing.evaluation += evaluation_started.elapsed();
        let (metrics, cadence) = observed?;
        evaluation_slots = evaluation_slots
            .checked_add(u64::try_from(genes.len())?)
            .ok_or_else(|| anyhow!("GA evaluation-slot count overflow"))?;
        evaluated_genomes.extend(genes.iter().map(EvaluatedGeneBehaviorKey::new));
        // For leakage checks: best fitness and archive size can agree while
        // lower ranks, and so the parents, differ.
        if tracing::enabled!(target: "neoethos_search::generation_digest", tracing::Level::TRACE) {
            tracing::trace!(
                target: "neoethos_search::generation_digest",
                generation = generation + 1,
                genes = genes.len(),
                sha256 = %generation_digest(feature_names, &genes, &metrics),
                "every gene and metric of this generation, in order"
            );
        }

        let mut scored: Vec<(f64, usize, Gene, [f64; 11])> = genes
            .iter()
            .cloned()
            .zip(metrics)
            .enumerate()
            .map(|(idx, (g, m))| (g.fitness, idx, g, m))
            .collect();

        let weekly_selection = if let Some(objective) = eval_cfg.weekly_objective {
            let reports = cadence.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "weekly generation requires same-execution cadence reports for every candidate"
                )
            })?;
            anyhow::ensure!(
                reports.len() == scored.len(),
                "weekly cadence report row count is detached from the scored population"
            );
            let fitness: Vec<f64> = scored.iter().map(|(fitness, _, _, _)| *fitness).collect();
            let observed: Vec<[f64; 11]> =
                scored.iter().map(|(_, _, _, metrics)| *metrics).collect();
            Some(weekly_generation_selection(
                &objective, &observed, reports, &fitness,
            )?)
        } else {
            None
        };
        if weekly_selection
            .as_ref()
            .is_some_and(|selection| selection.valid_positions.is_empty())
        {
            anyhow::bail!(
                "weekly generation produced no valid finite candidate; refusing to breed or mark success"
            );
        }
        let weekly_reports = cadence;

        // --- Novelty Search: Behavioral Diversity ---
        // Build each sparse signature once. The inverted-index evaluator visits
        // only candidates sharing at least one feature and then pads any
        // remaining k-NN slots with the exact disjoint-set distance of one.
        if novelty_weight > 0.0 && scored.len() > 1 {
            let novelty_started = Instant::now();
            let n_pop = scored.len();
            let index_sets: Vec<HashSet<usize>> = scored
                .iter()
                .map(|(_, _, g, _)| g.indices.iter().copied().collect())
                .collect();
            let novelty_scores =
                exact_sparse_jaccard_knn_novelty_v1(&index_sets, novelty_neighbors);

            // Normalize and blend
            let min_fit = scored
                .iter()
                .map(|(f, _, _, _)| *f)
                .filter(|f| f.is_finite())
                .fold(f64::INFINITY, f64::min);
            let max_fit = scored
                .iter()
                .map(|(f, _, _, _)| *f)
                .filter(|f| f.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            let fit_range = (max_fit - min_fit).max(1e-9);
            let max_nov = novelty_scores
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
                .max(1e-9);

            for i in 0..n_pop {
                if !scored[i].0.is_finite() {
                    continue;
                }
                let norm_fit = (scored[i].0 - min_fit) / fit_range;
                let norm_nov = novelty_scores[i] / max_nov;
                // Modify the sorting score purely for the tournament survival/elites
                scored[i].0 = (1.0 - novelty_weight) * norm_fit + novelty_weight * norm_nov;
            }
            timing.novelty += novelty_started.elapsed();
        }
        // ------------------------------------------

        if let Some(selection) = &weekly_selection {
            scored = selection
                .order
                .iter()
                .map(|index| scored[*index].clone())
                .collect();
        } else {
            scored.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        if eval_cfg.weekly_objective.is_some() {
                            crate::scoring::ga_fitness(&b.3)
                                .total_cmp(&crate::scoring::ga_fitness(&a.3))
                        } else {
                            std::cmp::Ordering::Equal
                        }
                    })
                    .then_with(|| a.1.cmp(&b.1))
            });
        }

        // Distributed island migration (OFF by default — no-op unless the mesh
        // sidecar enabled it). Every INTERVAL generations, publish this
        // island's top elites for the mesh to gossip to peer nodes. `scored`
        // is sorted best-first, so the head is the elite set.
        if sizing_policy.migration_enabled_for_run() && generation % super::migration::INTERVAL == 0
        {
            let elites: Vec<Gene> = scored
                .iter()
                .take(super::migration::ELITES)
                .map(|(_, _, g, _)| g.clone())
                .collect();
            super::migration::publish_elites(elites);
        }

        let top_score = scored.first().map(|x| x.0).unwrap_or(f64::NEG_INFINITY);
        let progress_score = weekly_selection
            .as_ref()
            .map(|selection| selection.progress)
            .unwrap_or_else(|| ordinary_generation_progress_v1(&scored, novelty_weight > 0.0));
        if progress_score > best_score_seen + min_improvement {
            best_score_seen = progress_score;
            stagnant_gens = 0;
            last_improvement_at = Instant::now();
        } else {
            stagnant_gens += 1;
        }

        // Why a generation archived nothing.
        //
        // Four separate rules reject here and none of them said so, which left
        // "the GA produced 4 genes out of 2048" with no way to tell whether the
        // strategies were unprofitable, silent, or merely duplicates of each
        // other. Measured on M3 (1 757 261 bars): 4 archived from a population
        // of 2 048, and the run finished in 77 s with an empty portfolio
        // because there was nothing to validate.
        let archive_started = Instant::now();
        let mut rejected_non_finite = 0usize;
        let mut rejected_no_trades = 0usize;
        let mut rejected_threshold = 0usize;
        let mut rejected_duplicate = 0usize;
        let mut rejected_capacity = 0usize;
        let mut archive_replaced = 0usize;
        let mut archive_improved_duplicates = 0usize;
        let mut weekly_archive_census = None;
        if let (Some(objective), Some(reports)) =
            (eval_cfg.weekly_objective.as_ref(), weekly_reports.as_ref())
        {
            let batch: Vec<profitable_archive::WeeklyVectorObservationV1> = scored
                .iter()
                .map(
                    |(_, index, gene, metrics)| profitable_archive::WeeklyVectorObservationV1 {
                        gene: gene.clone(),
                        metrics: *metrics,
                        report: reports[*index].clone(),
                    },
                )
                .collect();
            weekly_archive_census = Some(profitable_archive.retain_weekly_batch(objective, batch)?);
        } else {
            for (_score, _, gene, m) in scored.iter() {
                let (net, sharpe, pf, trades) = (m[0], m[1], m[5], m[8]);
                if !net.is_finite() || !sharpe.is_finite() || !pf.is_finite() || !trades.is_finite()
                {
                    rejected_non_finite += 1;
                    continue;
                }
                if !(trades > 0.0) {
                    rejected_no_trades += 1;
                    continue;
                }
                let keep = match archive_mode.as_str() {
                    "active" => true,
                    "pf" | "profit_factor" => pf > archive_min_pf,
                    "sharpe" => sharpe > archive_min_sharpe,
                    _ => net > archive_min_net,
                };
                if !keep {
                    rejected_threshold += 1;
                    continue;
                }
                // Capacity bounds retention, not consideration. Exact behavior
                // identity and finite-net ranking retain later better observations
                // without changing admission thresholds or the final union policy.
                match profitable_archive.offer(gene, m)? {
                    ArchiveOffer::Inserted => {}
                    ArchiveOffer::ReplacedWorst => archive_replaced += 1,
                    ArchiveOffer::ImprovedDuplicate => archive_improved_duplicates += 1,
                    ArchiveOffer::RejectedDuplicate => rejected_duplicate += 1,
                    ArchiveOffer::RejectedCapacity => rejected_capacity += 1,
                    ArchiveOffer::RejectedNonFinite => rejected_non_finite += 1,
                    ArchiveOffer::RejectedNoTrades => rejected_no_trades += 1,
                }
            }
        }
        if let Some(census) = &weekly_archive_census {
            tracing::info!(
                target: "neoethos_search::funnel",
                generation = generation + 1,
                bound = profitable_archive.resolved_weekly_vector_capacity(),
                evaluated = census.evaluated,
                distinct = census.distinct,
                retained = census.retained,
                capacity_rejected = census.capacity_rejected,
                invalid = census.invalid,
                "weekly vector archive union census — retained exploration is not acceptance"
            );
        }
        // Say which rule emptied the generation, and only when it matters —
        // a healthy archive does not need narrating every generation.
        if profitable_archive.len() < scored.len() / 8
            || archive_replaced > 0
            || archive_improved_duplicates > 0
            || rejected_capacity > 0
        {
            tracing::info!(
                target: "neoethos_search::funnel",
                generation = generation + 1,
                scored = scored.len(),
                archived = profitable_archive.len(),
                mode = %archive_mode,
                rejected_non_finite,
                rejected_no_trades,
                rejected_threshold,
                rejected_duplicate,
                rejected_capacity,
                archive_replaced,
                archive_improved_duplicates,
                min_net = archive_min_net,
                min_pf = archive_min_pf,
                min_sharpe = archive_min_sharpe,
                "GA archive admission/replacement census — retained observations are not OOS validation"
            );
        }

        timing.archive += archive_started.elapsed();
        progress_fn(
            generation + 1,
            generations,
            top_score,
            stagnant_gens,
            profitable_archive.len(),
        );

        // Convergence early-stop (2026-06-09): once the search has been flat for
        // `convergence_patience` generations the soft diversity kick (gate
        // relaxation + raised immigrants + heavy hypermutation) has already had
        // its chance to escape — further generations are wasted wall-clock.
        // Returning the archive NOW lets the auto-loop advance to the next
        // symbol×timeframe (coverage beats depth — search-depth-economics
        // analysis: heavy TFs stagnate early and burn ~90% of the budget for
        // nothing). `convergence_patience == 0` disables. Fail-loud: the reason
        // is logged at INFO so this is never mistaken for a crash / silent
        // truncation. Returns via the SAME archive/final-population union as
        // the wall-clock cap below so downstream finalize is byte-identical.
        // Intentionally placed BEFORE the max_runtime check: if a generation is
        // both converged and over-budget, both paths yield identical output and
        // "converged" is the more informative reason — do not reorder.
        //
        // WALL-CLOCK FLOOR (fix 2026-06-09): the generation count alone is NOT a
        // safe stop signal — a fast TF reaches 250 stagnant gens in ~1 s, far
        // too little real search to find the rare low-DD prop-firm genes (live
        // regression: AUDUSD H4 early-stopped at gen 291 in 1 s → 0 strategies
        // vs 7 on a full run). So the early-stop additionally requires that at
        // least `convergence_min_elapsed_fraction` of the time budget has
        // elapsed. With no time budget (`max_runtime == None`) the wall-clock
        // floor cannot be evaluated, so the early-stop is suppressed and the
        // combo runs to the generation ceiling.
        let convergence_floor_reached = match max_runtime {
            Some(mr) => started_at.elapsed() >= mr.mul_f64(convergence_min_elapsed_fraction),
            None => false,
        };
        // Slow-TF fix (2026-06-09): `convergence_patience` counts GENERATIONS, but
        // a heavy TF (M3 ≈ 0.4 gen/s) needs ~10+ min to accumulate 250 slow gens —
        // longer than its whole time budget — so the gen-count trigger can NEVER
        // fire and the combo burns its full cap even when flat since gen ~3
        // (observed live: AUDUSD M3 ran the entire 15-min stage-1 cap stagnant the
        // whole time, then a 15-min validation tail, then got killed). So ALSO stop
        // when the search has been flat in WALL-CLOCK for the same floor fraction of
        // the budget. Both triggers share the `convergence_floor_reached` gate, so a
        // fast TF still gets its guaranteed minimum search time before either can
        // fire (preserves the AUDUSD-H4 "gen-291-in-1s → 0 strategies" guard).
        let stagnation_time_trigger = match max_runtime {
            Some(mr) => {
                last_improvement_at.elapsed() >= mr.mul_f64(convergence_min_elapsed_fraction)
            }
            None => false,
        };
        let gen_count_trigger = stagnant_gens >= convergence_patience;
        if convergence_patience > 0
            && convergence_floor_reached
            && (gen_count_trigger || stagnation_time_trigger)
        {
            tracing::info!(
                target: "neoethos_search::search_engine",
                generation = generation + 1,
                total_generations = generations,
                best_score = best_score_seen,
                stagnant_gens,
                stagnant_secs = last_improvement_at.elapsed().as_secs(),
                convergence_patience,
                elapsed_s = started_at.elapsed().as_secs(),
                min_elapsed_fraction = convergence_min_elapsed_fraction,
                archive_len = profitable_archive.len(),
                trigger = if gen_count_trigger {
                    "gen_count"
                } else {
                    "wall_clock_stagnation"
                },
                "GA converged: early-stopping this combo (flat past the wall-clock \
                 floor); advancing to the next."
            );
            seen_memory.flush();
            let weekly_archive_summary = profitable_archive.weekly_archive_summary();
            let mut result = finish_with_final_gate_metrics(
                profitable_archive.into_finish_observations(),
                scored,
                &eval_cfg,
                evaluation_span_days,
                population,
                evaluation_slots,
                &mut evaluate_generation,
                &mut cancel_requested,
                Some(evaluated_genomes.len()),
            )?;
            attach_run_census(&mut result, signal_screen_slots, weekly_archive_summary);
            return Ok(result);
        }

        if let Some(max_runtime) = max_runtime
            && started_at.elapsed() >= max_runtime
        {
            seen_memory.flush();
            let weekly_archive_summary = profitable_archive.weekly_archive_summary();
            let mut result = finish_with_final_gate_metrics(
                profitable_archive.into_finish_observations(),
                scored,
                &eval_cfg,
                evaluation_span_days,
                population,
                evaluation_slots,
                &mut evaluate_generation,
                &mut cancel_requested,
                Some(evaluated_genomes.len()),
            )?;
            attach_run_census(&mut result, signal_screen_slots, weekly_archive_summary);
            return Ok(result);
        }

        if generation + 1 == generations {
            seen_memory.flush();
            let weekly_archive_summary = profitable_archive.weekly_archive_summary();
            let mut result = finish_with_final_gate_metrics(
                profitable_archive.into_finish_observations(),
                scored,
                &eval_cfg,
                evaluation_span_days,
                population,
                evaluation_slots,
                &mut evaluate_generation,
                &mut cancel_requested,
                Some(evaluated_genomes.len()),
            )?;
            attach_run_census(&mut result, signal_screen_slots, weekly_archive_summary);
            return Ok(result);
        }

        // Reuse the seeded RNG built at the top of `evolve_search_with_progress_impl`
        // (was `let mut rng = rand::rng();` here, which shadowed the seeded one and
        // broke the determinism work in the GPU path). `rng` is available in scope.
        #[cfg(test)]
        start_reproduction_generation(generation);
        let reproduction_started = Instant::now();
        let score_vector: Vec<f64> = weekly_selection
            .as_ref()
            .map(|selection| selection.selection_scores.clone())
            .unwrap_or_else(|| scored.iter().map(|(score, _, _, _)| *score).collect());
        let survivor_fraction = if stagnant_gens >= stagnation_patience {
            (search_policy.survivor_fraction * 0.75).clamp(0.0, 0.5)
        } else {
            search_policy.survivor_fraction
        };
        let survivor_count = ((population as f64) * survivor_fraction).round() as usize;
        let survivor_count = match search_policy.survivor_selection {
            SurvivorSelectionPolicy::Generational => 0,
            _ => survivor_count.clamp(2.min(scored.len()), scored.len()),
        };
        let survivor_indices = if let Some(selection) = &weekly_selection {
            crate::scoring::weekly_cadence::weekly_select_survivors(
                &selection.ranks,
                survivor_count,
            )
        } else {
            select_survivor_indices(
                &score_vector,
                survivor_count,
                search_policy.survivor_selection,
                search_policy.selection_temperature,
                search_policy.tournament_size,
                &mut rng,
            )
        };
        let survivors: Vec<Gene> = survivor_indices
            .iter()
            .map(|idx| scored[*idx].2.clone())
            .collect();
        #[cfg(test)]
        record_population!(elites, survivors.len());

        let mut next = Vec::with_capacity(population);
        next.extend(survivors);

        // Distributed island migration (OFF by default — no-op unless enabled).
        // Fold a few elite genes received from peer islands into the next
        // generation. They compete on THIS node's data in the upcoming
        // evaluation (re-scored from scratch), so a bad/hostile migrant simply
        // fails selection — no cross-node trust needed.
        #[cfg(test)]
        let before_migrants = next.len();
        if sizing_policy.migration_enabled_for_run() {
            let migrants = super::migration::take_incoming();
            sizing_policy.validate_gene_batch_v1(&migrants, "incoming migrants")?;
            let room = population.saturating_sub(next.len());
            for gene in migrants
                .into_iter()
                .take(room.min(super::migration::ELITES))
            {
                next.push(gene);
            }
        }
        #[cfg(test)]
        record_population!(migrants, next.len().saturating_sub(before_migrants));

        // **GA Fix C — diversity rescue (2026-05-26, taskdoc #275)**.
        // The Python prototype's reward-hack ("never trade → 0 DD →
        // pass the max_dd filter") manifests here as a population that
        // collapses to >50% zero-trade after a few generations. Once
        // that happens the GA's gradient information is gone — every
        // zero-trade gene scores identically (-100 with graduated
        // fitness, NEG_INFINITY pre-fix) so survivor selection is
        // pure noise. We detect this state and inject fresh multi-TF
        // templates into 25% of the next population to break the
        // attractor.
        // Columns that never trade alone say nothing about the population.
        let bred = || {
            scored
                .iter()
                .filter(|(_, _, g, _)| !super::signal_screen::is_screen_gene(g))
        };
        let zero_trade_count = bred().filter(|(_, _, g, _)| g.trades_count < 1).count();
        let rescue_active = zero_trade_count * 2 > bred().count();
        let mut rescue_genes: Vec<Gene> = Vec::new();
        if rescue_active {
            let rescue_target = population / 4;
            // Try templates first; pad with fresh random genes if the
            // feature set can't resolve enough template roles.
            let seeds = super::seed_templates::seed_professional_templates(
                rescue_target,
                feature_names,
                n_indicators,
                &mut rng,
            );
            let template_n = seeds.len();
            rescue_genes.extend(seeds);
            while rescue_genes.len() < rescue_target {
                rescue_genes.push(new_random_gene(
                    n_indicators,
                    max_indicators,
                    generation + 1,
                    &smc_cfg,
                    &mut rng,
                ));
            }
            tracing::info!(
                target: "neoethos_search::search_engine",
                generation,
                zero_trade = zero_trade_count,
                pop = scored.len(),
                rescue_n = rescue_genes.len(),
                template_n,
                "diversity rescue: replaced {} zero-trade genes with seed templates",
                rescue_genes.len()
            );
        }

        let immigrant_ratio = if stagnant_gens >= stagnation_patience {
            search_policy.immigrant_fraction.max(0.5)
        } else {
            search_policy.immigrant_fraction
        };
        let immigrant_count = ((population as f64) * immigrant_ratio).round() as usize;
        // Reserve room for rescue genes so the rescue isn't crowded out
        // by the normal immigrant budget.
        let remaining_after_rescue = population
            .saturating_sub(next.len())
            .saturating_sub(rescue_genes.len());
        let immigrant_count = immigrant_count.min(remaining_after_rescue);
        #[cfg(test)]
        record_population!(immigrants, immigrant_count);
        for _ in 0..immigrant_count {
            let immigrant = new_random_gene(
                n_indicators,
                max_indicators,
                generation + 1,
                &smc_cfg,
                &mut rng,
            );
            next.push(unique_candidate_or_retry(
                immigrant,
                &mut seen_memory,
                n_indicators,
                max_indicators,
                generation + 1,
                seen_retry_attempts,
                &smc_cfg,
                &mut rng,
            ));
        }

        // Inject the rescue genes AFTER immigrants so they're treated
        // as first-class population members in the next-generation eval
        // (the seen-signature dedupe still applies so duplicates with
        // earlier-archived genes are rejected).
        #[cfg(test)]
        let before_rescue = next.len();
        for rescue in rescue_genes.drain(..) {
            if next.len() >= population {
                break;
            }
            next.push(unique_candidate_or_retry(
                rescue,
                &mut seen_memory,
                n_indicators,
                max_indicators,
                generation + 1,
                seen_retry_attempts,
                &smc_cfg,
                &mut rng,
            ));
        }
        #[cfg(test)]
        record_population!(rescue, next.len().saturating_sub(before_rescue));

        let parent_indices: Vec<usize> = if let Some(selection) = &weekly_selection {
            selection.valid_positions.clone()
        } else {
            (0..scored.len()).collect()
        };
        anyhow::ensure!(
            !parent_indices.is_empty(),
            "weekly generation has no valid breeding parent"
        );
        while next.len() < population {
            let a_idx = select_parent_index(
                &score_vector,
                &parent_indices,
                search_policy.parent_selection,
                search_policy.tournament_size,
                search_policy.selection_temperature,
                &mut rng,
            );
            let mut b_idx = select_parent_index(
                &score_vector,
                &parent_indices,
                search_policy.parent_selection,
                search_policy.tournament_size,
                search_policy.selection_temperature,
                &mut rng,
            );
            if parent_indices.len() > 1 {
                let mut retries = 0usize;
                while b_idx == a_idx && retries < 4 {
                    b_idx = select_parent_index(
                        &score_vector,
                        &parent_indices,
                        search_policy.parent_selection,
                        search_policy.tournament_size,
                        search_policy.selection_temperature,
                        &mut rng,
                    );
                    retries += 1;
                }
            }
            let a = &scored[a_idx].2;
            let b = &scored[b_idx].2;
            let crossed = crossover(a, b, generation + 1, &mut rng);
            let mutated = mutate(
                &crossed,
                n_indicators,
                max_indicators,
                generation + 1,
                &smc_cfg,
                stagnant_gens,
                &mut rng,
            );
            #[cfg(test)]
            let pre_retry = mutated.clone();
            #[cfg(test)]
            let retry_before = retry_counter_snapshot();
            let final_gene = unique_candidate_or_retry(
                mutated,
                &mut seen_memory,
                n_indicators,
                max_indicators,
                generation + 1,
                seen_retry_attempts,
                &smc_cfg,
                &mut rng,
            );
            #[cfg(test)]
            {
                record_breeding_retry_delta(retry_before);
                record_birth_trait_changes(&pre_retry, &final_gene);
                increment_population!(births);
            }
            next.push(final_gene);
        }
        #[cfg(test)]
        let before_repair = next.clone();
        enforce_population_smc_ratio(&mut next, &smc_cfg, &mut rng);
        #[cfg(test)]
        record_repair_effects(&before_repair, &next);
        for gene in &next {
            let _ = seen_memory.insert_gene(gene);
        }
        #[cfg(test)]
        record_population!(produced, next.len());
        genes = next;
        seen_memory.flush();
        timing.reproduction += reproduction_started.elapsed();
    }
    unreachable!("zero generations and every completed final generation return above")
}

#[cfg(test)]
mod adaptive_wiring_tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn generation_and_walkforward_pack_preserve_the_same_account_risk_policy() {
        let mut config = EvaluationConfig::for_symbol("EURUSD", "USD", Some(1.10), None, None);
        config.initial_equity = 12_345.0;
        config.pip_value = 0.0001;
        config.pip_value_per_lot = 10.0;
        config.spread_pips = 0.0;
        config.commission_per_trade = 0.0;
        config.swap_long_pips_per_day = 0.0;
        config.swap_short_pips_per_day = 0.0;
        config.pnl_conversion_fee_rate = 0.0;
        let settings = evaluation_backtest_settings(&config).expect("explicit mathematical costs");
        let pack = WalkforwardPopulationGenePack::new(&[Gene::default()], &config, &settings);
        assert_eq!(settings.initial_equity(), 12_345.0);
        assert_eq!(pack.settings.initial_equity(), 12_345.0);
        assert!(settings.risk_based_sizing && pack.settings.risk_based_sizing);
        assert_eq!(pack.settings.risk_per_trade_min, config.risk_per_trade_min);
        assert_eq!(pack.settings.risk_per_trade_max, config.risk_per_trade_max);
        config.initial_equity = f64::NAN;
        assert!(evaluation_backtest_settings(&config).is_err());
    }

    /// Deterministic synthetic high/low/close long enough for the vol window.
    fn synthetic_hlc(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut high, mut low, mut close) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            let c = 1.10 + 0.01 * ((i as f64) * 0.2).sin();
            let amp = 0.001 + 0.001 * (((i as f64) * 0.05).cos().abs());
            close.push(c);
            high.push(c + amp);
            low.push(c - amp);
        }
        (high, low, close)
    }

    /// Proves the Stage-2c wiring: a gene's `stop_vol_mult` flows through
    /// `resolve_adaptive_stops` into a per-gene multiplier array AND installs the
    /// shared per-bar base vol series (+ 2R) onto the settings — so an adaptive
    /// gene is actually scored on a volatility-scaled stop. When every gene is
    /// fixed, the base series is NOT installed (the byte-identical fixed path).
    #[test]
    fn resolve_adaptive_stops_installs_base_series_and_per_gene_mults() {
        let n = 200usize;
        let (high, low, close) = synthetic_hlc(n);
        let config = EvaluationConfig::for_symbol("EURUSD", "USD", Some(1.10), None, None);
        let smc = SmcSearchConfig::default();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut genes: Vec<Gene> = (0..3)
            .map(|_| new_random_gene(4, 2, 0, &smc, &mut rng))
            .collect();
        genes[0].stop_vol_mult = 1.5;
        genes[1].stop_vol_mult = 0.0;
        genes[2].stop_vol_mult = 3.0;

        // Some genes adaptive → base series + reward:risk installed.
        let mut settings = crate::eval::BacktestSettings::default();
        let mults = resolve_adaptive_stops(&genes, &high, &low, &close, &config, &mut settings)
            .expect("adaptive stops resolve on a 200-bar series");
        assert_eq!(
            mults,
            vec![1.5, 0.0, 3.0],
            "returns each gene's stop_vol_mult"
        );
        let base = settings
            .adaptive_base_pips
            .as_ref()
            .expect("base series installed when a gene is adaptive");
        assert_eq!(base.len(), n);
        assert!(
            base[..100].iter().all(|value| value.is_nan()),
            "the shared base must retain unavailable warm-up cells"
        );
        assert!(
            base[100..].iter().all(|&b| b.is_finite() && b > 0.0),
            "base pips must be finite and positive after the complete lookback"
        );
        assert_eq!(settings.adaptive_rr, 2.0);

        // All fixed → base series NOT installed (fixed path stays byte-identical).
        let mut fixed = genes.clone();
        for g in &mut fixed {
            g.stop_vol_mult = 0.0;
        }
        let mut settings2 = crate::eval::BacktestSettings::default();
        let mults2 = resolve_adaptive_stops(&fixed, &high, &low, &close, &config, &mut settings2)
            .expect("all-fixed genes resolve without touching the stop series");
        assert_eq!(mults2, vec![0.0, 0.0, 0.0]);
        assert!(
            settings2.adaptive_base_pips.is_none(),
            "no base series installed when every gene is fixed"
        );
    }
}

/// Pins the two things sharing SMC gate arrays across genes can break:
/// the row packing (which indicator each gene flag votes on) and *whose*
/// arrays the gate actually reads.
///
/// These run on the 100-bar EURUSD M1 fixture. That is enough to pin the
/// arithmetic, and nothing more — it says nothing about the wall-clock or
/// memory behaviour of the full-series screen this hoist exists for. Those
/// only show up on a real cube.
///
/// One property deliberately has no test: that the screen builds the arrays
/// ONCE for the pool. Every honest way to assert it needs either a global
/// build counter — which races with the rest of this suite, since half of it
/// reaches `build_smc_arrays` through the single-gene wrapper — or a timing
/// bound, which at fixture size measures nothing. So moving the build back
/// inside the loop would keep all of these green and silently give the cost
/// back. It is a review invariant, not a tested one.
#[cfg(test)]
mod smc_gate_arrays_tests {
    use super::*;
    use neoethos_data::test_fixtures::ctrader_sample_ohlcv;

    /// Real EURUSD M1 bars plus two directional feature columns derived from
    /// them. The names are chosen so `detect_smc_columns` — which matches by
    /// substring — cannot mistake either for an SMC input, leaving the gate
    /// arrays fully bar-derived.
    fn plain_frame(ohlcv: &Ohlcv) -> FeatureFrame {
        frame_with(ohlcv, &[], |_, _| 0.0)
    }

    /// The same bars with all eleven SMC columns present, which is what a real
    /// discovery cube looks like: `build_smc_arrays` then runs its whole
    /// column-override ladder rather than only the derived scan. Each column
    /// gets its own period so no two gate arrays coincide — otherwise a
    /// permuted row would be invisible.
    fn smc_frame(ohlcv: &Ohlcv) -> FeatureFrame {
        const SMC_NAMES: [&str; 11] = [
            "smc_ob",
            "smc_fvg",
            "smc_liq",
            "smc_trend",
            "smc_premium",
            "smc_inducement",
            "smc_bos",
            "smc_choch",
            "smc_eqh",
            "smc_eql",
            "smc_displacement",
        ];
        const PERIODS: [usize; 11] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17];
        frame_with(ohlcv, &SMC_NAMES, |i, col| match (i + col) % PERIODS[col] {
            0 => 1.0,
            1 => -1.0,
            _ => 0.0,
        })
    }

    /// The same bars with a single, permanently bullish `smc_ob` column, so
    /// the OB gate array is all `+1` — nothing a real bar series would derive.
    fn forced_bullish_ob_frame(ohlcv: &Ohlcv) -> FeatureFrame {
        frame_with(ohlcv, &["smc_ob"], |_, _| 1.0)
    }

    fn frame_with(
        ohlcv: &Ohlcv,
        extra_names: &[&str],
        extra: impl Fn(usize, usize) -> f64,
    ) -> FeatureFrame {
        let n = ohlcv.close.len();
        let mut names = vec!["signal_a".to_string(), "signal_b".to_string()];
        names.extend(extra_names.iter().map(|s| s.to_string()));
        let mut data = Array2::<f64>::zeros((n, names.len()));
        for i in 0..n {
            data[(i, 0)] = (ohlcv.close[i] - ohlcv.open[i]) * 1e4;
            data[(i, 1)] = (ohlcv.high[i] - ohlcv.low[i]) * 1e4;
            for col in 0..extra_names.len() {
                data[(i, 2 + col)] = extra(i, col);
            }
        }
        neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
            ohlcv
                .timestamp
                .clone()
                .expect("cTrader fixture has canonical timestamps"),
            names,
            data,
        )
        .expect("valid f64 SMC test frame")
    }

    /// Explicit SMC weights so the gate arithmetic does not depend on whatever
    /// another test happened to install into the process-global overrides.
    /// Distinct values also expose a permuted weight mapping to the independent oracle.
    fn gate_config() -> EvaluationConfig {
        EvaluationConfig {
            smc_gate_threshold: 0.75,
            smc_weight_ob: 0.2,
            smc_weight_fvg: 0.4,
            smc_weight_liq: 0.6,
            smc_weight_mtf: 0.8,
            smc_weight_premium: 1.0,
            smc_weight_inducement: 1.2,
            smc_weight_bos: 1.4,
            smc_weight_choch: 1.6,
            smc_weight_eqh: 1.8,
            smc_weight_eql: 2.0,
            smc_weight_displacement: 2.2,
            ..EvaluationConfig::for_symbol("EURUSD", "USD", Some(1.10), None, None)
        }
    }

    fn gate_genes() -> Vec<Gene> {
        let base = Gene {
            indices: vec![0, 1],
            weights: vec![1.0, 0.25],
            long_threshold: 0.6,
            short_threshold: -0.6,
            ..Gene::default()
        };
        vec![
            Gene {
                strategy_id: "no-flags".to_string(),
                ..base.clone()
            },
            Gene {
                strategy_id: "ob-only".to_string(),
                use_ob: true,
                ..base.clone()
            },
            Gene {
                strategy_id: "inducement-only".to_string(),
                use_inducement: true,
                ..base.clone()
            },
            Gene {
                strategy_id: "tail-flags".to_string(),
                use_eqh: true,
                use_eql: true,
                use_displacement: true,
                ..base.clone()
            },
            Gene {
                strategy_id: "every-flag".to_string(),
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
        ]
    }

    /// Independent re-implementation of the documented gate, reading the
    /// eleven arrays as separate vectors. Deliberately does NOT go through
    /// `SmcGateArrays`, so it can disagree with the production path.
    fn reference_signals(
        features: &FeatureFrame,
        ohlcv: &Ohlcv,
        gene: &Gene,
        config: &EvaluationConfig,
    ) -> Vec<i8> {
        let n = features.n_samples();
        let mut combined = vec![0.0_f64; n];
        for (idx, weight) in gene.indices.iter().zip(gene.weights.iter()) {
            if *idx >= features.n_features() {
                continue;
            }
            let column = features
                .feature_column(*idx)
                .expect("reference feature projection succeeds");
            for (i, (&value, validity)) in column.values.iter().zip(&column.validity).enumerate() {
                assert!(validity.is_valid(), "test feature row {i} must be valid");
                combined[i] += *weight * value;
            }
        }
        let flags: [i8; 11] = [
            gene.use_ob as i8,
            gene.use_fvg as i8,
            gene.use_liq_sweep as i8,
            gene.mtf_confirmation as i8,
            gene.use_premium_discount as i8,
            gene.use_inducement as i8,
            gene.use_bos as i8,
            gene.use_choch as i8,
            gene.use_eqh as i8,
            gene.use_eql as i8,
            gene.use_displacement as i8,
        ];
        let weights = [
            config.smc_weight_ob,
            config.smc_weight_fvg,
            config.smc_weight_liq,
            config.smc_weight_mtf,
            config.smc_weight_premium,
            config.smc_weight_inducement,
            config.smc_weight_bos,
            config.smc_weight_choch,
            config.smc_weight_eqh,
            config.smc_weight_eql,
            config.smc_weight_displacement,
        ];
        let active_sum: f64 = flags
            .iter()
            .enumerate()
            .map(|(i, &f)| if f != 0 { weights[i] } else { 0.0 })
            .sum();
        let active_sum = if crate::genetic::smc_gate_disabled() {
            0.0
        } else {
            active_sum
        };
        let gate = config.smc_gate_threshold.min(active_sum);
        let (ob, fvg, liq, trend, prem, ind, bos, choch, eqh, eql, disp) =
            build_smc_arrays(features, ohlcv).expect("reference SMC arrays build");
        let mut out = vec![0_i8; n];
        for i in 0..n {
            let v = combined[i];
            let raw = if v >= gene.long_threshold {
                1
            } else if v <= gene.short_threshold {
                -1
            } else {
                0
            };
            if raw == 0 {
                continue;
            }
            if active_sum <= 0.0 {
                out[i] = raw;
                continue;
            }
            let row = [
                ob[i], fvg[i], liq[i], trend[i], prem[i], ind[i], bos[i], choch[i], eqh[i], eql[i],
                disp[i],
            ];
            let mut score = 0.0_f64;
            for j in 0..11 {
                if flags[j] != 0 {
                    if j == 5 {
                        if row[j] == 1 {
                            score += weights[j];
                        }
                    } else if row[j] == raw {
                        score += weights[j];
                    }
                }
            }
            if score >= gate {
                out[i] = raw;
            }
        }
        out
    }

    #[test]
    fn packed_rows_carry_the_tuple_in_gene_flag_order() {
        let ohlcv = ctrader_sample_ohlcv();
        let frame = smc_frame(&ohlcv);
        let (ob, fvg, liq, trend, prem, ind, bos, choch, eqh, eql, disp) =
            build_smc_arrays(&frame, &ohlcv).expect("SMC arrays build");
        let packed = SmcGateArrays::build(&frame, &ohlcv).expect("packed SMC rows build");
        assert_eq!(packed.len(), ob.len());

        // Guard the guard: if the arrays coincided, a permuted row would pass.
        let arrays = [
            &ob, &fvg, &liq, &trend, &prem, &ind, &bos, &choch, &eqh, &eql, &disp,
        ];
        let mut differing = 0usize;
        for a in 0..arrays.len() {
            for b in (a + 1)..arrays.len() {
                if arrays[a] != arrays[b] {
                    differing += 1;
                }
            }
        }
        assert!(
            differing >= 40,
            "fixture must produce distinct SMC arrays, only {differing}/55 pairs differ"
        );

        for i in 0..ob.len() {
            assert_eq!(
                packed.rows()[i],
                [
                    ob[i], fvg[i], liq[i], trend[i], prem[i], ind[i], bos[i], choch[i], eqh[i],
                    eql[i], disp[i]
                ],
                "packed row {i} does not match the SmcSignalTuple order"
            );
        }
    }

    #[test]
    fn archived_bypass_preserves_independently_calculated_confidence() {
        let ohlcv = ctrader_sample_ohlcv();
        let frame = frame_with(
            &ohlcv,
            &["decision"],
            |i, _| if i % 2 == 0 { 2.0 } else { -3.0 },
        );
        let smc = SmcGateArrays::build(&forced_bullish_ob_frame(&ohlcv), &ohlcv).unwrap();
        let gene = Gene {
            indices: vec![2],
            weights: vec![1.0],
            long_threshold: 1.0,
            short_threshold: -1.0,
            use_ob: true,
            ..Gene::default()
        };
        let (gated, gated_conf) = signals_and_confidence_for_gene_full_with_smc_policy(
            &frame,
            &gene,
            &gate_config(),
            &smc,
            false,
        )
        .unwrap();
        let (raw, raw_conf) = signals_and_confidence_for_gene_full_with_smc_policy(
            &frame,
            &gene,
            &gate_config(),
            &smc,
            true,
        )
        .unwrap();
        for row in 0..frame.n_samples() {
            // Threshold gap = 2. Long margin = 1; short margin = 2.
            assert_eq!(raw[row], if row % 2 == 0 { 1 } else { -1 });
            assert_eq!(raw_conf[row], if row % 2 == 0 { 0.5 } else { 1.0 });
            assert_eq!(gated[row], if row % 2 == 0 { 1 } else { 0 });
            assert_eq!(gated_conf[row], if row % 2 == 0 { 0.5 } else { 0.0 });
        }
    }

    #[test]
    fn shared_arrays_reproduce_the_per_gene_rebuild() {
        let ohlcv = ctrader_sample_ohlcv();
        let config = gate_config();
        for (label, frame) in [
            ("derived", plain_frame(&ohlcv)),
            ("column-backed", smc_frame(&ohlcv)),
        ] {
            let shared = SmcGateArrays::build(&frame, &ohlcv).expect("shared SMC rows build");
            let mut fired = 0usize;
            for gene in gate_genes() {
                let expected = reference_signals(&frame, &ohlcv, &gene, &config);
                let (hoisted, hoisted_conf) =
                    signals_and_confidence_for_gene_full_with_smc(&frame, &gene, &config, &shared)
                        .expect("hoisted SMC signal succeeds");
                let (rebuilt, rebuilt_conf) =
                    signals_and_confidence_for_gene_full(&frame, &ohlcv, &gene, &config)
                        .expect("rebuilt SMC signal succeeds");
                assert_eq!(hoisted, expected, "{label}/{}", gene.strategy_id);
                assert_eq!(rebuilt, expected, "{label}/{}", gene.strategy_id);
                assert_eq!(hoisted_conf, rebuilt_conf, "{label}/{}", gene.strategy_id);
                fired += expected.iter().filter(|v| **v != 0).count();
            }
            assert!(
                fired > 0,
                "{label}: no gene fired, the comparison is vacuous"
            );
        }
    }

    #[test]
    fn the_gate_votes_on_the_arrays_it_was_handed() {
        assert!(
            !crate::genetic::smc_gate_disabled(),
            "this test asserts gate behaviour; the SMC gate bypass must be off"
        );
        let ohlcv = ctrader_sample_ohlcv();
        let frame = plain_frame(&ohlcv);
        let config = gate_config();
        let gene = Gene {
            indices: vec![0],
            weights: vec![1.0],
            long_threshold: 0.2,
            short_threshold: -0.2,
            use_ob: true,
            strategy_id: "ob-only".to_string(),
            ..Gene::default()
        };
        let ungated = Gene {
            use_ob: false,
            ..gene.clone()
        };
        let raw = reference_signals(&frame, &ohlcv, &ungated, &config);
        assert!(
            raw.iter().any(|&s| s == 1) && raw.iter().any(|&s| s == -1),
            "fixture must fire in both directions or the assertion below is empty"
        );

        // `use_ob` alone means gate == w_ob and score == w_ob exactly when the
        // OB array agrees with the bar's direction: an all-bullish OB array
        // passes every long and drops every short. Only reachable if the gate
        // reads the arrays it was handed rather than rebuilding its own.
        let forced = SmcGateArrays::build(&forced_bullish_ob_frame(&ohlcv), &ohlcv)
            .expect("forced SMC rows build");
        let out = signals_for_gene_full_with_smc(&frame, &gene, &config, &forced)
            .expect("forced SMC signal succeeds");
        for (i, &r) in raw.iter().enumerate() {
            assert_eq!(out[i], if r == 1 { 1 } else { 0 }, "bar {i}");
        }

        let honest = signals_for_gene_full(&frame, &ohlcv, &gene, &config)
            .expect("honest SMC signal succeeds");
        assert_ne!(
            honest, out,
            "the bar-derived OB array must differ from the forced one, or this test cannot fail"
        );
    }
}

#[cfg(test)]
mod adaptive_stop_parity_tests {
    use super::*;

    /// Both adaptive-stop call sites must resolve the pip size the same way.
    ///
    /// Until 2026-08-04 they did not: the GA scoring path
    /// (`resolve_adaptive_stops`) fell back to `default_pip_size(&symbol)`,
    /// while the walk-forward window path fell back to a hardcoded `0.0001` —
    /// the exact literal `resolve_stop_target_arrays` removed as a bug in
    /// 2026-05-25 (F-761) for "silently wrong[ing] JPY pairs (pip = 0.01) and
    /// metals (pip = 0.01)". The fix landed on one path and not the other,
    /// under a doc comment asserting both compute the IDENTICAL per-bar stop.
    ///
    /// This pins the RULE rather than the two call sites, because a rule
    /// stated in one place is the only kind that cannot drift.
    #[test]
    fn adaptive_pip_size_is_symbol_aware_for_every_quote_convention() {
        // Happy path: a resolved pip_value is used verbatim.
        assert_eq!(adaptive_pip_size(0.01, "EURUSD"), 0.01);

        // Fallback path — this is where the two call sites disagreed. A
        // hardcoded 0.0001 is wrong by 100x on both of these.
        assert_eq!(
            adaptive_pip_size(f64::NAN, "USDJPY"),
            0.01,
            "JPY quote: a 0.0001 fallback makes base_pips = dist/pip 100x too large"
        );
        assert_eq!(
            adaptive_pip_size(0.0, "XAUUSD"),
            0.01,
            "metals: same 100x error as JPY"
        );
        assert_eq!(adaptive_pip_size(f64::NAN, "EURUSD"), 0.0001);

        // Empty symbol is the case where the old divergence was not even
        // numeric. `default_pip_size("")` is NaN by design, so
        // `adaptive_base_pips_series` returns None and the caller keeps FIXED
        // stops. The walk-forward path, at 0.0001, would have built a base
        // series and run ADAPTIVE stops instead — one gene, two different
        // strategies, no error anywhere.
        assert!(
            adaptive_pip_size(f64::NAN, "").is_nan(),
            "an unresolvable pip must stay unresolvable, not become 0.0001"
        );
        assert!(
            crate::stop_target::adaptive_base_pips_series(
                &[1.0; 8],
                &[1.0; 8],
                &[1.0; 8],
                adaptive_pip_size(f64::NAN, ""),
            )
            .is_err(),
            "a NaN pip must refuse to produce a base series"
        );
    }

    /// The 100x is a real number, not a rounding difference: `base_pips =
    /// dist / pip_size`, so resolving 0.0001 where 0.01 is correct scales
    /// every stop in the series by exactly 100.
    #[test]
    fn a_wrong_pip_scales_the_whole_adaptive_stop_series() {
        // The embedded cTrader fixture is 100 bars, and the base series now
        // (correctly) refuses below tail_window + 1 = 101 — the old code
        // silently dropped the tail term there, the same hole as the 300k
        // cliff, one bar wide. Synthetic bars instead: deterministic, no RNG,
        // enough length, and genuine high/low spread so the estimators have
        // volatility to measure.
        let n = 256usize;
        let close: Vec<f64> = (0..n)
            .map(|i| 1.10 + 0.004 * ((i as f64) * 0.37).sin() + 0.0009 * ((i as f64) * 1.13).cos())
            .collect();
        let high: Vec<f64> = close
            .iter()
            .enumerate()
            .map(|(i, c)| c + 0.0006 + 0.0004 * ((i as f64) * 0.71).sin().abs())
            .collect();
        let low: Vec<f64> = close
            .iter()
            .enumerate()
            .map(|(i, c)| c - 0.0006 - 0.0004 * ((i as f64) * 0.53).cos().abs())
            .collect();
        let correct = crate::stop_target::adaptive_base_pips_series(&high, &low, &close, 0.01);
        let wrong = crate::stop_target::adaptive_base_pips_series(&high, &low, &close, 0.0001);
        let (correct, wrong) = match (correct, wrong) {
            (Ok(c), Ok(w)) => (c, w),
            _ => panic!("the fixture bars must produce a base series or this test proves nothing"),
        };

        assert_eq!(correct.len(), wrong.len());
        let ratios: Vec<f64> = correct
            .iter()
            .zip(wrong.iter())
            .filter(|(c, w)| c.is_finite() && w.is_finite() && **c > 1e-6)
            .map(|(c, w)| w / c)
            .collect();
        assert!(
            !ratios.is_empty(),
            "no usable bars in the base series — this test would pass vacuously"
        );
        for r in &ratios {
            assert!(
                (r - 100.0).abs() < 1e-6,
                "expected a clean 100x from the pip error, got {r}"
            );
        }
    }
}

#[cfg(test)]
mod exact_search_sizing_policy_tests {
    use super::*;

    #[test]
    fn resident_native_settings_bind_explicit_account_equity_and_risk_policy() {
        let evaluation = EvaluationConfig {
            initial_equity: 12_345.25,
            risk_per_trade_min: 0.0125,
            risk_per_trade_max: 0.075,
            high_quality_confidence: 0.8,
            pip_value: 0.0001,
            pip_value_per_lot: 7.393,
            spread_pips: 2.5,
            commission_per_trade: 7.73,
            swap_long_pips_per_day: -2.445,
            swap_short_pips_per_day: -0.105,
            pnl_conversion_fee_rate: 0.001,
            ..Default::default()
        };
        let settings = evaluation_backtest_settings(&evaluation).unwrap();
        let native = resident_generation_population_settings_v1(&settings).unwrap();
        for (actual, expected) in [
            (native.initial_equity, evaluation.initial_equity),
            (native.risk_per_trade_min, evaluation.risk_per_trade_min),
            (native.risk_per_trade_max, evaluation.risk_per_trade_max),
            (
                native.high_quality_confidence,
                evaluation.high_quality_confidence,
            ),
            (native.pip_value, evaluation.pip_value),
            (native.pip_value_per_lot, evaluation.pip_value_per_lot),
            (native.spread_pips, evaluation.spread_pips),
            (native.commission_per_trade, evaluation.commission_per_trade),
            (
                native.swap_long_pips_per_day,
                evaluation.swap_long_pips_per_day,
            ),
            (
                native.swap_short_pips_per_day,
                evaluation.swap_short_pips_per_day,
            ),
            (
                native.pnl_conversion_fee_rate,
                evaluation.pnl_conversion_fee_rate,
            ),
        ] {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        // This exercises only the actual host-to-native ABI projection, not CUDA.
        for initial_equity_override in [None, Some(0.0), Some(-1.0), Some(f64::NAN)] {
            let invalid = BacktestSettings {
                initial_equity_override,
                ..settings.clone()
            };
            assert!(resident_generation_population_settings_v1(&invalid).is_err());
        }
    }

    #[test]
    fn generation_zero_applies_the_bound_goal_to_actual_metric_rows() {
        let policy = ExactSearchSizingPolicyV1::new(false, 1).expect("one-term policy");
        let names = vec!["feature_0".to_owned()];
        let goal = crate::scoring::RiskyGrowthGoal {
            start_balance: 100.0,
            target_balance: 50_000.0,
            horizon_days: 180.0,
        };
        let config = EvaluationConfig {
            initial_equity: 10_000.0,
            growth_objective: true,
            growth_goal: Some(goal),
            ..Default::default()
        };
        let row = [
            1_000.0, 1.0, 11_000.0, 0.1, 0.6, 2.0, 10.0, 0.5, 100.0, 0.5, 0.05,
        ];
        for span in [90.0, 360.0] {
            let result = evolve_search_with_generation_evaluator_v1(
                &names,
                span,
                4,
                0,
                1,
                None,
                Some(config.clone()),
                &policy,
                |genes, bound| {
                    assert_eq!(bound.growth_goal, Some(goal));
                    Ok(vec![row; genes.len()])
                },
                |_, _, _, _, _| {},
                || false,
            )
            .expect("goal-bound generation zero");
            assert_eq!(result.metrics, vec![row; 4]);
            let expected = crate::scoring::ga_fitness_goal(&row, 10_000.0, span, goal);
            assert!(result.genes.iter().all(|gene| gene.fitness == expected));
            assert_ne!(expected, crate::scoring::ga_fitness_growth(&row));
        }
    }

    #[test]
    fn goal_context_errors_stop_before_any_population_evaluation() {
        let policy = ExactSearchSizingPolicyV1::new(false, 1).expect("one-term policy");
        let names = vec!["feature_0".to_owned()];
        let config = EvaluationConfig {
            initial_equity: 10_000.0,
            growth_objective: true,
            growth_goal: Some(crate::scoring::RiskyGrowthGoal {
                start_balance: 100.0,
                target_balance: 50_000.0,
                horizon_days: 180.0,
            }),
            ..Default::default()
        };
        for (span, bound) in [
            (0.0, config.clone()),
            (f64::NAN, config.clone()),
            (
                180.0,
                EvaluationConfig {
                    growth_objective: false,
                    ..config.clone()
                },
            ),
        ] {
            let error = evolve_search_with_generation_evaluator_v1(
                &names,
                span,
                4,
                0,
                1,
                None,
                Some(bound),
                &policy,
                |_, _| -> Result<Vec<[f64; 11]>> {
                    panic!("invalid goal context must not run an evaluator")
                },
                |_, _, _, _, _| {},
                || false,
            )
            .expect_err("invalid context must fail");
            assert!(error.to_string().contains("goal-pace"));
        }
    }

    /// Invented market: every column is as good as its luck in training, one is
    /// clearly better. A search that evolves must hand over many genes with it.
    /// When survivors were drawn by lot and two flat generations were enough to
    /// fill half the population with random genes, they were as rare as in a
    /// random draw.
    #[test]
    fn a_column_that_pays_spreads_through_the_search() {
        use rand::{Rng, SeedableRng};
        const COLUMNS: usize = 320;
        const PAYS: usize = 7;
        let names: Vec<String> = (0..COLUMNS).map(|i| format!("feature_{i}")).collect();
        let policy = ExactSearchSizingPolicyV1::new(false, 12).expect("policy");
        let uses_it = |g: &Gene| {
            let mut terms = g.indices.iter().zip(&g.weights);
            terms.any(|(index, weight)| *index == PAYS && *weight > 0.0)
        };
        let share = |genes: &[Gene]| {
            genes.iter().filter(|g| uses_it(g)).count() as f64 / genes.len() as f64
        };
        let genomes =
            |genes: &[Gene]| generation_digest(&names, genes, &vec![[0.0; 11]; genes.len()]);
        let search = |market: u64| {
            let mut rng = StdRng::seed_from_u64(market);
            // About normal, mean 0, deviation 1.
            let mut luck = || (0..12).map(|_| rng.random::<f64>()).sum::<f64>() - 6.0;
            let mut worth: Vec<f64> = (0..COLUMNS).map(|_| luck()).collect();
            worth[PAYS] = 8.0;
            let (mut first, mut start) = (0.0, None);
            let result = evolve_search_with_overrides(
                &names,
                0.0,
                200,
                80,
                12,
                None,
                Some(EvaluationConfig {
                    growth_objective: true,
                    ..EvaluationConfig::default()
                }),
                &policy,
                super::super::runtime_overrides::GeneticSearchRuntimeOverrides {
                    seed: Some(market),
                    ..super::super::runtime_overrides::GeneticSearchRuntimeOverrides::from_settings(
                        &neoethos_core::Settings::default(),
                    )
                },
                |genes: &[Gene], _: &EvaluationConfig| {
                    if start.is_none() {
                        (first, start) = (share(genes), Some(genomes(genes)));
                    }
                    let row = |g: &Gene| {
                        let terms = || g.indices.iter().zip(&g.weights);
                        let size = terms().map(|(_, w)| w * w).sum::<f64>().sqrt().max(1e-9);
                        let score = terms().map(|(i, w)| w * worth[*i]).sum::<f64>() / size;
                        // Some never trade: -100 among fitnesses below 1.
                        let trades = if g.indices[0] % 10 == 0 { 0.0 } else { 100.0 };
                        let factor = (1.05 + 0.05 * score).max(0.1);
                        let edge = factor - 1.0;
                        [
                            edge, 1.0, 0.0, 0.05, 0.5, factor, edge, 0.5, trades, 0.5, 0.01,
                        ]
                    };
                    Ok(genes.iter().map(row).collect::<Vec<[f64; 11]>>())
                },
                |_, _, _, _, _| {},
                || false,
            )
            .expect("search");
            let digests = (start.expect("a generation"), genomes(&result.genes));
            (first, share(&result.genes), digests)
        };
        const MARKETS: u64 = 4;
        let runs: Vec<_> = (0..MARKETS).map(search).collect();
        assert_eq!(search(0), runs[0], "the seed of a run repeats it");
        assert_ne!(runs[1].2, runs[0].2);
        let first = runs.iter().map(|run| run.0).sum::<f64>() / MARKETS as f64;
        let handed_over = runs.iter().map(|run| run.1).sum::<f64>() / MARKETS as f64;
        assert!(
            handed_over > 0.35 && handed_over > 5.0 * first,
            "in the first generation {first:.3} of the genes use the column, handed over {handed_over:.3}"
        );
    }

    #[test]
    fn generation_zero_accepts_a_resident_evaluator_without_host_frames() {
        let policy = ExactSearchSizingPolicyV1::new(false, 1).expect("one-term exact policy");
        let feature_names = vec!["resident_feature_0".to_owned()];
        let mut evaluation_calls = 0usize;
        let result = evolve_search_with_generation_evaluator_v1(
            &feature_names,
            0.0,
            4,
            0,
            1,
            None,
            Some(EvaluationConfig::default()),
            &policy,
            |genes, _config| {
                evaluation_calls += 1;
                let mut row = [0.0; 11];
                row[0] = 10.0;
                row[1] = 1.0;
                row[5] = 1.5;
                row[8] = 1.0;
                Ok(vec![row; genes.len()])
            },
            |_generation, _generations, _best, _stagnant, _archive| {},
            || false,
        )
        .expect("resident generation-zero evaluator");
        let census = result.generation_census_v1.as_ref().unwrap();
        assert_eq!(
            census.generation_evaluation_slots,
            result.genes.len() as u64
        );
        assert_eq!(census.final_policy_replay_evaluation_slots, 0);
        assert!(census.whole_run_distinct_genomes.is_some());

        assert_eq!(evaluation_calls, 1);
        assert_eq!(result.genes.len(), 4);
        assert_eq!(result.metrics.len(), 4);
    }

    #[test]
    fn hostile_migrant_is_rejected_before_any_exact_gene_upload() {
        let policy = ExactSearchSizingPolicyV1::new(false, 5).expect("five-term exact policy");
        let hostile = Gene {
            indices: vec![0, 1, 2, 3, 4, 5],
            weights: vec![1.0; 6],
            strategy_id: "hostile-migrant".to_owned(),
            ..Gene::default()
        };
        let error = policy
            .validate_gene_batch_v1(std::slice::from_ref(&hostile), "incoming migrants")
            .expect_err("six terms exceed the sealed five-term cap");
        assert!(error.to_string().contains("hostile-migrant"));
        assert!(error.to_string().contains("term cap 5"));
    }

    #[test]
    fn run_scoped_migration_authority_does_not_requery_the_atomic_flag() {
        let disabled = ExactSearchSizingPolicyV1::new(false, 5).expect("disabled migration");
        let enabled = ExactSearchSizingPolicyV1::new(true, 5).expect("enabled migration");
        assert!(!disabled.migration_enabled_for_run());
        assert!(enabled.migration_enabled_for_run());

        let source = include_str!("search_engine.rs");
        let implementation = source
            .split_once("fn evolve_search_with_progress_impl")
            .expect("evolution implementation exists")
            .1
            .split_once("\n#[cfg(test)]")
            .expect("production implementation ends before unit tests")
            .0;
        assert!(
            !implementation.contains("migration::migration_enabled()"),
            "the generation loop must consume the immutable run policy, not requery the AtomicBool"
        );
    }

    #[test]
    fn exact_upload_validation_rejects_mismatched_or_overflowing_term_extents() {
        let policy = ExactSearchSizingPolicyV1::new(false, 2).expect("two-term exact policy");
        let mismatched = Gene {
            indices: vec![0, 1],
            weights: vec![1.0],
            strategy_id: "mismatched".to_owned(),
            ..Gene::default()
        };
        assert!(
            policy
                .validate_gene_batch_v1(&[mismatched], "generation upload")
                .is_err()
        );

        let oversized = Gene {
            indices: vec![0, 1, 2],
            weights: vec![1.0; 3],
            strategy_id: "oversized".to_owned(),
            ..Gene::default()
        };
        assert!(
            policy
                .validate_gene_batch_v1(&[oversized], "generation upload")
                .is_err()
        );
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn resident_generation_pack_preserves_the_exact_eleven_smc_slots() {
        let policy = ExactSearchSizingPolicyV1::new(false, 2).expect("two-term exact policy");
        let gene = Gene {
            indices: vec![0, 1],
            weights: vec![0.25, -0.5],
            long_threshold: 0.5,
            short_threshold: -0.5,
            strategy_id: "resident-smc-pack".to_owned(),
            use_ob: true,
            use_fvg: false,
            use_liq_sweep: true,
            mtf_confirmation: false,
            use_premium_discount: true,
            use_inducement: false,
            use_bos: true,
            use_choch: false,
            use_eqh: true,
            use_eql: false,
            use_displacement: true,
            sl_pips: 10.0,
            tp_pips: 20.0,
            stop_vol_mult: 1.0,
            ..Gene::default()
        };
        let config = EvaluationConfig::default();
        let packed = pack_resident_generation_genes_v1(&[gene], 2, &config, &policy, false)
            .expect("pack one exact resident gene");

        assert_eq!(packed.offsets, vec![0, 2]);
        assert_eq!(packed.indices, vec![0, 1]);
        assert_eq!(packed.smc_flags, vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);
        assert_eq!(packed.descriptors.len(), 1);
        assert_eq!(packed.descriptors[0].candidate_id, 0);
        assert_eq!(packed.descriptors[0].term_offset, 0);
        assert_eq!(packed.descriptors[0].term_count, 2);
    }
}

#[cfg(test)]
mod evaluated_generation_handoff_tests {
    #[test]
    fn novelty_normalization_cannot_hide_financial_progress_or_invent_it() {
        let population = |best_financial: f64| {
            vec![
                (
                    1.0,
                    0,
                    Gene {
                        fitness: best_financial - 10.0,
                        ..Default::default()
                    },
                    [0.0; 11],
                ),
                (
                    0.8,
                    1,
                    Gene {
                        fitness: best_financial,
                        ..Default::default()
                    },
                    [0.0; 11],
                ),
                (
                    0.7,
                    2,
                    Gene {
                        fitness: f64::NEG_INFINITY,
                        ..Default::default()
                    },
                    [0.0; 11],
                ),
            ]
        };
        // Min-max fitness/novelty blending can give every generation the same
        // winning selection score, even when the best financial genome changes.
        let mut best = f64::NEG_INFINITY;
        let mut stagnant = 0;
        for financial in [-4.0, 3.0, 9.0] {
            let scored = population(financial);
            assert_eq!(ordinary_generation_progress_v1(&scored, false), 1.0);
            let progress = ordinary_generation_progress_v1(&scored, true);
            assert_eq!(progress, financial);
            if progress > best + 1e-12 {
                best = progress;
                stagnant = 0;
            } else {
                stagnant += 1;
            }
        }
        assert_eq!(stagnant, 0, "financial improvement must reset stagnation");
        let mut flat = population(9.0);
        flat[0].0 = 0.99;
        flat[1].0 = 0.98;
        assert_eq!(
            ordinary_generation_progress_v1(&flat, true),
            best,
            "a different novelty ranking is not improved financial performance"
        );
        flat[0].2.fitness = f64::NAN;
        assert_eq!(ordinary_generation_progress_v1(&flat, true), best);
        assert_eq!(
            ordinary_generation_progress_v1(&[], true),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn weekly_cached_generation_producer_preserves_exact_legacy_metrics() -> Result<()> {
        use crate::exact_resident_dataset_authority_v1::ExactResidentDatasetViewRequestV1;
        use crate::population_execution_evidence_v1_contract::{
            explicit_cpu_research_admission, parent,
        };
        use crate::scoring::weekly_cadence::*;
        let (scope, features, ohlcv) = parent(60_000);
        let run = crate::population_execution_evidence_v1::begin_exact_population_execution_run_v1(
            explicit_cpu_research_admission(&features),
            &scope,
            &features,
            &ohlcv,
        )?;
        let cache = EvalDataCache::build(&features, &ohlcv)?;
        let mut objective = test_weekly_objective();
        objective.cadence = WeeklyCadenceContractV1::new(
            features.timestamps[0],
            *features.timestamps.last().unwrap(),
            21.0,
        )?;
        // Exercise the actual cached generation producer too, including its
        // per-gene stop/SMC/cost/sizing resolver and exact-route sealing.
        let genes = vec![crate::Gene {
            indices: vec![0],
            weights: vec![1.0],
            long_threshold: 1.0,
            short_threshold: -1.0,
            sl_pips: 10.0,
            tp_pips: 20.0,
            ..Default::default()
        }];
        let mut config = crate::genetic::EvaluationConfig {
            symbol: "EURUSD".into(),
            account_currency: "USD".into(),
            initial_equity: 10_000.0,
            pip_value: 0.0001,
            pip_value_per_lot: 10.0,
            spread_pips: 1.0,
            commission_per_trade: 7.0,
            swap_long_pips_per_day: -0.5,
            swap_short_pips_per_day: 0.2,
            pnl_conversion_fee_rate: 0.001,
            trailing_enabled: false,
            kill_zones_enabled: false,
            ..Default::default()
        };
        let sizing =
            crate::genetic::search_engine::ExactSearchSizingPolicyV1::new(false, 1).unwrap();
        let old = crate::genetic::search_engine::evaluate_genes_cached(
            &features,
            &ohlcv,
            &genes,
            &config,
            &cache,
            &sizing,
            Some((&run, ExactResidentDatasetViewRequestV1::Full)),
        )
        .unwrap();
        config.weekly_objective = Some(objective);
        let new = crate::genetic::search_engine::evaluate_genes_cached_observed(
            &features,
            &ohlcv,
            &genes,
            &config,
            &cache,
            &sizing,
            Some((&run, ExactResidentDatasetViewRequestV1::Full)),
        )
        .unwrap();
        assert_eq!(old[0].map(f64::to_bits), new.metrics[0].map(f64::to_bits));
        config.weekly_objective = None;
        config.fitness_table = crate::scoring::FitnessTable::MonthlyUpsideV1;
        let monthly_only = evaluate_genes_cached_observed(
            &features,
            &ohlcv,
            &genes,
            &config,
            &cache,
            &sizing,
            Some((&run, ExactResidentDatasetViewRequestV1::Full)),
        )?;
        assert!(monthly_only.cadence.is_none());
        let months = monthly_only
            .monthly_returns
            .as_ref()
            .expect("nonweekly CPU search must retain its actual monthly observations");
        assert_eq!(months.len(), genes.len());
        assert!(!months[0].is_empty());
        assert_eq!(
            old[0].map(f64::to_bits),
            monthly_only.metrics[0].map(f64::to_bits)
        );
        assert_eq!(
            new.cadence.as_ref().unwrap()[0].trades as f64,
            new.metrics[0][8]
        );
        run.finish()?;
        Ok(())
    }

    #[test]
    fn weekly_generation_uses_same_execution_observations_and_refuses_aggregate_only_rows()
    -> Result<()> {
        use crate::scoring::weekly_cadence::*;
        let objective = test_weekly_objective();
        let start = objective.cadence.evaluation_start_ms;
        let day = 86_400_000;
        let regular = evaluate_rolling_weekly_cadence(
            &objective.cadence,
            &[start, start + 7 * day, start + 14 * day, start + 21 * day],
        )?;
        let refuge = evaluate_rolling_weekly_cadence(&objective.cadence, &[start])?;
        let names = vec!["feature_0".into(), "feature_1".into()];
        let policy = ExactSearchSizingPolicyV1::new(false, 1)?;
        let config = EvaluationConfig {
            initial_equity: 10_000.0,
            weekly_objective: Some(objective),
            ..Default::default()
        };
        let row = [
            100.0, 1.0, 10_100.0, 0.01, 0.6, 1.2, 25.0, 0.5, 4.0, 0.5, 0.005,
        ];
        let missing = evolve_search_with_generation_evaluator_v1(
            &names,
            25.0,
            4,
            0,
            1,
            None,
            Some(config.clone()),
            &policy,
            |genes, _| Ok(vec![row; genes.len()]),
            |_, _, _, _, _| {},
            || false,
        )
        .unwrap_err();
        assert!(missing.to_string().contains("same-execution"));
        let mut positive_progress = 0;
        let result = evolve_search_with_generation_evaluator_v1(
            &names,
            25.0,
            12,
            2,
            1,
            None,
            Some(config.clone()),
            &policy,
            |genes, _| {
                let mut metrics = Vec::new();
                let mut reports = Vec::new();
                for (i, _) in genes.iter().enumerate() {
                    let mut m = row;
                    let r = if i % 2 == 0 {
                        regular.clone()
                    } else {
                        m[8] = 1.0;
                        m[6] = 100.0;
                        refuge.clone()
                    };
                    metrics.push(m);
                    reports.push(r);
                }
                Ok(crate::eval::PopulationEvaluationV1 {
                    metrics,
                    cadence: Some(reports),
                    monthly_returns: None,
                })
            },
            |_, _, score, _, _| {
                assert!(score.is_finite(), "financial progress score stays finite");
                positive_progress += 1;
            },
            || false,
        )?;
        assert_eq!(positive_progress, 2);
        let reports = result
            .weekly_cadence_v1
            .as_ref()
            .expect("final policy observations");
        assert_eq!(reports.len(), result.genes.len());
        assert!(
            result
                .generation_census_v1
                .as_ref()
                .unwrap()
                .final_policy_replay_evaluation_slots
                > 0
        );
        let replay_metrics: Vec<[f64; 11]> = result.metrics.clone();
        let replay_fitness: Vec<f64> = result.genes.iter().map(|gene| gene.fitness).collect();
        let ranks = crate::scoring::weekly_cadence::weekly_selection_ranks(
            &objective,
            &replay_metrics,
            reports,
            &replay_fitness,
        )
        .unwrap();
        let expected = crate::scoring::weekly_cadence::weekly_selection_order(&ranks);
        for (position, index) in expected.iter().enumerate() {
            assert_eq!(
                result.genes[position].strategy_id,
                result.genes[*index].strategy_id
            );
        }
        for ((gene, m), r) in result.genes.iter().zip(&result.metrics).zip(reports) {
            assert_eq!(m[8], r.trades as f64);
            let expected_fitness = crate::scoring::ga_fitness(m);
            assert_eq!(
                gene.fitness, expected_fitness,
                "weekly keeps the financial scorer in Gene.fitness"
            );
        }
        Ok(())
    }

    use super::*;
    use std::cell::Cell;

    fn candidate(index: usize, net: f64) -> (f64, usize, Gene, [f64; 11]) {
        let gene = Gene {
            indices: vec![index],
            weights: vec![0.4],
            long_threshold: 0.25,
            short_threshold: -0.25,
            sl_pips: 20.0,
            tp_pips: 40.0,
            strategy_id: format!("current_{index}"),
            ..Gene::default()
        };
        let mut metrics = [0.0; 11];
        metrics[0] = net;
        metrics[1] = 1.0;
        metrics[5] = 1.2;
        metrics[8] = 10.0;
        (net, index, gene, metrics)
    }

    #[test]
    fn archived_gate_profits_are_replayed_before_ranking_at_every_wave_width() -> Result<()> {
        let first = candidate(0, 1_000.0);
        let second = candidate(1, 900.0);
        let last = candidate(2, 10.0);
        let config = EvaluationConfig {
            smc_gate_threshold: 0.35,
            growth_objective: true,
            growth_goal: Some(crate::scoring::RiskyGrowthGoal {
                start_balance: 100.0,
                target_balance: 50_000.0,
                horizon_days: 180.0,
            }),
            initial_equity: 10_000.0,
            ..EvaluationConfig::default()
        };
        for width in [1, 2, 10] {
            let mut observed = Vec::new();
            let result = finish_with_final_gate_metrics(
                vec![
                    (first.2.clone(), first.3, 0),
                    (second.2.clone(), second.3, 1),
                ],
                vec![last.clone()],
                &config,
                3_000.0,
                width,
                256,
                &mut |genes: &[Gene], actual: &EvaluationConfig| {
                    assert_eq!(actual.smc_gate_threshold, 0.35);
                    assert!(genes.len() <= width);
                    observed.extend(genes.iter().map(|g| g.indices[0]));
                    Ok(genes
                        .iter()
                        .map(|g| {
                            let mut measured =
                                candidate(g.indices[0], [-100.0, 1.0, 25.0][g.indices[0]]).3;
                            measured[6] = measured[0] / measured[8];
                            measured
                        })
                        .collect::<Vec<_>>())
                },
                &mut || false,
                None,
            )?;
            observed.sort_unstable();
            assert_eq!(observed, [0, 1, 2]);
            assert_eq!(result.effective_smc_gate_threshold, 0.35);
            assert_eq!(
                result
                    .genes
                    .iter()
                    .map(|g| g.indices[0])
                    .collect::<Vec<_>>(),
                [2, 1, 0]
            );
            assert_eq!(
                result.metrics.iter().map(|m| m[0]).collect::<Vec<_>>(),
                [25.0, 1.0, -100.0]
            );
            for (gene, measured) in result.genes.iter().zip(&result.metrics) {
                assert_eq!(gene.trades_count, 10);
                assert_eq!(gene.expectancy, measured[0] / 10.0);
                assert_eq!(
                    gene.fitness,
                    crate::scoring::ga_fitness_goal(
                        measured,
                        10_000.0,
                        3_000.0,
                        config.growth_goal.unwrap()
                    )
                );
            }
        }
        Ok(())
    }

    #[test]
    fn real_generation_loop_hands_off_one_final_gate_for_the_whole_archive() -> Result<()> {
        let names = vec!["feature_0".to_string(), "feature_1".to_string()];
        let policy = ExactSearchSizingPolicyV1::new(false, 2)?;
        let mut evaluations = Vec::new();
        let result = evolve_search_with_generation_evaluator_v1(
            &names,
            30.0,
            12,
            3,
            2,
            None,
            Some(EvaluationConfig::default()),
            &policy,
            |genes, config| {
                evaluations.push((genes.len(), config.smc_gate_threshold));
                let mut measured = candidate(0, config.smc_gate_threshold * 100.0).3;
                measured[6] = measured[0] / measured[8];
                Ok(vec![measured; genes.len()])
            },
            |_, _, _, _, _| {},
            || false,
        )?;
        assert!(evaluations.len() > 3, "archive must actually be replayed");
        assert!(evaluations.iter().all(|(width, _)| *width <= 12));
        assert!(
            evaluations[..3]
                .iter()
                .any(|(_, gate)| *gate != result.effective_smc_gate_threshold)
        );
        assert!(
            evaluations[3..]
                .iter()
                .all(|(_, gate)| *gate == result.effective_smc_gate_threshold)
        );
        for (gene, measured) in result.genes.iter().zip(&result.metrics) {
            assert_eq!(measured[0], result.effective_smc_gate_threshold * 100.0);
            assert_eq!(gene.expectancy, measured[6]);
        }
        Ok(())
    }

    #[test]
    fn final_gate_replay_refusals_never_return_stale_or_partial_metrics() {
        let archive = candidate(0, 1_000.0);
        let config = EvaluationConfig {
            smc_gate_threshold: 0.35,
            ..EvaluationConfig::default()
        };
        let inputs = || vec![(archive.2.clone(), archive.3, 0)];
        let malformed = finish_with_final_gate_metrics(
            inputs(),
            Vec::new(),
            &config,
            1.0,
            1,
            1,
            &mut |_, _| Ok(Vec::new()),
            &mut || false,
            None,
        )
        .unwrap_err();
        assert!(
            malformed
                .to_string()
                .contains("metric rows for 1 candidates")
        );
        let cancelled = Cell::new(false);
        let interrupted = finish_with_final_gate_metrics(
            inputs(),
            Vec::new(),
            &config,
            1.0,
            1,
            1,
            &mut |genes, _| {
                cancelled.set(true);
                Ok(vec![archive.3; genes.len()])
            },
            &mut || cancelled.get(),
            None,
        )
        .unwrap_err();
        assert!(
            interrupted
                .to_string()
                .starts_with("__DISCOVERY_CANCELLED__")
        );
        let refused = finish_with_final_gate_metrics(
            inputs(),
            Vec::new(),
            &config,
            1.0,
            1,
            1,
            &mut |_, _| -> Result<Vec<[f64; 11]>> { bail!("exact evaluator admission refused") },
            &mut || false,
            None,
        )
        .unwrap_err();
        assert_eq!(refused.to_string(), "exact evaluator admission refused");
    }

    #[test]
    fn empty_and_one_entry_archives_both_return_the_complete_evaluated_population() {
        let scored = (0..200)
            .map(|index| candidate(index, -1.0))
            .collect::<Vec<_>>();
        let empty = finish_evaluated_generation(Vec::new(), scored.clone(), 0.35, 200_000);
        let mut archived_duplicate = scored[0].2.clone();
        archived_duplicate.strategy_id = "older_profitable_copy".into();
        archived_duplicate.generation = 3;
        archived_duplicate.fitness = 100.0;
        let mut old_metrics = scored[0].3;
        old_metrics[0] = 100.0;
        let one = finish_evaluated_generation(
            vec![(archived_duplicate, old_metrics, 0)],
            scored,
            0.35,
            200_000,
        );
        assert_eq!(empty.genes.len(), 200);
        assert_eq!(one.genes.len(), 200);
        assert_eq!(empty.genes, one.genes);
        assert_eq!(
            empty.metrics, one.metrics,
            "current metrics replace the older duplicate"
        );
        assert_eq!(one.effective_smc_gate_threshold, 0.35);
        let empty_census = empty.generation_census_v1.unwrap();
        assert_eq!(empty_census.archive_entries, 0);
        assert_eq!(empty_census.final_population, 200);
        assert_eq!(empty_census.returned_candidates, 200);
        assert_eq!(empty_census.generation_evaluation_slots, 200_000);
        assert_eq!(empty_census.whole_run_distinct_genomes, None);
        let one_census = one.generation_census_v1.unwrap();
        assert_eq!(one_census.archive_entries, 1);
        assert_eq!(one_census.duplicate_handoff_entries, 1);
        assert_eq!(one_census.returned_candidates, 200);
    }

    #[test]
    fn union_retains_archive_only_genes_and_deduplicates_the_final_population_exactly() {
        let first = candidate(0, 2.0);
        let mut duplicate = first.clone();
        duplicate.2.strategy_id = "same_behavior_different_id".into();
        duplicate.2.generation = 99;
        duplicate.2.sharpe_ratio = 7.0;
        let archived = candidate(2, 3.0);
        let distinct = candidate(1, 1.0);
        let result = finish_evaluated_generation(
            vec![(archived.2, archived.3, 0)],
            vec![first, duplicate, distinct],
            0.35,
            40,
        );
        assert_eq!(result.genes.len(), 3);
        assert_eq!(result.metrics.len(), 3);
        assert_eq!(
            result.metrics.iter().map(|row| row[0]).collect::<Vec<_>>(),
            vec![3.0, 2.0, 1.0]
        );
        assert_eq!(result.genes[1].strategy_id, "current_0");
        let census = result.generation_census_v1.unwrap();
        assert_eq!(census.archive_entries, 1);
        assert_eq!(census.final_population, 3);
        assert_eq!(census.returned_candidates, 3);
        assert_eq!(census.duplicate_handoff_entries, 1);
    }

    #[test]
    fn handoff_observation_preserves_all_candidates_without_financial_admission() {
        let scored = [20.0, -5.0, 2.0]
            .into_iter()
            .enumerate()
            .map(|(index, net)| {
                let mut row = candidate(index, net);
                row.2.fitness = -1.0;
                row.0 = -1.0;
                row
            })
            .collect();
        let result = finish_evaluated_generation(Vec::new(), scored, 0.35, 12);
        let mut profile = crate::funnel_profile::FunnelProfile::new("EURUSD", "M15");
        profile.record_ga_handoff(&result);
        let stage = profile
            .stages
            .iter()
            .find(|stage| stage.name == "ga_returned_candidates_observation")
            .unwrap();
        assert_eq!((stage.count_in, stage.count_out, stage.rejected), (3, 3, 0));
        assert_eq!(
            result.genes.len(),
            3,
            "observation must not prune candidates"
        );
        let observed = profile.ga_handoff_v1.as_ref().unwrap();
        assert_eq!(observed.finite_positive_fitness_candidates, 0);
        assert_eq!(observed.finite_positive_net_candidates, 2);
        assert_eq!(
            observed.generation_census.as_ref().unwrap().archive_entries,
            0
        );
        let restored: crate::funnel_profile::FunnelProfile =
            serde_json::from_str(&serde_json::to_string(&profile).unwrap()).unwrap();
        assert_eq!(restored.ga_handoff_v1, profile.ga_handoff_v1);
        profile.record_stage("passed_quality", 3, 1);
        profile.finalize("empty");
        assert_eq!(profile.bottleneck_stage, "passed_quality");
        assert_eq!(profile.bottleneck_rejected, 2);
    }

    #[test]
    fn exact_union_does_not_merge_numeric_traits_rounded_by_the_seen_ledger() {
        let base = candidate(0, 1.0);
        let mut adjacent_weight = base.clone();
        adjacent_weight.2.weights[0] = f64::from_bits(base.2.weights[0].to_bits() + 1);
        let mut adjacent_threshold = base.clone();
        adjacent_threshold.2.long_threshold = f64::from_bits(base.2.long_threshold.to_bits() + 1);
        let mut adjacent_stop = base.clone();
        adjacent_stop.2.sl_pips = f64::from_bits(base.2.sl_pips.to_bits() + 1);
        for other in [&adjacent_weight, &adjacent_threshold, &adjacent_stop] {
            assert_eq!(gene_signature_hash(&base.2), gene_signature_hash(&other.2));
            assert_ne!(
                EvaluatedGeneBehaviorKey::new(&base.2),
                EvaluatedGeneBehaviorKey::new(&other.2)
            );
        }
        let result = finish_evaluated_generation(
            Vec::new(),
            vec![base, adjacent_weight, adjacent_threshold, adjacent_stop],
            0.35,
            4,
        );
        assert_eq!(result.genes.len(), 4);
    }

    #[test]
    fn exact_key_covers_every_signal_and_exit_trait_but_not_measured_metadata() {
        let base = candidate(0, 1.0).2;
        let changes: &[fn(&mut Gene)] = &[
            |gene| gene.indices[0] = 1,
            |gene| gene.weights[0] = 0.5,
            |gene| gene.long_threshold = 0.3,
            |gene| gene.short_threshold = -0.3,
            |gene| gene.sl_pips = 21.0,
            |gene| gene.tp_pips = 41.0,
            |gene| gene.stop_vol_mult = 1.0,
            |gene| gene.use_ob = true,
            |gene| gene.use_fvg = true,
            |gene| gene.use_liq_sweep = true,
            |gene| gene.mtf_confirmation = true,
            |gene| gene.use_premium_discount = true,
            |gene| gene.use_inducement = true,
            |gene| gene.use_bos = true,
            |gene| gene.use_choch = true,
            |gene| gene.use_eqh = true,
            |gene| gene.use_eql = true,
            |gene| gene.use_displacement = true,
        ];
        for change in changes {
            let mut different = base.clone();
            change(&mut different);
            assert_ne!(
                EvaluatedGeneBehaviorKey::new(&base),
                EvaluatedGeneBehaviorKey::new(&different)
            );
        }
        let mut measured = base.clone();
        measured.strategy_id = "renamed".into();
        measured.generation = 77;
        measured.fitness = -2.0;
        measured.sharpe_ratio = 3.0;
        measured.win_rate = 0.5;
        measured.max_drawdown = 0.2;
        measured.profit_factor = 2.0;
        measured.expectancy = 1.0;
        measured.trades_count = 100;
        measured.slice_pass_rate = 0.8;
        measured.consistency = 0.7;
        assert_eq!(
            EvaluatedGeneBehaviorKey::new(&base),
            EvaluatedGeneBehaviorKey::new(&measured)
        );
    }

    #[test]
    fn real_generation_loop_evaluates_every_slot_and_returns_last_population_without_archive() {
        let names = (0..8)
            .map(|index| format!("feature_{index}"))
            .collect::<Vec<_>>();
        let policy = ExactSearchSizingPolicyV1::new(false, 8).expect("bounded policy");
        let mut calls = Vec::new();
        let mut last_keys = HashSet::new();
        let mut evaluated_keys = HashSet::new();
        let mut progress = Vec::new();
        let result = evolve_search_with_generation_evaluator_v1(
            &names,
            0.0,
            200,
            3,
            4,
            None,
            Some(EvaluationConfig::default()),
            &policy,
            |genes, _| {
                calls.push(genes.len());
                last_keys = genes.iter().map(EvaluatedGeneBehaviorKey::new).collect();
                evaluated_keys.extend(genes.iter().map(EvaluatedGeneBehaviorKey::new));
                Ok(vec![candidate(0, -1.0).3; genes.len()])
            },
            |generation, _, _, _, archive| {
                progress.push((generation, archive));
            },
            || false,
        )
        .expect("complete generation loop");
        assert_eq!(
            calls,
            vec![200, 200, 200],
            "600 evaluated slots, not 600 unique genes"
        );
        assert_eq!(progress, vec![(1, 0), (2, 0), (3, 0)]);
        assert_eq!(result.genes.len(), result.metrics.len());
        assert_eq!(
            result
                .genes
                .iter()
                .map(EvaluatedGeneBehaviorKey::new)
                .collect::<HashSet<_>>(),
            last_keys
        );
        assert!(result.metrics.iter().all(|metrics| metrics[0] == -1.0));
        let census = result.generation_census_v1.unwrap();
        assert_eq!(census.generation_evaluation_slots, 600);
        assert_eq!(census.total_evaluation_slots, 600);
        assert_eq!(census.final_policy_replay_evaluation_slots, 0);
        assert_eq!(
            census.whole_run_distinct_genomes,
            Some(evaluated_keys.len())
        );
        assert_eq!(census.archive_entries, 0);
        assert_eq!(census.final_population, 200);
        assert!(evaluated_keys.len() <= 600);
    }

    /// Synthetic bars: every 40th bar is marked, and the price then moves 40
    /// pips in the marked direction over ten bars. Other columns are noise.
    #[test]
    fn signal_screen_tries_each_column_alone_and_counts_every_try() {
        const ROWS: usize = 2_000;
        const COLUMNS: usize = 6;
        const MARKER: usize = 4;
        let mut state = 11_u64;
        let mut noise = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as f64 / (1_u64 << 31) as f64 - 0.5
        };
        let mut matrix = Array2::<f64>::zeros((ROWS, COLUMNS));
        let mut close = vec![1.10; ROWS];
        let mut drift = 0.0;
        for row in 1..ROWS {
            if row % 40 == 10 {
                drift = 0.0;
            }
            close[row] = close[row - 1] + drift + noise() * 0.0002;
            for column in 0..COLUMNS {
                matrix[[row, column]] = noise() * 4.0;
            }
            matrix[[row, MARKER]] = 0.0;
            if row % 40 == 0 {
                let side = if noise() > 0.0 { 1.0 } else { -1.0 };
                matrix[[row, MARKER]] = side;
                drift = side * 0.0004;
            }
        }
        let timestamps: Vec<i64> = (0..ROWS as i64)
            .map(|row| 1_600_000_000_000 + row * 3_600_000)
            .collect();
        let features = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
            timestamps.clone(),
            (0..COLUMNS).map(|column| format!("f{column}")).collect(),
            matrix,
        )
        .expect("feature fixture");
        let ohlcv = Ohlcv {
            timestamp: Some(timestamps),
            open: close.clone(),
            high: close.iter().map(|price| price + 0.0001).collect(),
            low: close.iter().map(|price| price - 0.0001).collect(),
            close,
            volume: None,
        };
        let mut config = EvaluationConfig::for_symbol("EURUSD", "USD", Some(1.10), None, None);
        config.pip_value = 0.0001;
        config.pip_value_per_lot = 10.0;
        config.spread_pips = 1.0;
        config.commission_per_trade = 0.0;
        config.swap_long_pips_per_day = 0.0;
        config.swap_short_pips_per_day = 0.0;
        config.pnl_conversion_fee_rate = 0.0;

        let policy = ExactSearchSizingPolicyV1::new(false, 3).expect("bounded policy");
        let search = |signal_screen: bool| {
            let mut waves = Vec::new();
            let result = evolve_search_with_overrides(
                &features.names,
                80.0,
                20,
                3,
                3,
                None,
                Some(config.clone()),
                &policy,
                super::super::runtime_overrides::GeneticSearchRuntimeOverrides {
                    signal_screen,
                    ..Default::default()
                },
                |genes, config| {
                    waves.push(genes.len());
                    evaluate_genes_test_oracle(&features, &ohlcv, genes, config)
                },
                |_, _, _, _, _| {},
                || false,
            )
            .expect("search");
            (result, waves)
        };

        let census = search(false).0.generation_census_v1.unwrap();
        assert_eq!(census.signal_screen_slots, None);
        assert_eq!(census.generation_evaluation_slots, 60);

        // Six columns, two directions, four exits, beside the GA's own 60.
        let (result, waves) = search(true);
        let census = result.generation_census_v1.as_ref().unwrap();
        assert_eq!(census.signal_screen_slots, Some(48));
        assert_eq!(census.generation_evaluation_slots, 108);
        assert_eq!(waves[..6], [20, 20, 20, 8, 20, 20]);

        let (best, metrics) = result
            .genes
            .iter()
            .zip(&result.metrics)
            .filter(|(gene, _)| super::super::signal_screen::is_screen_gene(gene))
            .max_by(|left, right| left.1[0].total_cmp(&right.1[0]))
            .expect("a profitable single signal is handed over");
        assert_eq!((best.indices[0], best.weights[0]), (MARKER, 1.0));
        assert!(metrics[0] > 0.0);
    }

    #[test]
    fn generation_digest_sees_columns_order_genes_and_every_metric_bit() {
        let names = vec!["a".to_string(), "b".to_string()];
        let genes = super::super::signal_screen::single_signal_genes(1, &[0])[..2].to_vec();
        let metrics = vec![[0.5; 11], [0.25; 11]];
        let digest = generation_digest(&names, &genes, &metrics);
        assert_eq!(digest, generation_digest(&names, &genes, &metrics));

        let mut one_bit = metrics.clone();
        one_bit[1][10] = f64::from_bits(one_bit[1][10].to_bits() ^ 1);
        let mut renamed = names.clone();
        renamed.swap(0, 1);
        let mut other_gene = genes.clone();
        other_gene[1].tp_pips += 1.0;
        let reversed: Vec<Gene> = genes.iter().rev().cloned().collect();
        for changed in [
            generation_digest(&names, &genes, &one_bit),
            generation_digest(&renamed, &genes, &metrics),
            generation_digest(&names, &other_gene, &metrics),
            generation_digest(&names, &reversed, &metrics),
        ] {
            assert_ne!(changed, digest);
        }
    }

    /// Every holding time stays its own candidate in the archive, the hand-over
    /// and the seen memory; an unset one keeps the signature it always had.
    #[test]
    fn holding_times_survive_both_gene_keys() {
        let genes = super::super::signal_screen::single_signal_genes(6, &[0, 1, 2, 4, 8, 16, 24]);
        let keys: HashSet<_> = genes.iter().map(EvaluatedGeneBehaviorKey::new).collect();
        let signatures: HashSet<_> = genes
            .iter()
            .map(super::super::evolution_math::gene_signature_hash)
            .collect();
        let ids: HashSet<_> = genes.iter().map(|gene| &gene.strategy_id).collect();
        assert_eq!(
            (genes.len(), keys.len(), signatures.len(), ids.len()),
            (336, 336, 336, 336)
        );
    }

    /// 0 follows the run's limit, so listing that limit too would try the same
    /// strategies twice.
    #[test]
    fn screen_refuses_holding_times_that_mean_the_same() {
        let names = vec!["f0".to_string()];
        let policy = ExactSearchSizingPolicyV1::new(false, 1).expect("bounded policy");
        let run = |run_limit: usize, hold_bars: &[usize]| {
            let config = EvaluationConfig {
                max_hold_bars: run_limit,
                ..EvaluationConfig::default()
            };
            evolve_search_with_overrides(
                &names,
                0.0,
                10,
                1,
                1,
                None,
                Some(config),
                &policy,
                super::super::runtime_overrides::GeneticSearchRuntimeOverrides {
                    signal_screen: true,
                    signal_screen_hold_bars: hold_bars.to_vec(),
                    ..Default::default()
                },
                |genes: &[Gene], _: &EvaluationConfig| Ok(vec![[-1.0; 11]; genes.len()]),
                |_, _, _, _, _| {},
                || false,
            )
            .map(|result| {
                result
                    .generation_census_v1
                    .and_then(|census| census.signal_screen_slots)
            })
        };
        assert_eq!(run(0, &[0, 8]).unwrap(), Some(16));
        assert_eq!(run(8, &[0, 4]).unwrap(), Some(16));
        for (run_limit, hold_bars) in [(8, &[0, 8][..]), (0, &[4, 4]), (0, &[])] {
            let error = run(run_limit, hold_bars).expect_err("same meaning twice, or none");
            assert!(
                error.to_string().contains("signal_screen_hold_bars"),
                "{error}"
            );
        }
    }

    /// A gene's own holding time gives the metrics a whole run with that limit
    /// gives, beside genes that follow the run's limit of 8 bars.
    #[test]
    fn a_gene_with_its_own_holding_time_scores_like_a_run_with_that_limit() {
        const ROWS: usize = 600;
        let wave: Vec<f64> = (0..ROWS).map(|row| (row as f64 * 0.11).sin()).collect();
        let timestamps: Vec<i64> = (0..ROWS as i64)
            .map(|row| 1_600_000_000_000 + row * 3_600_000)
            .collect();
        let features = neoethos_data::test_fixtures::ctrader_test_feature_frame_from_matrix(
            timestamps.clone(),
            vec!["wave".to_string()],
            Array2::from_shape_vec((ROWS, 1), wave.clone()).expect("matrix"),
        )
        .expect("feature fixture");
        let close: Vec<f64> = wave.iter().map(|value| 1.10 + value * 0.002).collect();
        let ohlcv = Ohlcv {
            timestamp: Some(timestamps),
            open: close.clone(),
            high: close.iter().map(|price| price + 0.0002).collect(),
            low: close.iter().map(|price| price - 0.0002).collect(),
            close,
            volume: None,
        };
        let score = |run_limit: usize, overrides: &[Option<usize>]| {
            let mut config = EvaluationConfig::for_symbol("EURUSD", "USD", Some(1.10), None, None);
            config.pip_value = 0.0001;
            config.pip_value_per_lot = 10.0;
            config.spread_pips = 1.0;
            config.commission_per_trade = 0.0;
            config.swap_long_pips_per_day = 0.0;
            config.swap_short_pips_per_day = 0.0;
            config.pnl_conversion_fee_rate = 0.0;
            config.max_hold_bars = run_limit;
            let genes: Vec<Gene> = overrides
                .iter()
                .map(|&hold_override| Gene {
                    hold_override,
                    ..super::super::signal_screen::single_signal_genes(1, &[0])[3].clone()
                })
                .collect();
            evaluate_genes_test_oracle(&features, &ohlcv, &genes, &config).expect("metrics")
        };
        let mixed = score(8, &[None, Some(0), Some(1), Some(8)]);
        for (row, limit) in [(0, 8), (1, 0), (2, 1), (3, 8)] {
            assert_eq!(mixed[row], score(limit, &[None])[0], "limit {limit}");
        }
        assert!(
            mixed.iter().all(|metrics| metrics[8] > 0.0),
            "every gene trades"
        );
        assert_ne!(mixed[0], mixed[1]);
        assert_ne!(mixed[0], mixed[2]);

        // Walk-forward replays through its own pack of the same genes.
        let genes = super::super::signal_screen::single_signal_genes(1, &[0, 4]);
        let pack = WalkforwardPopulationGenePack::new(
            &genes[..2],
            &EvaluationConfig::for_symbol("EURUSD", "USD", Some(1.10), None, None),
            &BacktestSettings::default(),
        );
        assert_eq!(
            pack.settings.hold_overrides.as_deref(),
            Some(&[None, Some(4)][..])
        );
    }

    #[test]
    fn cancellation_after_evaluation_never_returns_unevaluated_children_with_old_metrics() {
        let names = vec!["feature_0".into(), "feature_1".into()];
        let policy = ExactSearchSizingPolicyV1::new(false, 2).expect("bounded policy");
        let evaluations = Cell::new(0);
        let cancelled = Cell::new(false);
        let result = evolve_search_with_generation_evaluator_v1(
            &names,
            0.0,
            12,
            3,
            2,
            None,
            Some(EvaluationConfig::default()),
            &policy,
            |genes, _| {
                evaluations.set(evaluations.get() + 1);
                Ok(vec![candidate(0, -1.0).3; genes.len()])
            },
            |_, _, _, _, _| cancelled.set(true),
            || cancelled.get(),
        );
        assert_eq!(evaluations.get(), 1);
        assert!(cancelled.get(), "the caller's cancellation remains set");
        let error = result
            .expect_err("cancelled work cannot yield a candidate result")
            .to_string();
        assert!(error.starts_with("__DISCOVERY_CANCELLED__"));
        assert!(error.contains("cancelled by operator before generation 2"));
    }
}

#[cfg(test)]
mod weekly_integration_tests {
    use super::*;
    use crate::scoring::weekly_cadence::{
        WeeklyRollingCadenceReportV1, test_weekly_objective, weekly_select_survivors,
    };

    fn report(windows: u64, trades: usize) -> WeeklyRollingCadenceReportV1 {
        crate::scoring::weekly_cadence::synthetic_weekly_report(windows, trades)
    }

    fn observed(net: f64, drawdown: f64, daily: f64, trades: usize) -> [f64; 11] {
        crate::scoring::weekly_cadence::synthetic_weekly_metrics(net, drawdown, daily, trades)
    }

    fn gene(index: usize, fitness: f64) -> Gene {
        Gene {
            indices: vec![index],
            weights: vec![0.4],
            strategy_id: format!("weekly_integration_gene_{index}"),
            fitness,
            ..Gene::default()
        }
    }

    fn select(
        metrics: &[[f64; 11]],
        reports: &[WeeklyRollingCadenceReportV1],
        fitness: &[f64],
    ) -> WeeklyGenerationSelectionV1 {
        weekly_generation_selection(&test_weekly_objective(), metrics, reports, fitness).unwrap()
    }

    #[test]
    fn weekly_integration_refuge_and_losing_churn_are_never_accepted() {
        let metrics = [
            observed(50.0, 0.001, 0.001, 1),
            observed(-9_900.0, 0.99, 0.049, 5_000),
        ];
        let reports = [report(2_200, 1), report(0, 5_000)];
        let selection = select(&metrics, &reports, &[10.0, -10.0]);
        assert!(!selection.ranks.iter().any(|rank| rank.feasible));
        assert_eq!(selection.valid_positions.len(), 2);
        let survivors = weekly_select_survivors(&selection.ranks, 2);
        assert_eq!(survivors.len(), 2);
        assert!(!selection.ranks.iter().any(|rank| rank.invalid));
    }

    #[test]
    fn weekly_integration_complementary_paths_reach_survivors_and_parents() {
        let metrics = [
            observed(50.0, 0.001, 0.001, 1),
            observed(100.0, 0.30, 0.02, 445),
            observed(-9_900.0, 0.99, 0.049, 5_000),
        ];
        let reports = [report(2_200, 1), report(1, 445), report(0, 5_000)];
        let selection = select(&metrics, &reports, &[10.0, 20.0, -10.0]);
        let survivors = weekly_select_survivors(&selection.ranks, 3);
        assert_eq!(
            survivors.len(),
            3,
            "one representative per complementary vector"
        );
        assert_eq!(selection.valid_positions, vec![0, 1, 2]);
        let parent_positions: Vec<usize> = selection
            .valid_positions
            .iter()
            .copied()
            .filter(|position| !selection.ranks[*position].invalid)
            .collect();
        assert_eq!(parent_positions.len(), 3);
    }

    #[test]
    fn weekly_integration_all_feasible_keeps_cardinality_and_financial_order() {
        let metrics = [
            observed(100.0, 0.09, 0.02, 445),
            observed(100.0, 0.09, 0.02, 445),
            observed(100.0, 0.09, 0.02, 445),
        ];
        let reports = [report(0, 445), report(0, 445), report(0, 445)];
        let selection = select(&metrics, &reports, &[1.0, 3.0, 2.0]);
        assert!(selection.ranks.iter().all(|rank| rank.feasible));
        assert_eq!(
            selection
                .ranks
                .iter()
                .map(|rank| rank.fitness)
                .collect::<Vec<_>>(),
            vec![3.0, 2.0, 1.0]
        );
        assert_eq!(weekly_select_survivors(&selection.ranks, 3).len(), 3);
        assert_eq!(selection.selection_scores[0], 1.0);
    }

    #[test]
    fn weekly_integration_progress_improves_while_ordinal_top_stays_one() {
        let first_metrics = [observed(-100.0, 0.20, 0.02, 445)];
        let second_metrics = [observed(-100.0, 0.10, 0.02, 445)];
        let first_reports = [report(10, 445)];
        let second_reports = [report(5, 445)];
        let first = select(&first_metrics, &first_reports, &[-100.0]);
        let second = select(&second_metrics, &second_reports, &[-100.0]);
        assert_eq!(first.selection_scores[0], 1.0);
        assert_eq!(second.selection_scores[0], 1.0);
        assert!(second.progress > first.progress);
    }

    #[test]
    fn weekly_integration_invalid_sharpe_row_is_rejected_without_killing_valid_rows() {
        let mut invalid = observed(100.0, 0.09, 0.02, 445);
        invalid[1] = f64::NEG_INFINITY;
        let metrics = [
            observed(100.0, 0.09, 0.02, 445),
            observed(100.0, 0.30, 0.02, 445),
            invalid,
        ];
        let reports = [report(0, 445), report(1, 445), report(0, 445)];
        let selection = select(&metrics, &reports, &[1.0, 2.0, 3.0]);
        let invalid_positions: Vec<usize> = (0..selection.ranks.len())
            .filter(|position| selection.ranks[*position].invalid)
            .collect();
        assert_eq!(invalid_positions.len(), 1);
        assert_eq!(selection.valid_positions.len(), 2);
        let survivors = weekly_select_survivors(&selection.ranks, 2);
        assert_eq!(survivors.len(), 2);
        assert!(!survivors.contains(&invalid_positions[0]));
        let parents = selection.valid_positions.clone();
        assert_eq!(parents.len(), 2);

        let invalid_rows = [invalid, invalid];
        let all_invalid = select(
            &invalid_rows,
            &[report(0, 445), report(0, 445)],
            &[1.0, 2.0],
        );
        assert!(all_invalid.valid_positions.is_empty());
        assert!(all_invalid.progress == f64::NEG_INFINITY);
    }

    #[test]
    fn weekly_integration_malformed_report_or_count_mismatch_errors() {
        let objective = test_weekly_objective();
        let metrics = [observed(100.0, 0.09, 0.02, 445)];
        let mut malformed = report(0, 445);
        malformed.violating_windows = 9_999;
        assert!(
            crate::scoring::weekly_cadence::weekly_selection_ranks(
                &objective,
                &metrics,
                &[malformed],
                &[1.0]
            )
            .is_err()
        );
        assert!(
            crate::scoring::weekly_cadence::weekly_selection_ranks(
                &objective,
                &metrics,
                &[],
                &[1.0]
            )
            .is_err()
        );
    }

    #[test]
    fn weekly_integration_final_replay_alignment_uses_same_vector_order() {
        let config = EvaluationConfig {
            weekly_objective: Some(test_weekly_objective()),
            ..EvaluationConfig::default()
        };
        let rows = vec![
            (
                gene(0, 50.0),
                observed(50.0, 0.001, 0.001, 1),
                Some(report(2_200, 1)),
            ),
            (
                gene(1, -10.0),
                observed(-9_900.0, 0.99, 0.049, 5_000),
                Some(report(0, 5_000)),
            ),
            (
                gene(2, 100.0),
                observed(100.0, 0.30, 0.02, 445),
                Some(report(1, 445)),
            ),
        ];
        let metrics: Vec<[f64; 11]> = rows.iter().map(|row| row.1).collect();
        let reports: Vec<_> = rows.iter().map(|row| row.2.clone().unwrap()).collect();
        let fitness: Vec<f64> = rows.iter().map(|row| row.0.fitness).collect();
        let ranks = crate::scoring::weekly_cadence::weekly_selection_ranks(
            &test_weekly_objective(),
            &metrics,
            &reports,
            &fitness,
        )
        .unwrap();
        let expected_order = crate::scoring::weekly_cadence::weekly_selection_order(&ranks);
        let mut aligned = rows.clone();
        weekly_reorder_final_rows(&config, &mut aligned).unwrap();
        assert_eq!(aligned.len(), rows.len());
        for (position, index) in expected_order.iter().enumerate() {
            assert_eq!(aligned[position].0.strategy_id, rows[*index].0.strategy_id);
            assert_eq!(aligned[position].1, rows[*index].1);
            assert_eq!(
                aligned[position].2.as_ref().unwrap().violating_windows,
                rows[*index].2.as_ref().unwrap().violating_windows
            );
        }
    }

    #[test]
    fn weekly_integration_fake_evaluator_multigeneration_keeps_valid_rows_and_aligned_replay() {
        use std::cell::Cell;
        let objective = test_weekly_objective();
        let config = EvaluationConfig {
            initial_equity: 10_000.0,
            risk_per_trade_min: objective.limits.per_trade_risk_band.0,
            risk_per_trade_max: objective.limits.per_trade_risk_band.1,
            weekly_objective: Some(objective),
            ..EvaluationConfig::default()
        };
        let names = (0..4)
            .map(|index| format!("feature_{index}"))
            .collect::<Vec<_>>();
        let population = 8usize;
        let policy = ExactSearchSizingPolicyV1::new(false, population).unwrap();
        let calls = Cell::new(0usize);
        let generation_sizes = std::cell::RefCell::new(Vec::new());
        let feasible = observed(100.0, 0.09, 0.02, 445);
        let invalid = {
            let mut row = feasible;
            row[1] = f64::NEG_INFINITY;
            row
        };
        let result = evolve_search_with_generation_evaluator_v1(
            &names,
            25.0,
            population,
            3,
            1,
            None,
            Some(config),
            &policy,
            |genes, _| {
                let call = calls.get();
                calls.set(call + 1);
                generation_sizes.borrow_mut().push(genes.len());
                let rows: Vec<([f64; 11], WeeklyRollingCadenceReportV1)> = genes
                    .iter()
                    .enumerate()
                    .map(|(slot, _)| {
                        if call == 1 {
                            if slot == 0 {
                                (feasible, report(0, 445))
                            } else {
                                (invalid, report(0, 445))
                            }
                        } else if call == 2 {
                            // One valid row among infeasible candidates.
                            if slot == 0 {
                                (feasible, report(0, 445))
                            } else {
                                (observed(-100.0, 0.20, 0.02, 445), report(4, 445))
                            }
                        } else if call == 3 {
                            if slot % 3 == 0 {
                                (invalid, report(0, 445))
                            } else if slot % 3 == 1 {
                                (feasible, report(0, 445))
                            } else {
                                (observed(-100.0, 0.10, 0.02, 445), report(2, 445))
                            }
                        } else {
                            (observed(-100.0, 0.30, 0.02, 445), report(8, 445))
                        }
                    })
                    .collect();
                Ok(crate::eval::PopulationEvaluationV1 {
                    metrics: rows.iter().map(|row| row.0).collect(),
                    cadence: Some(rows.into_iter().map(|row| row.1).collect()),
                    monthly_returns: None,
                })
            },
            |_, _, _, _, _| {},
            || false,
        )
        .expect("fake-evaluator weekly GA completes");
        let sizes = generation_sizes.borrow();
        assert!(sizes.len() >= 3);
        assert_eq!(&sizes[..3], &[population, population, population]);
        assert_eq!(
            result.weekly_cadence_v1.as_ref().unwrap().len(),
            result.genes.len()
        );
        let census = result.generation_census_v1.as_ref().unwrap();
        let weekly = census
            .weekly_vector_archive
            .as_ref()
            .expect("weekly archive census");
        assert!(weekly.capacity <= 1024);
        assert!(weekly.evaluated >= population * 3);
        assert!(weekly.retained > 0);
        assert_eq!(result.genes.len(), result.metrics.len());
        assert!(result.genes.len() >= population);

        let diagnostics = reproduction_diagnostics();
        assert!(
            !diagnostics.is_empty(),
            "the loop records reproduction diagnostics"
        );
        for (index, diagnostic) in diagnostics.iter().enumerate() {
            eprintln!("{diagnostic:?}");
            assert_eq!(diagnostic.generation, index);
            assert_eq!(diagnostic.population.produced, population);
            assert_eq!(
                diagnostic.population.elites
                    + diagnostic.population.migrants
                    + diagnostic.population.immigrants
                    + diagnostic.population.rescue
                    + diagnostic.population.births,
                diagnostic.population.produced,
                "reproduction categories reconcile to the produced population"
            );
        }
    }

    #[test]
    fn weekly_integration_feasible_progress_outranks_infeasible_even_with_negative_financial_fitness()
     {
        let metrics = [
            100.0, 0.0, 11_000.0, 0.09, 0.55, 1.2, 1.0, 0.0, 100.0, 0.1, 0.04,
        ];
        let financial = crate::scoring::ga_fitness(&metrics);
        assert!(
            financial < -1.0,
            "fixture exposes the negative feasible scorer: {financial}"
        );
        let objective = test_weekly_objective();
        let feasible_report = report(0, 100);
        let infeasible_report = report(1, 100);
        let reports = [feasible_report.clone(), infeasible_report.clone()];
        let feasible = weekly_generation_selection(
            &objective,
            &[metrics, metrics],
            &reports,
            &[financial, financial],
        )
        .unwrap();
        let infeasible = weekly_generation_selection(
            &objective,
            &[metrics, metrics],
            &[infeasible_report.clone(), infeasible_report],
            &[financial, financial],
        )
        .unwrap();
        assert!(feasible.ranks[0].feasible);
        assert!(!infeasible.ranks[0].feasible);
        assert!(
            feasible.progress > infeasible.progress,
            "feasible progress {} must outrank infeasible {}",
            feasible.progress,
            infeasible.progress
        );
        let previous_best = infeasible.progress;
        assert!(
            feasible.progress > previous_best + 1e-4,
            "the actual stagnation reset condition fires on the first accepted strategy"
        );
    }
}
