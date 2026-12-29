//! Positive and negative controls for the discovery chain.
//!
//! Runs the canonical research discovery on real EURUSD candles after replacing
//! ONE base-timeframe feature column with a signal whose strength is known. A
//! chain that cannot find a planted edge, or that reports one where none was
//! planted, is broken however good an ordinary run looks.
//!
//! * `oracle` - the forward return itself (deliberate look-ahead). The chain
//!   must export a very profitable portfolio that also holds up on the
//!   reserved tail.
//! * `noisy`  - the oracle mixed with noise, correlation `RHO`. Measures how
//!   strong an edge has to be before the chain keeps it.
//! * `random` - pure noise. The chain must export nothing.
//! * `rule`   - only for the synthetic twin market with a marked candle: the
//!   sign of a body of at least 12 pips printed 1 to 6 bars ago, else 0.
//! * `marker` - the same without the lag: the sign of this bar's own body if it
//!   is at least 12 pips. The market drifts from the second bar after it, so this
//!   is the signal that captures the whole drift when fills wait for the next
//!   close.
//!   Causal, so it separates "no feature shows the signal" from "the search
//!   or the gates lose it". `TARGET` is the name prefix of the column to
//!   replace (default `rsi`); a force-kept family such as `fp_` reaches the GA
//!   whatever the prefilter thinks of it.
//! * `next_range` - high minus low of the next bar, a one-bar leak. Only to see
//!   that `SUFFIX_PROBE` finds it.
//! * `real`   - no replacement (the ordinary run).
//!
//! Never trade its output: most modes contain look-ahead or noise by
//! construction.
//!
//! ```text
//! python scripts/research/export_release_csv.py <release-dir> csv
//! CSV_DIR=csv MODE=oracle OUT_DIR=out/oracle \
//!     cargo run --release -p neoethos-search --example positive_control
//! ```
//!
//! Variables (defaults): `MODE` (none, it must be set), `RHO` 0.1, `HORIZON` 24 bars,
//! `START_MS` 2019-01-01, `END_MS` 2025-01-01 (later data stays sealed),
//! `BASE` H1, `HIGHER` H4,D1, `POP` 200, `GENS` 1000, `MAX_HOURS` 1.0,
//! `CONFIG_FILE` config.yaml, `PINS` the approved sha256 per timeframe
//! (required for `real`), `SUFFIX_PROBE` to change every bar the search must not
//! have seen (`exact` and `aligned` mirror prices, `volume` scales volume, `range`
//! raises highs; `stage1-columns.txt` in `OUT_DIR` and the lines of
//! `RUST_LOG=neoethos_search::generation_digest=trace` must stay the same),
//! `COLUMNS_ONLY=1` to stop once `stage1-columns.txt` is written,
//! `CPCV_CUTS=1` to end positions where a cross-validation fold skips rows,
//! `FILL` next_close (one bar after the signal) or next_open (as live fills),
//! `LEDGER=1` to keep the per-trial return matrix,
//! `RANKING_AUDIT=1` to write the prefilter score table and stop before the GA,
//! `NOISE_SEED` 20261226 for the noise of `noisy` and `random`,
//! `GA_SEED` to repeat a search exactly,
//! `OVER_ERROR=1` to rank the columns by |correlation| over its error,
//! `EXPORT_AT` a file of moments, to write every feature at them and stop,
//! `RANKING_SEEDS=0-19` (with `RANKING_AUDIT`) to write one score table for
//! `oracle` and then for `noisy` at 0.1 and 0.05 and `random` with each of these
//! seeds, all planted in the same column of one feature build, plus
//! `planted.txt`, the digest of every planted column over Stage 1. With a `MODE`
//! other than `oracle` only that one, at `RHO`, with each seed.
//!
//! `OUT_DIR` must not exist yet. Its `inputs.json` holds the digests of the
//! program, the settings and the bars the run read, before and after the end of
//! Stage 1.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use neoethos_data::core::dataset_manifest::ProducerProvenanceEnvelopeV1;
use neoethos_data::{
    BarTimestampConvention, CanonicalDatasetIdentity, CanonicalOhlcvPublishRequest,
    CanonicalTimeframe, CanonicalVolumeRef, FeatureBuildOptions, FeatureCellValidity, FeatureData,
    FeatureFrame, Ohlcv, QuantitativeFeatureSemantics, load_symbol_dataset_with_timeframes,
    prepare_multitimeframe_features_with_options, publish_canonical_ohlcv_generation,
};
use neoethos_search::data_selection::CanonicalSearchRunInputV2;
use neoethos_search::{
    CanonicalTrendbarResearchCostAssumptionsV2, CanonicalTrendbarResearchExecutionContractV3,
    DiscoveryConfig, PropFirmRiskRules,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sha2::{Digest, Sha256};

fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn read_csv(file: &[u8], start_ms: i64) -> Result<Ohlcv> {
    let end_ms: i64 = env("END_MS", "1735689600000").parse()?; // 2025-01-01
    let mut ts = Vec::new();
    let (mut o, mut h, mut l, mut c, mut v) = (vec![], vec![], vec![], vec![], vec![]);
    for line in std::io::BufReader::new(file).lines().skip(1) {
        let line = line?;
        let f: Vec<&str> = line.split(',').collect();
        ensure!(f.len() == 6, "bad csv row: {line}");
        let t: i64 = f[0].parse()?;
        if t < start_ms || t >= end_ms {
            continue;
        }
        ts.push(t);
        o.push(f[1].parse()?);
        h.push(f[2].parse()?);
        l.push(f[3].parse()?);
        c.push(f[4].parse()?);
        v.push(f[5].parse()?);
    }
    Ok(Ohlcv {
        timestamp: Some(ts),
        open: o,
        high: h,
        low: l,
        close: c,
        volume: Some(v),
    })
}

/// `PINS`, the approved sha256 per timeframe: `H1=<hex>,H4=<hex>,D1=<hex>`.
fn parse_pins(pins: &str) -> Result<BTreeMap<String, String>> {
    let parsed: BTreeMap<String, String> = pins
        .split(',')
        .filter_map(|pin| pin.split_once('='))
        .map(|(tf, sha)| (tf.trim().to_string(), sha.trim().to_string()))
        .collect();
    ensure!(
        parsed.len() == pins.split(',').count()
            && parsed
                .values()
                .all(|sha| sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit())),
        "PINS must list one sha256 per timeframe, like H1=<hex>,H4=<hex>"
    );
    Ok(parsed)
}

/// The bars that open at `cut_ms` or later.
fn bars_from(bars: &Ohlcv, cut_ms: i64) -> std::ops::Range<usize> {
    let times = bars.timestamp.as_deref().unwrap_or_default();
    times.partition_point(|&t| t < cut_ms)..times.len()
}

/// Mirror every bar from `cut_ms` on around `pivot`. What the search did before
/// that moment must not change.
fn mirror_from(bars: &mut Ohlcv, cut_ms: i64, pivot: f64) {
    for i in bars_from(bars, cut_ms) {
        let flip = |price: f64| 2.0 * pivot - price;
        bars.open[i] = flip(bars.open[i]);
        bars.close[i] = flip(bars.close[i]);
        (bars.high[i], bars.low[i]) = (flip(bars.low[i]), flip(bars.high[i]));
    }
}

/// The columns a strategy really reads: a term without weight says nothing.
fn active_terms<'a>(gene: &neoethos_search::genetic::Gene, names: &'a [String]) -> Vec<&'a str> {
    let mut sums = BTreeMap::new();
    for (&index, weight) in gene.indices.iter().zip(&gene.weights) {
        *sums.entry(index).or_insert(0.0) += weight;
    }
    sums.into_iter()
        .filter(|(_, weight)| weight.abs() > 1e-6)
        .filter_map(|(index, _)| names.get(index).map(String::as_str))
        .collect()
}

/// Every run gets a folder of its own: a second one in the same folder would put
/// its receipt next to the results of the first.
fn claim_out_dir(path: &std::path::Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::create_dir(path)
        .with_context(|| format!("OUT_DIR {} must not exist yet", path.display()))
}

/// What the run read of one timeframe, on both sides of `cut_ms`: digests of the
/// bars as they are and of the later ones as `mirror_from` would leave them, so
/// that two runs show one closed past and the exact mirror behind it.
fn bars_receipt(bars: &Ohlcv, cut_ms: i64, pivot: f64) -> serde_json::Value {
    let digest = |bars: &Ohlcv, rows: std::ops::Range<usize>| {
        let mut digest = Sha256::new();
        for time in &bars.timestamp.as_deref().unwrap_or_default()[rows.clone()] {
            digest.update(time.to_le_bytes());
        }
        let volume = bars.volume.as_deref().unwrap_or_default();
        for series in [&bars.open, &bars.high, &bars.low, &bars.close, volume] {
            for value in &series[rows.clone()] {
                digest.update(value.to_bits().to_le_bytes());
            }
        }
        format!("{:x}", digest.finalize())
    };
    let later = bars_from(bars, cut_ms);
    let mut mirrored = bars.clone();
    mirror_from(&mut mirrored, cut_ms, pivot);
    serde_json::json!({
        "closed": later.start,
        "later": later.len(),
        "closed_sha256": digest(bars, 0..later.start),
        "later_sha256": digest(bars, later.clone()),
        "later_mirrored_sha256": digest(&mirrored, later),
    })
}

fn scale_volume_from(bars: &mut Ohlcv, cut_ms: i64) {
    let later = bars_from(bars, cut_ms);
    for volume in bars.volume.iter_mut().flat_map(|v| &mut v[later.clone()]) {
        *volume = 3.0 * *volume + 1.0;
    }
}

/// Raise the highs from `cut_ms` on by one and two ranges in turn. A mirror
/// keeps every bar's high minus low, so it cannot show who reads that.
fn widen_from(bars: &mut Ohlcv, cut_ms: i64) {
    for (step, i) in bars_from(bars, cut_ms).enumerate() {
        let range = (bars.high[i] - bars.low[i]).max(0.0001);
        bars.high[i] += range * (1 + step % 2) as f64;
    }
}

/// One digest per column over the rows up to the end of Stage 1. It shows a
/// leak even in a column the search never picks.
fn column_digests(features: &FeatureFrame, end: usize) -> Result<String> {
    let mut lines = String::new();
    for index in 0..features.n_features() {
        let batch = features.project_columns(&[index], 0..end)?;
        let column = &batch.columns[0];
        let mut digest = Sha256::new();
        for (value, validity) in column.values.iter().zip(&column.validity) {
            digest.update(value.to_bits().to_le_bytes());
            digest.update([*validity as u8]);
        }
        lines += &format!("{} {:x}\n", column.name, digest.finalize());
    }
    Ok(lines)
}

/// Every feature of the base timeframe as the search computes it but unscaled,
/// for research outside the engine. `at` is a file of UTC milliseconds, one per
/// line. `features.f32` holds, column after column in the order of `names.txt`,
/// the value of the last bar closed at each moment, then the value of the bar
/// before it; a cell without a valid value is NaN.
fn export_features(
    dataset: &neoethos_data::SymbolDataset,
    base: &str,
    at: &str,
    out_dir: &std::path::Path,
) -> Result<()> {
    let options = FeatureBuildOptions {
        quantitative_semantics: QuantitativeFeatureSemantics::RollingValidityV5,
        ..FeatureBuildOptions::default()
    };
    let features = prepare_multitimeframe_features_with_options(dataset, base, &options)?;
    let width = duration_ms(base)?;
    let frame = dataset.canonical_frame(base)?;
    let opens = frame.ohlcv().timestamp.clone().context("base timestamps")?;
    ensure!(opens.len() == features.n_samples(), "rows and bars differ");
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(at)?.lines() {
        let now: i64 = line.trim().parse()?;
        rows.push(opens.partition_point(|&open| open + width <= now));
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(out_dir.join("features.f32"))?);
    for index in 0..features.n_features() {
        let batch = features.project_columns(&[index], 0..opens.len())?;
        let column = &batch.columns[0];
        for back in [1, 2] {
            for &closed in &rows {
                let value = closed
                    .checked_sub(back)
                    .filter(|&row| column.validity[row].is_valid())
                    .map_or(f32::NAN, |row| column.values[row] as f32);
                std::io::Write::write_all(&mut out, &value.to_le_bytes())?;
            }
        }
    }
    std::io::Write::flush(&mut out)?;
    std::fs::write(out_dir.join("names.txt"), features.names.join("\n"))?;
    println!(
        "{} columns at {} moments",
        features.n_features(),
        rows.len()
    );
    Ok(())
}

fn duration_ms(tf: &str) -> Result<i64> {
    let unit = match tf.get(..1) {
        Some("M") => 60_000,
        Some("H") => 3_600_000,
        Some("D") => 86_400_000,
        _ => anyhow::bail!("no fixed bar width for {tf}"),
    };
    let count: i64 = tf[1..]
        .parse()
        .with_context(|| format!("no fixed bar width for {tf}"))?;
    Ok(count * unit)
}

/// The base rows this run searches on, from the search's own resolver.
fn stage1_rows(
    settings: &neoethos_core::Settings,
    base: &str,
    base_times: &[i64],
) -> Result<std::ops::Range<usize>> {
    let train = neoethos_search::canonical_discovery_normalization_training_rows(base_times.len())?;
    let mut options = FeatureBuildOptions {
        normalization_training_rows: Some(train.clone()),
        ..FeatureBuildOptions::default()
    };
    neoethos_search::fit_discovery_normalization_on_stage1_rows(
        &mut options,
        settings,
        base,
        None,
        base_times,
    )?;
    let fit = options.normalization_fit_rows.unwrap_or(train);
    ensure!(
        !fit.is_empty() && fit.end < base_times.len(),
        "Stage 1 {fit:?} leaves no later bars to change"
    );
    Ok(fit)
}

fn normal(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
    let u2: f64 = rng.random_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Forward return over `horizon` bars in units of causal ATR(14).
fn forward_return_z(ohlcv: &Ohlcv, horizon: usize) -> Vec<Option<f64>> {
    let n = ohlcv.close.len();
    let mut tr = vec![0.0; n];
    for i in 0..n {
        let prev = if i == 0 {
            ohlcv.open[0]
        } else {
            ohlcv.close[i - 1]
        };
        tr[i] = (ohlcv.high[i] - ohlcv.low[i])
            .max((ohlcv.high[i] - prev).abs())
            .max((ohlcv.low[i] - prev).abs());
    }
    (0..n)
        .map(|i| {
            if i < 14 || i + horizon >= n {
                return None;
            }
            let atr: f64 = tr[i + 1 - 14..=i].iter().sum::<f64>() / 14.0;
            (atr > 0.0).then(|| {
                (ohlcv.close[i + horizon] - ohlcv.close[i]) / (atr * (horizon as f64).sqrt())
            })
        })
        .collect()
}

/// `z` in units of its own mean and spread, both taken only from targets that
/// lie wholly inside the rows the search learns on. Taken over the whole input,
/// a wild later year would change the strength of the planted signal earlier. A
/// target that crosses one of `borders` has no value: it would carry prices
/// from one side to the other.
fn standardize(
    z: &[Option<f64>],
    horizon: usize,
    fit: &std::ops::Range<usize>,
    borders: &[usize],
) -> Result<Vec<Option<f64>>> {
    let inside: Vec<f64> = (fit.start..fit.end.min(z.len()).saturating_sub(horizon))
        .filter_map(|row| z[row])
        .collect();
    ensure!(inside.len() > 1, "no whole target inside {fit:?}");
    let mean = inside.iter().sum::<f64>() / inside.len() as f64;
    let sd = (inside.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / inside.len() as f64).sqrt();
    ensure!(sd > 0.0, "the targets inside {fit:?} never change");
    let crosses = |row: usize| borders.iter().any(|&b| row < b && row + horizon >= b);
    Ok(z.iter()
        .enumerate()
        .map(|(row, v)| v.filter(|_| !crosses(row)).map(|v| (v - mean) / sd))
        .collect())
}

/// Sign of the latest candle body of at least 12 pips printed 1 to 6 bars
/// before `row`, else 0.
fn marked_candle_rule(ohlcv: &Ohlcv, row: usize) -> f64 {
    (1..=6usize)
        .filter_map(|back| row.checked_sub(back))
        .find_map(|at| marked_body(ohlcv, at))
        .unwrap_or(0.0)
}

/// Sign of the body of bar `row` if it is at least 12 pips.
fn marked_body(ohlcv: &Ohlcv, row: usize) -> Option<f64> {
    let body = ohlcv.close[row] - ohlcv.open[row];
    (body.abs() >= 0.0012).then(|| body.signum())
}

/// What takes the place of one column. The noise of a seed is the same in
/// every mode and for every change of later prices.
struct Planted {
    mode: String,
    rho: f64,
    seed: u64,
    tag: String,
}

/// `RANKING_SEEDS`, first and last seed: `0-19`.
fn ranking_controls(seeds: &str, mode: &str, rho: f64) -> Result<Vec<Planted>> {
    let (first, last) = seeds
        .split_once('-')
        .context("RANKING_SEEDS is like 0-19")?;
    let seeds = first.parse::<u64>()?..=last.parse::<u64>()?;
    ensure!(!seeds.is_empty(), "RANKING_SEEDS is like 0-19");
    let plant = |mode: &str, rho: f64, seed: u64| Planted {
        mode: mode.to_string(),
        rho,
        seed,
        tag: format!("{mode}-{rho}-s{seed}"),
    };
    if mode != "oracle" {
        return Ok(seeds.map(|seed| plant(mode, rho, seed)).collect());
    }
    let mut controls = vec![plant("oracle", 1.0, *seeds.start())];
    for (mode, rho) in [("noisy", 0.1), ("noisy", 0.05), ("random", 0.0)] {
        controls.extend(seeds.clone().map(|seed| plant(mode, rho, seed)));
    }
    Ok(controls)
}

fn replace_column(
    features: &mut FeatureFrame,
    ohlcv: &Ohlcv,
    planted: &Planted,
    horizon: usize,
    fit: &std::ops::Range<usize>,
) -> Result<Option<String>> {
    let (mode, rho) = (planted.mode.as_str(), planted.rho);
    if mode == "real" {
        return Ok(None);
    }
    let prefix = env("TARGET", "rsi");
    let target = features
        .names
        .iter()
        .position(|name| name.to_ascii_lowercase().starts_with(&prefix))
        .with_context(|| format!("no base column starting with {prefix} to replace"))?;
    // The search never sees the rows after its own window until the reserved
    // tail is opened, so that border counts as much as the end of Stage 1.
    let search_end =
        neoethos_search::canonical_discovery_normalization_training_rows(ohlcv.close.len())?.end;
    let z = standardize(
        &forward_return_z(ohlcv, horizon),
        horizon,
        fit,
        &[fit.start, fit.end, search_end],
    )?;
    let mut rng = StdRng::seed_from_u64(planted.seed);
    let values: Vec<Option<f64>> = z
        .iter()
        .enumerate()
        .map(|(row, item)| {
            let noise = normal(&mut rng);
            match mode {
                // The rows without a target stay empty, as in the other two.
                "random" => item.map(|_| noise),
                "rule" => Some(marked_candle_rule(ohlcv, row)),
                "marker" => Some(marked_body(ohlcv, row).unwrap_or(0.0)),
                // Reads one bar ahead: a leakage check has to find it.
                "next_range" => ohlcv
                    .high
                    .get(row + 1)
                    .map(|high| high - ohlcv.low[row + 1]),
                "oracle" => *item,
                "noisy" => item.map(|v| rho * v + (1.0 - rho * rho).sqrt() * noise),
                _ => None,
            }
        })
        .collect();
    if !matches!(features.data, FeatureData::InMemory(_)) {
        let every: Vec<usize> = (0..features.n_features()).collect();
        let batch = features.project_columns(&every, 0..features.n_samples())?;
        // Move, do not clone: the full H1 cube is several gigabytes.
        let batch = std::sync::Arc::try_unwrap(batch)
            .map_err(|_| anyhow::anyhow!("projected feature batch is shared"))?;
        features.data = FeatureData::InMemory(batch.columns);
    }
    let FeatureData::InMemory(columns) = &mut features.data else {
        anyhow::bail!("expected an in-memory feature frame");
    };
    let column = &mut columns[target];
    for (row, value) in values.iter().enumerate() {
        match value {
            Some(v) => {
                column.values[row] = *v;
                column.validity[row] = FeatureCellValidity::Valid;
            }
            None => {
                column.values[row] = f64::NAN;
                column.validity[row] = FeatureCellValidity::MissingInput;
            }
        }
    }
    Ok(Some(features.names[target].clone()))
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(env("RUST_LOG", "warn,neoethos_search::funnel=info"))
        .with_writer(std::io::stderr)
        .init();

    let csv_dir = PathBuf::from(env("CSV_DIR", "csv"));
    let out_dir = PathBuf::from(env("OUT_DIR", "target/positive-control"));
    // No default: a run on real bars must not fall back to a planted column.
    let mode = std::env::var("MODE").context("set MODE; `real` replaces no column")?;
    let rho: f64 = env("RHO", "0.1").parse()?;
    let horizon: usize = env("HORIZON", "24").parse()?;
    let start_ms: i64 = env("START_MS", "1546300800000").parse()?; // 2019-01-01
    let base = env("BASE", "H1");
    let higher = env("HIGHER", "H4,D1");
    let higher: Vec<&str> = higher.split(',').filter(|tf| !tf.is_empty()).collect();

    let config_file = env("CONFIG_FILE", "config.yaml");
    let mut settings = neoethos_core::Settings::from_yaml(&config_file)?;
    settings.system.symbol = "EURUSD".to_string();
    settings.system.account_currency = "EUR".to_string();
    if let Ok(mode_name) = std::env::var("DISCOVERY_MODE") {
        settings.models.discovery_mode = mode_name.clone();
        settings.system.trading_mode = mode_name;
    }
    if let Ok(seed) = std::env::var("GA_SEED") {
        settings.models.search_runtime.seed = Some(seed.parse()?);
    }
    // Set before anything reads the settings: the normalizer and Stage 1 must
    // see the same share.
    if let Ok(stage1) = std::env::var("STAGE1") {
        settings.models.discovery_runtime.funnel_stage1_pct = stage1.parse()?;
    }
    // The same process-wide installs as `neoethos-cli` and the desktop app.
    // Without them features stay un-normalized and many knobs keep defaults.
    neoethos_search::install_search_runtime_overrides_from_settings(&settings);
    // A shared signature file would carry genes from one control into the next.
    ensure!(
        neoethos_search::current_seen_signature_memory_runtime_overrides()
            .file_path
            .is_none(),
        "a control needs models.seen_signature_runtime.file_path unset"
    );
    neoethos_core::system::install_hardware_runtime_overrides_from_settings(&settings);
    neoethos_data::install_data_runtime_overrides(settings.models.data_runtime.normalize_features);

    // Only files this export wrote: a CSV left over from an earlier one (other
    // clock or symbol) must not slip in.
    let manifest_path = csv_dir.join("manifest.json");
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&manifest_path).with_context(|| manifest_path.display().to_string())?,
    )?;
    ensure!(
        manifest["symbol"] == "EURUSD",
        "CSV_DIR is not a EURUSD export"
    );

    let root = tempfile::tempdir()?;
    let mut timeframes = vec![base.as_str()];
    timeframes.extend(higher.iter().copied());
    // The manifest lies beside the files, so whoever changes one can change the
    // other. A run on real bars also needs the digests its protocol approved.
    let pins = std::env::var("PINS")
        .ok()
        .map(|pins| parse_pins(&pins))
        .transpose()?;
    ensure!(
        mode != "real" || pins.is_some(),
        "MODE=real needs PINS, the sha256 its protocol approved for each timeframe"
    );
    let mut loaded = Vec::new();
    for tf in &timeframes {
        let path = csv_dir.join(format!("{tf}.csv"));
        // Hash and parse the same bytes: the file may change between two reads.
        let bytes = std::fs::read(&path).with_context(|| path.display().to_string())?;
        let found = format!("{:x}", Sha256::digest(&bytes));
        ensure!(
            manifest["files"][*tf]["csv_sha256"].as_str() == Some(found.as_str()),
            "{} is not the file manifest.json lists; export again",
            path.display()
        );
        if let Some(pins) = &pins {
            ensure!(
                pins.get(*tf) == Some(&found),
                "{} has sha256 {found}, which PINS does not approve",
                path.display()
            );
        }
        println!("input {tf} sha256={found}");
        loaded.push((*tf, read_csv(&bytes, start_ms)?));
    }
    let probe = env("SUFFIX_PROBE", "none");
    let base_times = loaded[0].1.timestamp.clone().context("base timestamps")?;
    let fit = stage1_rows(&settings, &base, &base_times)?;
    let last = fit.end - 1;
    let stage1_close = base_times[last] + duration_ms(&base)?;
    let exact_pivot = loaded[0].1.close[last];
    if probe != "none" {
        // The first bar of the coarsest timeframe that opens more than one of
        // its bars later: from there on no bar spans the change.
        let margin = duration_ms(timeframes.last().context("timeframes")?)?;
        let aligned = loaded
            .last()
            .and_then(|(_, bars)| bars.timestamp.as_deref())
            .context("coarsest timestamps")?
            .iter()
            .copied()
            .find(|&t| t > stage1_close + margin)
            .context("no bars after Stage 1")?;
        let aligned_pivot = loaded[0].1.close[base_times.partition_point(|&t| t < aligned) - 1];
        let mut changed = Vec::new();
        for (tf, bars) in &mut loaded {
            // `exact` starts with the first bar that closes after Stage 1. A
            // coarser bar still open at that moment changes too: the search may
            // not have read it yet.
            let first_open = stage1_close - duration_ms(tf)? + 1;
            match probe.as_str() {
                "aligned" => mirror_from(bars, aligned, aligned_pivot),
                "exact" => mirror_from(bars, first_open, exact_pivot),
                "volume" => scale_volume_from(bars, first_open),
                "range" => widen_from(bars, first_open),
                other => {
                    anyhow::bail!("SUFFIX_PROBE={other}: use aligned, exact, volume or range")
                }
            }
            let from = if probe == "aligned" {
                aligned
            } else {
                first_open
            };
            changed.push(format!("{tf}:{}", bars_from(bars, from).len()));
        }
        println!(
            "SUFFIX_PROBE={probe}: Stage 1 is rows {fit:?}, bars changed {}",
            changed.join(" ")
        );
    }
    let mut receipts = serde_json::Map::new();
    for (tf, bars) in &loaded {
        let first_open = stage1_close - duration_ms(tf)? + 1;
        receipts.insert(tf.to_string(), bars_receipt(bars, first_open, exact_pivot));
    }
    let sha256_of = |path: &std::path::Path| -> Result<String> {
        let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    };
    claim_out_dir(&out_dir)?;
    std::fs::write(
        out_dir.join("inputs.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "suffix_probe": probe,
            "stage1_rows": [fit.start, fit.end],
            "program_sha256": sha256_of(&std::env::current_exe()?)?,
            "config_sha256": sha256_of(config_file.as_ref())?,
            "csv_sha256": timeframes
                .iter()
                .map(|tf| (tf.to_string(), manifest["files"][*tf]["csv_sha256"].clone()))
                .collect::<serde_json::Map<_, _>>(),
            "bars": receipts,
            // What the variables ask for on top of the settings file.
            "run": {
                "mode": mode,
                "rho": rho,
                "noise_seed": env("NOISE_SEED", "20261226"),
                "ranking_seeds": std::env::var("RANKING_SEEDS").ok(),
                "target": env("TARGET", "rsi"),
                "horizon": horizon,
                "population": env("POP", "200"),
                "generations": env("GENS", "1000"),
                "fill": env("FILL", "next_close"),
                "over_error_ranking": env("OVER_ERROR", "0") == "1",
                "cpcv_cuts": env("CPCV_CUTS", "0") == "1",
            },
            // As resolved, so with every default.
            "ga": neoethos_search::genetic::current_genetic_search_runtime_overrides(),
        }))?,
    )?;
    for (tf, bars) in &loaded {
        let identity = CanonicalDatasetIdentity::external(
            "positive-control",
            "EURUSD",
            tf.parse::<CanonicalTimeframe>()
                .map_err(|e| anyhow::anyhow!(e.to_string()))?,
            BarTimestampConvention::BarOpen,
        )
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let provenance = ProducerProvenanceEnvelopeV1::new(
            "neoethos.positive-control.v1",
            tf.as_bytes().to_vec(),
        )
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        publish_canonical_ohlcv_generation(CanonicalOhlcvPublishRequest {
            configured_root: root.path(),
            identity: &identity,
            expected_generation: None,
            provenance: &provenance,
            ohlcv: bars,
            volume: CanonicalVolumeRef::Float64(bars.volume.as_deref().context("volume")?),
            rows_per_chunk: 65_536,
        })?;
    }

    let dataset = load_symbol_dataset_with_timeframes(root.path(), "EURUSD", &timeframes)?;
    let base_frame = dataset.canonical_frame(&base)?;
    if let Ok(times) = std::env::var("EXPORT_AT") {
        return export_features(&dataset, &base, &times, &out_dir);
    }
    // Same feature recipe as the CPU research path of `neoethos-cli`: the split
    // at 80%, robust normalization fitted on the Stage-1 rows, and
    // RollingValidityV5.
    let mut feature_options = FeatureBuildOptions {
        higher_tfs: higher.iter().map(|s| s.to_string()).collect(),
        normalization_training_rows: Some(
            neoethos_search::canonical_discovery_normalization_training_rows(
                base_frame.ohlcv().len(),
            )?,
        ),
        drop_columns_without_normalization_training_support: true,
        quantitative_semantics: QuantitativeFeatureSemantics::RollingValidityV5,
        ..FeatureBuildOptions::default()
    };
    neoethos_search::fit_discovery_normalization_on_stage1_rows(
        &mut feature_options,
        &settings,
        &base,
        None,
        base_frame
            .ohlcv()
            .timestamp
            .as_deref()
            .context("base timestamps")?,
    )?;
    let mut features =
        prepare_multitimeframe_features_with_options(&dataset, &base, &feature_options)?;
    let controls = match std::env::var("RANKING_SEEDS") {
        Ok(seeds) => {
            ensure!(
                std::env::var("RANKING_AUDIT").is_ok() && mode != "real",
                "RANKING_SEEDS only ranks planted columns: set RANKING_AUDIT and a planted MODE"
            );
            ranking_controls(&seeds, &mode, rho)?
        }
        Err(_) => vec![Planted {
            mode: mode.clone(),
            rho,
            seed: env("NOISE_SEED", "20261226").parse()?,
            tag: format!("{mode}-{rho}"),
        }],
    };
    ensure!(
        features.n_samples() == base_times.len(),
        "features have {} rows, the base series {}",
        features.n_samples(),
        base_times.len()
    );
    let search = |features: &FeatureFrame,
                  replaced: &Option<String>,
                  planted: &Planted|
     -> Result<()> {
        let (mode, rho, tag) = (planted.mode.as_str(), planted.rho, planted.tag.as_str());
        println!(
            "mode={mode} rho={rho} seed={} horizon={horizon} rows={} columns={} replaced={replaced:?}",
            planted.seed,
            features.n_samples(),
            features.n_features()
        );
        let identity = CanonicalDatasetIdentity::external(
            "positive-control",
            "EURUSD",
            base.parse::<CanonicalTimeframe>()
                .map_err(|e| anyhow::anyhow!(e.to_string()))?,
            BarTimestampConvention::BarOpen,
        )
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let input =
            CanonicalSearchRunInputV2::from_fresh_feature_frame(&identity, &features, &base_frame)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;

        ensure!(
            (mode == "real") == replaced.is_none(),
            "MODE={mode} left the features in the wrong state: replaced {replaced:?}"
        );

        let costs = CanonicalTrendbarResearchCostAssumptionsV2 {
            symbol: "EURUSD",
            account_currency: "EUR",
            assumption_source_id: "neoethos.positive-control.v1",
            assumption_source_sha256: "",
            pip_size: 0.0001,
            pip_value_per_lot: 9.2,
            full_spread_pips_assumption: 0.8,
            slippage_pips_per_fill_assumption: 0.1,
            commission_account_per_lot_per_fill_assumption: 3.0,
            swap_long_pips_per_day: -0.6,
            swap_short_pips_per_day: 0.1,
            pnl_conversion_fee_rate: 0.0,
        };
        // The assumptions are their own source: hash what is written here.
        let cost_spec = format!(
            "EURUSD EUR pip_size={} pip_value_per_lot={} spread={} slippage_per_fill={} \
         commission_per_fill={} swap_long={} swap_short={} conversion_fee={}",
            costs.pip_size,
            costs.pip_value_per_lot,
            costs.full_spread_pips_assumption,
            costs.slippage_pips_per_fill_assumption,
            costs.commission_account_per_lot_per_fill_assumption,
            costs.swap_long_pips_per_day,
            costs.swap_short_pips_per_day,
            costs.pnl_conversion_fee_rate,
        );
        let source_sha = format!("{:x}", Sha256::digest(cost_spec.as_bytes()));
        println!("costs: {cost_spec} sha256={source_sha}");
        let contract = CanonicalTrendbarResearchExecutionContractV3::new(
            input.receipt().clone(),
            CanonicalTrendbarResearchCostAssumptionsV2 {
                assumption_source_sha256: &source_sha,
                ..costs
            },
        )?;

        let mut config = DiscoveryConfig::try_from_settings_for_canonical_trendbar_research(
            &settings, &contract,
        )?;
        config.timeframe_label = base.clone();
        config.evaluation_symbol = "EURUSD".to_string();
        config.evaluation_account_currency = "EUR".to_string();
        config.higher_timeframes = higher.iter().map(|s| s.to_string()).collect();
        config.population = env("POP", "200").parse()?;
        config.population_auto = false;
        config.generations = env("GENS", "1000").parse()?;
        config.max_hours = env("MAX_HOURS", "1.0").parse()?;
        config.discovery_ledger_enabled = env("LEDGER", "0") == "1";
        config.discovery_ledger_cache_dir = out_dir.join("ledger").display().to_string();
        config.next_open_fills = match env("FILL", "next_close").as_str() {
            "next_close" => None,
            "next_open" => Some(neoethos_search::eval::NextOpenFills::new(
                base_frame.ohlcv(),
                duration_ms(&base)?,
            )?),
            other => anyhow::bail!("FILL={other}: use next_close or next_open"),
        };
        config.cpcv_cut_folds = env("CPCV_CUTS", "0") == "1";
        config.runtime_overrides.prefilter_over_error_ranking = env("OVER_ERROR", "0") == "1";
        let config = config.apply_mode_overrides();
        println!(
            "config: fill_at_next_open={} mode={:?} pop={} gens={} candidates={} portfolio={} risk={}..{} stage1={} wf={} cpcv={} max_pbo={} prop_min_pass={}",
            config.next_open_fills.is_some(),
            config.mode,
            config.population,
            config.generations,
            config.candidate_count,
            config.portfolio_size,
            config.risk_per_trade_min,
            config.risk_per_trade_max,
            config.runtime_overrides.funnel_stage1_pct,
            config.walkforward_splits,
            config.enable_cpcv,
            config.max_pbo,
            config.prop_firm_min_pass_rate
        );

        if std::env::var("RANKING_AUDIT").is_ok() {
            let path = out_dir.join(format!("{tag}-prefilter-ranking.json"));
            // The audit ends with its own typed error to stop before the GA.
            match neoethos_search::discovery::run_prefilter_ranking_audit_v1(
                &input, &config, &contract, &path,
            ) {
                Err(error)
                    if error
                        .is::<neoethos_search::discovery::PrefilterRankingAuditCompleteV1>() =>
                {
                    println!("ranking audit written to {}", path.display());
                    return Ok(());
                }
                Err(error) => return Err(error),
                Ok(_) => anyhow::bail!("the ranking audit returned without its completion signal"),
            }
        }
        let oos_path = out_dir.join(format!("{tag}-oos.json"));
        let research =
        neoethos_search::discovery::run_canonical_trendbar_research_discovery_with_holdout_and_research_oos_v3(
            &input,
            &config,
            &contract,
            PropFirmRiskRules::default(),
            &oos_path,
            |progress| eprintln!("progress {progress:?}"),
        )?;
        let result = research.discovery_result();

        if let Some(funnel) = &result.funnel_profile {
            std::fs::write(
                out_dir.join(format!("{tag}-funnel.json")),
                serde_json::to_vec_pretty(funnel)?,
            )?;
            println!(
                "outcome={} bottleneck={}",
                funnel.outcome, funnel.bottleneck_stage
            );
            for stage in &funnel.stages {
                println!("stage {}", serde_json::to_string(stage)?);
            }
        }
        println!(
            "portfolio={} candidates={} pbo={}",
            result.portfolio.len(),
            result.candidates.len(),
            result.validation_gates.pbo_summary()
        );
        let replaced_index = replaced.as_ref().and_then(|name| {
            result
                .effective_feature_names
                .iter()
                .position(|n| n == name)
        });
        println!(
            "replaced_column_survived_prefilter={}",
            replaced_index.is_some()
        );
        let active: BTreeMap<&str, Vec<&str>> = result
            .candidates
            .iter()
            .chain(&result.portfolio)
            .map(|gene| {
                (
                    gene.strategy_id.as_str(),
                    active_terms(gene, &result.effective_feature_names),
                )
            })
            .collect();
        // The last list before the luck test.
        let pool: Vec<&str> = result
            .quality_metrics
            .iter()
            .map(|metrics| metrics.strategy_id.as_str())
            .collect();
        for (label, ids) in [
            ("candidates", active.keys().copied().collect()),
            ("pool", pool.clone()),
        ] {
            let rows: Vec<_> = ids.iter().filter_map(|id| active.get(id)).collect();
            let terms: usize = rows.iter().map(|names| names.len()).sum();
            let uses = |names: &&&Vec<&str>| {
                replaced
                    .as_deref()
                    .is_some_and(|planted| names.contains(&planted))
            };
            println!(
                "{label}: {} strategies, planted column active in {}, by chance {:.1}",
                rows.len(),
                rows.iter().filter(uses).count(),
                terms as f64 / result.effective_feature_names.len().max(1) as f64
            );
        }
        std::fs::write(
            out_dir.join(format!("{tag}-pool.json")),
            serde_json::to_vec(&serde_json::json!({
                "planted": replaced,
                "ga_seed": settings.models.search_runtime.seed,
                "search_config": result.search_config_hash,
                "over_error_ranking": config.runtime_overrides.prefilter_over_error_ranking,
                "costs_sha256": source_sha,
                "vocabulary": result.effective_feature_names,
                "pool": pool.iter().map(|id| (*id, active.get(id))).collect::<Vec<_>>(),
                "exported": result.portfolio.iter().map(|gene| gene.strategy_id.as_str()).collect::<Vec<_>>(),
            }))?,
        )?;
        let show = |label: &str, genes: &[neoethos_search::genetic::Gene]| -> Result<()> {
            for (rank, gene) in genes.iter().take(5).enumerate() {
                let uses = replaced_index.is_some_and(|index| gene.indices.contains(&index));
                let mut value = serde_json::to_value(gene)?;
                if let Some(map) = value.as_object_mut() {
                    map.remove("indices");
                    map.remove("weights");
                }
                println!("{label}[{rank}] uses_replaced={uses} {value}");
            }
            Ok(())
        };
        show("portfolio", &result.portfolio)?;
        show("candidate", &result.candidates)?;
        println!("oos_written={}", oos_path.exists());
        let dump = |genes: &[neoethos_search::genetic::Gene]| -> Result<Vec<serde_json::Value>> {
            genes
                .iter()
                .map(|gene| {
                    let mut value = serde_json::to_value(gene)?;
                    if let Some(map) = value.as_object_mut() {
                        let names: Vec<String> = gene
                            .indices
                            .iter()
                            .map(|&index| {
                                result
                                    .effective_feature_names
                                    .get(index)
                                    .cloned()
                                    .unwrap_or_else(|| format!("#{index}"))
                            })
                            .collect();
                        map.insert("names".to_string(), serde_json::to_value(names)?);
                    }
                    Ok(value)
                })
                .collect()
        };
        std::fs::write(
            out_dir.join(format!("{tag}-genes.json")),
            serde_json::to_vec(&serde_json::json!({
                "replaced": replaced,
                "effective_features": result.effective_feature_names,
                "candidates": dump(&result.candidates)?,
                "portfolio": dump(&result.portfolio)?,
            }))?,
        )?;
        Ok(())
    };

    let mut digests = String::new();
    for (run, planted) in controls.iter().enumerate() {
        let replaced = replace_column(&mut features, base_frame.ohlcv(), planted, horizon, &fit)?;
        // `row_window` deep-clones an in-memory parent on every call. Turning
        // the frame into one full-range view first makes later windows cheap.
        let view = features.row_window(0, features.n_samples())?;
        if run == 0 {
            let columns = column_digests(&view, fit.end)?;
            std::fs::write(out_dir.join("stage1-columns.txt"), columns)?;
            if env("COLUMNS_ONLY", "0") == "1" {
                println!("COLUMNS_ONLY=1: stopped before the search");
                return Ok(());
            }
        }
        if let Some(name) = &replaced {
            let index = view
                .names
                .iter()
                .position(|n| n == name)
                .context("planted")?;
            let digest = column_digests(&view.select_columns(&[index])?, fit.end)?;
            digests += &format!("{} {digest}", planted.tag);
            std::fs::write(out_dir.join("planted.txt"), &digests)?;
        }
        search(&view, &replaced, planted)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_term_without_weight_is_not_a_use() {
        let names = ["a", "b", "c"].map(String::from);
        let gene = neoethos_search::genetic::Gene {
            indices: vec![2, 0, 1, 0],
            weights: vec![-0.5, 0.4, 1.0, -0.4],
            ..Default::default()
        };
        assert_eq!(active_terms(&gene, &names), ["b", "c"]);
    }

    #[test]
    fn a_second_run_cannot_write_into_the_folder_of_the_first() {
        let root = tempfile::tempdir().expect("tempdir");
        let out = root.path().join("runs/first");
        claim_out_dir(&out).expect("a new folder");
        std::fs::write(out.join("inputs.json"), "first").expect("write");
        assert!(claim_out_dir(&out).is_err());
        let kept = std::fs::read_to_string(out.join("inputs.json")).expect("read");
        assert_eq!(kept, "first");
    }

    #[test]
    fn a_receipt_tells_a_mirrored_run_from_a_copy() {
        let bars = |n: usize| Ohlcv {
            timestamp: Some((0..n as i64).map(|i| i * 3_600_000).collect()),
            open: (0..n).map(|i| 1.1 + i as f64 * 0.001).collect(),
            high: (0..n).map(|i| 1.102 + i as f64 * 0.001).collect(),
            low: (0..n).map(|i| 1.099 + i as f64 * 0.001).collect(),
            close: (0..n).map(|i| 1.101 + i as f64 * 0.001).collect(),
            volume: Some(vec![5.0; n]),
        };
        let (original, cut, pivot) = (bars(10), 6 * 3_600_000, 1.106);
        let mut mirrored = original.clone();
        mirror_from(&mut mirrored, cut, pivot);
        let (a, b) = (
            bars_receipt(&original, cut, pivot),
            bars_receipt(&mirrored, cut, pivot),
        );
        assert_eq!((&a["closed"], &a["later"]), (&6.into(), &4.into()));
        assert_eq!(a["closed_sha256"], b["closed_sha256"]);
        assert_ne!(a["later_sha256"], b["later_sha256"]);
        assert_eq!(a["later_mirrored_sha256"], b["later_sha256"]);
        let mut touched = original.clone();
        touched.low[5] -= 1e-9;
        assert_ne!(
            a["closed_sha256"],
            bars_receipt(&touched, cut, pivot)["closed_sha256"]
        );
    }

    #[test]
    fn pins_need_a_digest_for_every_entry() {
        let sha = "a".repeat(64);
        let pins = parse_pins(&format!("H1={sha}, H4={sha}")).expect("pins");
        assert_eq!(pins["H4"], sha);
        for bad in ["", "H1", "H1=abc", &format!("H1={sha},H4")] {
            assert!(parse_pins(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn stage1_rows_floor_the_length_and_follow_the_search() {
        let times: Vec<i64> = (0..4_800).map(|row| row * 3_600_000).collect();
        let mut settings = neoethos_core::Settings::default();
        settings.models.discovery_runtime.funnel_stage1_pct = 0.25;
        assert_eq!(stage1_rows(&settings, "H1", &times).expect("rows"), 0..960);
        settings.models.prop_search_max_rows = 1_201;
        assert_eq!(
            stage1_rows(&settings, "H1", &times).expect("rows"),
            2_639..2_939
        );
    }

    #[test]
    fn every_seed_gives_one_noise_to_all_modes() {
        let controls = ranking_controls("0-19", "oracle", 0.1).expect("controls");
        assert_eq!(controls.len(), 61);
        let tags: std::collections::BTreeSet<&str> =
            controls.iter().map(|c| c.tag.as_str()).collect();
        assert_eq!(tags.len(), 61);
        assert!(tags.contains("noisy-0.05-s19") && tags.contains("random-0-s0"));
        let seeds = |mode: &str, rho: f64| -> Vec<u64> {
            let chosen = controls.iter().filter(|c| c.mode == mode && c.rho == rho);
            chosen.map(|c| c.seed).collect()
        };
        assert_eq!(seeds("noisy", 0.1), (0..20).collect::<Vec<_>>());
        assert_eq!(seeds("random", 0.0), seeds("noisy", 0.05));
        for bad in ["", "3", "5-2", "a-b"] {
            assert!(ranking_controls(bad, "oracle", 0.1).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_planted_signal_does_not_know_what_comes_after_its_window() {
        let z: Vec<Option<f64>> = (0..200)
            .map(|row| (row >= 14).then(|| ((row * 37) % 101) as f64 / 25.0 - 2.0))
            .collect();
        let mut wild = z.clone();
        for v in wild.iter_mut().skip(96).flatten() {
            *v *= 50.0;
        }
        let (fit, horizon) = (0..100, 4);
        let plant = |z: &[Option<f64>]| standardize(z, horizon, &fit, &[0, 100, 160]).expect("z");
        let (calm, later_wild) = (plant(&z), plant(&wild));
        // Rows 96 to 99 look past the window, rows 156 to 159 past the search.
        assert_eq!(calm[..96], later_wild[..96]);
        for row in [13, 96, 99, 156, 159] {
            assert_eq!(calm[row], None, "row {row}");
        }
        for row in [14, 95, 100, 155, 160] {
            assert!(calm[row].is_some(), "row {row}");
        }
        let inside: Vec<f64> = calm[..96].iter().flatten().copied().collect();
        let mean = inside.iter().sum::<f64>() / inside.len() as f64;
        let square = inside.iter().map(|v| v * v).sum::<f64>() / inside.len() as f64;
        assert!(mean.abs() < 1e-12 && (square - 1.0).abs() < 1e-12);
        assert!(standardize(&z, 90, &(0..100), &[]).is_err());
    }

    #[test]
    fn widening_changes_the_later_ranges_a_mirror_keeps() {
        let bars = b"t,o,h,l,c,v\n1,1.0,1.25,0.75,1.0,5\n2,1.0,1.5,1.0,1.25,5\n";
        let range = |bars: &Ohlcv, row: usize| bars.high[row] - bars.low[row];
        let original = read_csv(bars, 0).expect("bars");
        let (mut mirrored, mut widened) = (original.clone(), original.clone());
        mirror_from(&mut mirrored, 2, 1.0);
        widen_from(&mut widened, 2);
        assert_eq!(range(&mirrored, 1), range(&original, 1));
        assert_eq!(range(&widened, 1), 2.0 * range(&original, 1));
        assert_eq!(widened.high[0], original.high[0]);
    }

    #[test]
    fn mirror_keeps_earlier_bars_and_a_valid_range_later() {
        let bars = b"t,o,h,l,c,v\n1,1.0,1.2,0.9,1.1,5\n2,1.1,1.5,1.0,1.4,5\n";
        let original = read_csv(bars, 0).expect("bars");
        let mut mirrored = original.clone();
        mirror_from(&mut mirrored, 2, 1.1);
        assert_eq!(mirrored.close[0], original.close[0]);
        assert!((mirrored.high[1] - 1.2).abs() < 1e-12);
        assert!((mirrored.low[1] - 0.7).abs() < 1e-12);
        assert!((mirrored.close[1] - 0.8).abs() < 1e-12);
    }
}
