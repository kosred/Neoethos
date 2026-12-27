//! Single-signal screen: every feature column on its own, before the GA mixes
//! them.
//!
//! A random gene combines several columns with several entry conditions, so a
//! column that works alone is almost never tried alone. On a synthetic market
//! with one planted signal the GA never built the one-column strategy, in any
//! of the settings tried. The screen tries it directly: each column, both
//! directions, a few fixed exits. The genes join the first generation, so the
//! GA breeds from them on the same bars, and every one counts as a try in the
//! luck test.

use super::Gene;

/// Stop and target in pips, fixed before the seeds of the acceptance test were
/// run. The target is at least 1.5 times the stop.
pub const SCREEN_EXITS_PIPS: [(f64, f64); 4] =
    [(10.0, 20.0), (15.0, 30.0), (20.0, 50.0), (30.0, 60.0)];

const SCREEN_ID_PREFIX: &str = "screen_";

/// Whether the screen made this gene. The luck test keeps the screen and the
/// GA apart as two families of tries. Offspring get GA ids.
pub fn is_screen_gene(gene: &Gene) -> bool {
    gene.strategy_id.starts_with(SCREEN_ID_PREFIX)
}

/// One gene per column, direction, exit and holding time, in a fixed order.
/// `hold_bars` counts completed bars of the base timeframe; 0 leaves the
/// position to the run's own exit policy.
pub(crate) fn single_signal_genes(columns: usize, hold_bars: &[usize]) -> Vec<Gene> {
    let mut genes = Vec::with_capacity(columns * 2 * SCREEN_EXITS_PIPS.len() * hold_bars.len());
    for column in 0..columns {
        for (side, weight) in [("long", 1.0), ("short", -1.0)] {
            for (sl_pips, tp_pips) in SCREEN_EXITS_PIPS {
                for &bars in hold_bars {
                    genes.push(Gene {
                        indices: vec![column],
                        weights: vec![weight],
                        long_threshold: 0.5,
                        short_threshold: -0.5,
                        sl_pips,
                        tp_pips,
                        hold_override: (bars > 0).then_some(bars),
                        strategy_id: format!(
                            "{SCREEN_ID_PREFIX}{column}_{side}_{sl_pips}_{tp_pips}_h{bars}"
                        ),
                        ..Gene::default()
                    });
                }
            }
        }
    }
    genes
}
