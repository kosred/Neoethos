"""Turn generation zero into one gene per feature column (research diagnostic).

This edits `search_engine.rs` in the working tree so that the single-signal
screening result in STATE.md can be replayed. Never commit the edited file:

    python3 scripts/research/apply_screen_diagnostic.py
    cargo build --release -p neoethos-search --example positive_control
    git checkout -- crates/neoethos-search/src/genetic/search_engine.rs

Run the built example with `DIAG_SCREEN=all` (8 exits) or `DIAG_SCREEN=rr15`
(the 4 exits with TP/SL >= 1.5), `POP=5120 GENS=1`, `MODE=marker`,
`TARGET=fp_`, `BASE=H1 HIGHER=H4,D1`, and a `CONFIG_FILE` whose `risk:` section
sets `risky_max_risk_per_trade: 0.02`.
"""

from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "crates/neoethos-search/src/genetic/search_engine.rs"
MARK = "TEMPORARY DIAGNOSTIC, never committed"
BLOCK = """
    // TEMPORARY DIAGNOSTIC, never committed: every column alone as generation 0.
    if let Ok(grid) = std::env::var("DIAG_SCREEN") {
        let exits: &[(f64, f64)] = if grid == "rr15" {
            &[(10.0, 20.0), (15.0, 30.0), (20.0, 50.0), (30.0, 60.0)]
        } else {
            &[(10.0, 20.0), (15.0, 15.0), (15.0, 30.0), (20.0, 20.0), (20.0, 50.0), (25.0, 25.0), (30.0, 60.0), (40.0, 40.0)]
        };
        let template = genes[0].clone();
        let mut screened = Vec::new();
        for index in 0..feature_names.len() {
            for weight in [1.0, -1.0] {
                for &(sl, tp) in exits {
                    let mut gene = template.clone();
                    gene.indices = vec![index];
                    gene.weights = vec![weight];
                    gene.long_threshold = 0.5;
                    gene.short_threshold = -0.5;
                    gene.use_ob = false;
                    gene.use_fvg = false;
                    gene.use_liq_sweep = false;
                    gene.mtf_confirmation = false;
                    gene.use_premium_discount = false;
                    gene.use_inducement = false;
                    gene.use_bos = false;
                    gene.use_choch = false;
                    gene.use_eqh = false;
                    gene.use_eql = false;
                    gene.use_displacement = false;
                    gene.sl_pips = sl;
                    gene.tp_pips = tp;
                    gene.stop_vol_mult = 0.0;
                    gene.strategy_id = format!("screen_{index}_{weight}_{sl}_{tp}");
                    screened.push(gene);
                }
            }
        }
        genes = screened;
    }"""


def main() -> None:
    lines = PATH.read_text(encoding="utf-8").split("\n")
    if any(MARK in line for line in lines):
        raise SystemExit("already applied")
    # Generation zero is the first collect of deduplicated candidates.
    start = next(i for i, line in enumerate(lines) if "unique_candidate_or_retry(" in line)
    end = next(i for i in range(start, len(lines)) if lines[i].strip() == ".collect();") + 1
    lines[end:end] = BLOCK.split("\n")
    PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"applied to {PATH}")


if __name__ == "__main__":
    main()
