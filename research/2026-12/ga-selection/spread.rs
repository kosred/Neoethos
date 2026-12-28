// Pasted into the test module of crates/neoethos-search/src/genetic/search_engine.rs at 137e86f6, run with
// cargo test -p neoethos-search --lib zz_spread -- --ignored --nocapture
fn zz_spread() {
    use super::super::runtime_overrides::GeneticSearchRuntimeOverrides as O;
    use crate::genetic::ParentSelectionPolicy as P;
    use SurvivorSelectionPolicy as S;
    use std::hash::{Hash, Hasher};
    let names: Vec<String> = (0..320).map(|i| format!("feature_{i}")).collect();
    let policy = ExactSearchSizingPolicyV1::new(false, 12).expect("policy");
    let mk = |novelty: f64, s: S, frac: f64, p: P, tsize: Option<usize>, patience: usize, imm: f64| {
        let mut o = O { convergence_patience: 0, novelty_weight: novelty, stagnation_patience: patience, tournament_size_override: tsize, ..O::default() };
        o.selection.survivor = s; o.selection.survivor_fraction = frac; o.selection.parent = p; o.selection.immigrant_ratio = imm; o
    };
    let variants: Vec<(&str, O)> = vec![
        ("today, app config", mk(0.0, S::RankWeighted, 0.1, P::RankWeighted, None, 2, 0.25)),
        ("elitist, patience 10", mk(0.0, S::Elitist, 0.1, P::RankWeighted, None, 10, 0.25)),
        ("elitist, patience 25", mk(0.0, S::Elitist, 0.1, P::RankWeighted, None, 25, 0.25)),
        ("elitist, patience 50", mk(0.0, S::Elitist, 0.1, P::RankWeighted, None, 50, 0.25)),
        ("elitist, patience 100", mk(0.0, S::Elitist, 0.1, P::RankWeighted, None, 100, 0.25)),
        ("elitist, no kick", mk(0.0, S::Elitist, 0.1, P::RankWeighted, None, 100000, 0.25)),
        ("no kick only, not elitist", mk(0.0, S::RankWeighted, 0.1, P::RankWeighted, None, 100000, 0.25)),
        ("elitist, p100, novelty 0.2", mk(0.2, S::Elitist, 0.1, P::RankWeighted, None, 100, 0.25)),
    ];
    const RUNS: u64 = 6;
    for (signal, gens) in [(5.2f64, 200usize), (3.0, 200), (5.2, 1000), (3.0, 1000)] {
    for (label, overrides) in &variants {
        let marks = [gens / 20, gens / 4, gens - 1];
        let one = |run: u64| {
            use rand::{Rng, SeedableRng};
            let mut r = StdRng::seed_from_u64(1000 + run);
            let mut effect: Vec<f64> = (0..320).map(|_| (0..12).map(|_| r.random::<f64>()).sum::<f64>() - 6.0).collect();
            effect[7] = signal;
            let mut generation = 0usize; let mut out = [0.0f64; 3]; let (mut best, mut cols, mut handed) = (f64::MIN, 0usize, 0usize);
            let has = |g: &Gene| g.indices.iter().zip(&g.weights).any(|(i, w)| *i == 7 && *w > 0.0);
            let result = evolve_search_with_overrides(&names, 0.0, 200, gens, 12, None,
                Some(EvaluationConfig { growth_objective: true, ..EvaluationConfig::default() }),
                &policy, overrides.clone(),
                |genes: &[Gene], _: &EvaluationConfig| {
                    if let Some(k) = marks.iter().position(|&m| m == generation) {
                        out[k] = 100.0 * genes.iter().filter(|g| has(g)).count() as f64 / genes.len() as f64;
                    }
                    if generation == gens - 1 { cols = genes.iter().flat_map(|g| g.indices.iter().copied()).collect::<HashSet<usize>>().len(); }
                    generation += 1;
                    Ok(genes.iter().map(|g| {
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        g.indices.hash(&mut h); g.long_threshold.to_bits().hash(&mut h); g.sl_pips.to_bits().hash(&mut h);
                        let u = h.finish();
                        let z = g.indices.iter().zip(&g.weights).map(|(i, w)| w * effect[*i]).sum::<f64>()
                            / g.weights.iter().map(|w| w * w).sum::<f64>().sqrt().max(1e-9)
                            + ((u >> 8) % 2000) as f64 / 1000.0 - 1.0;
                        let trades = if u % 10 == 0 { 0.0 } else { best = best.max(z); 100.0 };
                        let pf = (1.05 + 0.05 * z).max(0.1);
                        [pf - 1.0, 1.0, 0.0, 0.05, 0.5, pf, pf - 1.0, 0.5, trades, 0.5, 0.01]
                    }).collect::<Vec<[f64; 11]>>())
                }, |_, _, _, _, _| {}, || false).expect("run");
            handed += result.genes.iter().filter(|g| has(g)).count();
            (out, best, cols, 100.0 * handed as f64 / result.genes.len() as f64, result.genes.len())
        };
        let all: Vec<_> = std::thread::scope(|scope| {
            let hs: Vec<_> = (0..2).map(|t| { let one = &one; scope.spawn(move || (0..RUNS).filter(|r| r % 2 == t).map(one).collect::<Vec<_>>()) }).collect();
            hs.into_iter().flat_map(|h| h.join().expect("thread")).collect()
        });
        let mean = |f: &dyn Fn(&([f64; 3], f64, usize, f64, usize)) -> f64| all.iter().map(f).sum::<f64>() / all.len() as f64;
        eprintln!("ZZ gens {gens} z={signal} {label:28} share@5%/25%/end {:5.1} {:5.1} {:5.1}  handed over {:4.1}% of {:6.0}  best z {:4.1}  columns alive {:3.0}",
            mean(&|a| a.0[0]), mean(&|a| a.0[1]), mean(&|a| a.0[2]), mean(&|a| a.3), mean(&|a| a.4 as f64), mean(&|a| a.1), mean(&|a| a.2 as f64));
    }}
}
