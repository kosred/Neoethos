//! Invented SMA parity test for both signs of rule 19703. No market input.
//! From repository root, pinned source at 1652d1f2da63622eff610b05e7a57a2a408f0f73:
//! sed -n '285,323p' vendor/vector-ta-0.2.9-patched/src/indicators/moving_averages/sma.rs > ./pinned.rs
//! sha256sum ./pinned.rs  # 2eb96b24f91e93d80876e499ab4299d1abc428f11c003dfb92ba8c851f18896f
//! PINNED="$PWD/pinned.rs" rustc --edition=2021 -O scripts/research/hist85/sma_check.rs -o ./sma_check
//! ./sma_check
//! Only the reviewed numerical kernel called by the batch path.
//! Warmup, segmentation and rule membership below are independent adapters.
include!(env!("PINNED"));

const WINDOWS: [usize; 4] = [5, 15, 30, 60];
type Sign = Option<i8>;
fn sign(x: f64, eps: f64) -> Sign {
    x.is_finite().then(|| {
        if x.abs() <= eps {
            0
        } else if x > 0. {
            1
        } else {
            -1
        }
    })
}
fn member(s: [Sign; 4], outside: i8) -> bool {
    outside != 0 && s[0] == Some(-outside) && s[2] == Some(-outside)
}

fn last(input: &[f64], w: usize) -> f64 {
    if input.len() < w {
        return f64::NAN;
    }
    let mut out = vec![f64::NAN; input.len()];
    // SAFETY: finite initialized input, 0 < w <= len, disjoint equal-length output.
    unsafe { sma_scalar(input, w, 0, &mut out) };
    assert!(out[w - 1..].iter().all(|v| v.is_finite()));
    out[input.len() - 1]
}

// Every period gets an exact tie and the nearest possible non-tie in each direction.
// Moving the last close is a separate, larger perturbation.
fn tie_checks() {
    for w in WINDOWS {
        for base in 109900..110100_i64 {
            for offset in [-1, 0, 1] {
                for step in [-1, 0, 1] {
                    let mut ticks = vec![base as f64; 2 * w];
                    ticks[w] += offset as f64;
                    ticks[2 * w - 1] += step as f64;
                    let want = Some(((w as i64 - 1) * step - offset).signum() as i8);
                    let price: Vec<_> = ticks.iter().map(|x| x / 100000.).collect();
                    assert_eq!(sign(ticks[2 * w - 1] - last(&ticks, w), 0.), want);
                    assert_eq!(sign(price[2 * w - 1] - last(&price, w), 1e-9), want);
                }
            }
        }
    }
}

fn main() {
    tie_checks();
    let mut total = 0;
    let mut members = [0; 2];
    let mut extra = [0; 4];
    let mut flips = [0; 4];
    let mut membership_flips = 0;
    let mut ties = [0; 4];
    // t=90. Unknown minutes represented explicitly. The final two bars are sentinels.
    const END: usize = 88;
    for base in 109900..110100_i64 {
        for side in [-1_i8, 1] {
            for gap in [
                None,
                Some(28),
                Some(29),
                Some(59),
                Some(74),
                Some(84),
                Some(88),
            ] {
                for step in [-1_i64, 0, 1] {
                    // A fixed complete night range [base-20,base-10] or its mirror.
                    let mut x = [Some(base); 91];
                    x[89] = Some(base + 100);
                    x[90] = Some(base - 100);
                    for i in 0..END - 4 {
                        x[i] = Some(base + i64::from(side) * (1 + (i % 5) as i64));
                    }
                    x[END - 4] = Some(base - i64::from(side));
                    x[END - 3] = Some(base + i64::from(side));
                    x[END] = Some(base + step);
                    if let Some(i) = gap {
                        x[i] = None;
                    }
                    let observed = &x[..=END];
                    let bars: Vec<_> = observed.iter().flatten().map(|&v| v as f64).collect();
                    let run: Vec<_> = observed
                        .rsplit(Option::is_none)
                        .next()
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap() as f64)
                        .collect();
                    let decimal: Vec<_> = run.iter().map(|v| v / 100000.).collect();
                    let mut exact = [None; 4];
                    let mut raw = [None; 4];
                    let mut ticks = [None; 4];
                    for (j, w) in WINDOWS.into_iter().enumerate() {
                        let window = &observed[observed.len() - w..];
                        exact[j] = window
                            .iter()
                            .copied()
                            .sum::<Option<i64>>()
                            .map(|sum| ((base + step) * w as i64 - sum).signum() as i8);
                        let close = (base + step) as f64;
                        let delta = close / 100000. - last(&decimal, w);
                        ticks[j] = sign(close - last(&run, w), 0.);
                        raw[j] = sign(delta, 0.);
                        assert_eq!(ticks[j], exact[j]);
                        assert_eq!(sign(delta, 1e-9), exact[j]);
                        if exact[j] == Some(0) {
                            ties[j] += 1;
                        }
                        if raw[j] != exact[j] {
                            assert_eq!(exact[j], Some(0));
                            flips[j] += 1;
                        }
                        if x[END].is_some() {
                            let compressed = sign(close - last(&bars, w), 0.);
                            if exact[j].is_none() {
                                assert!(compressed.is_some());
                                extra[j] += 1;
                            } else {
                                assert_eq!(compressed, exact[j]);
                            }
                        }
                    }
                    if gap.is_none() {
                        assert_eq!(exact[0], Some(step as i8));
                    }
                    assert_eq!(member(exact, side), member(ticks, side));
                    if member(exact, side) {
                        members[(side > 0) as usize] += 1;
                    }
                    if member(raw, side) != member(exact, side) {
                        membership_flips += 1;
                    }
                    total += 1;
                }
            }
        }
    }
    println!("cases={total} members(-/+)={members:?} ties={ties:?}");
    println!("decimal flips={flips:?} membership changes={membership_flips}");
    println!("extra valid compressed bars={extra:?}");
    assert_eq!(members, [600, 600]);
    assert_eq!(membership_flips, 105);
    assert_eq!(extra, [1200, 2400, 3600, 4800]);
}
