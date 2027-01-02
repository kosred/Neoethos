// twin <candles.csv> <out dir> <id[:output,output...]> ... : every output of each indicator on these candles, plain f64 files. Same source, linked once against the original library, once against ours.
use std::{env, fs, io::Write, panic};
use vector_ta::indicators::dispatch::{compute_cpu, IndicatorComputeRequest, IndicatorDataRef, IndicatorSeries, ParamKV, ParamValue};
use vector_ta::indicators::registry::{get_indicator, IndicatorParamKind};
use vector_ta::utilities::{data_loader::Candles, enums::Kernel};

fn main() {
    let a: Vec<String> = env::args().collect();
    let text = fs::read_to_string(&a[1]).unwrap();
    let mut c: Vec<Vec<f64>> = vec![vec![]; 6];
    for line in text.lines().skip(1) {
        for (k, x) in line.split(',').enumerate() {
            c[k].push(x.parse().unwrap());
        }
    }
    let ts: Vec<i64> = c[0].iter().map(|x| *x as i64).collect();
    let candles = Candles::new(ts, c[1].clone(), c[2].clone(), c[3].clone(), c[4].clone(), c[5].clone());
    panic::set_hook(Box::new(|_| {}));
    for spec in &a[3..] {
        let (id, given) = spec.split_once(':').unwrap_or((spec.as_str(), ""));
        let info = get_indicator(id);
        let outputs: Vec<Option<&str>> = if !given.is_empty() {
            given.split(',').map(Some).collect()
        } else {
            match info {
                Some(i) if i.outputs.len() > 1 => i.outputs.iter().map(|o| Some(o.id)).collect(),
                _ => vec![None],
            }
        };
        let window = info.and_then(|i| {
            ["period", "length", "window", "lookback", "len"].iter().find_map(|k| i.params.iter().find(|p| p.key == *k && matches!(p.kind, IndicatorParamKind::Int)).map(|p| p.key))
        });
        let mut settings = vec![None];
        if let Some(key) = window {
            settings.extend([21i64, 50].iter().map(|p| Some((key, *p))));
        }
        for setting in settings {
            let params: Vec<ParamKV> = setting.iter().map(|(k, p)| ParamKV { key: k, value: ParamValue::Int(*p) }).collect();
            for o in &outputs {
                for (kname, kernel) in [("scalar", Kernel::Scalar), ("auto", Kernel::Auto)] {
                    let name = format!("{}/{}~{}~{}~{}", a[2], id, o.unwrap_or("-"), setting.map_or("default".into(), |s| s.1.to_string()), kname);
                    let run = panic::catch_unwind(panic::AssertUnwindSafe(|| {
                        compute_cpu(IndicatorComputeRequest { indicator_id: id, output_id: *o, data: IndicatorDataRef::Candles { candles: &candles, source: None }, params: &params, kernel })
                    }));
                    match run {
                        Err(_) => fs::write(format!("{name}.err"), "panic").unwrap(),
                        Ok(Err(e)) => fs::write(format!("{name}.err"), e.to_string()).unwrap(),
                        Ok(Ok(r)) => {
                            let v: Vec<f64> = match r.series {
                                IndicatorSeries::F64(v) => v,
                                IndicatorSeries::I32(v) => v.into_iter().map(|x| x as f64).collect(),
                                IndicatorSeries::Bool(v) => v.into_iter().map(|x| x as u8 as f64).collect(),
                            };
                            let mut f = fs::File::create(format!("{name}.f64")).unwrap();
                            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                            f.write_all(&bytes).unwrap();
                        }
                    }
                }
            }
        }
    }
}
