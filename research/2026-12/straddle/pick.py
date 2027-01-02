import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
pairs = {}
for r in rows:
    pairs.setdefault((r["mode"], int(r["hours"]), int(r["win_bars"]), r["x"], r["tp"], r["sl"]), {})[r["period"]] = r
ok = {k: v for k, v in pairs.items() if int(v["2012-2019"]["n"]) > 500}
best = sorted(ok, key=lambda k: -float(ok[k]["2012-2019"]["mean_pips"]))[:10]
print(f"{len(ok)} rules tried; the 10 best on 2012-19, then what they did on 2019-24:")
for k in best:
    a, b = ok[k]["2012-2019"], ok[k]["2019-2024"]
    print(f"  {k[0]:6s} hour {k[1]:2d} W={k[2]//12}h X={k[3]:>2} TP={k[4]:>2} SL={k[5]:>2} | "
          f"2012-19 {float(a['mean_pips']):+.2f}p win {a['winpct']}% t={a['t']} | 2019-24 {float(b['mean_pips']):+.2f}p win {b['winpct']}% t={b['t']}")
both = sum(float(v["2012-2019"]["mean_pips"]) > 0 and float(v["2019-2024"]["mean_pips"]) > 0 for v in ok.values())
a_pos = sum(float(v["2012-2019"]["mean_pips"]) > 0 for v in ok.values())
b_pos = sum(float(v["2019-2024"]["mean_pips"]) > 0 for v in ok.values())
print(f"positive 2012-19: {a_pos}, positive 2019-24: {b_pos}, positive in both: {both}")
