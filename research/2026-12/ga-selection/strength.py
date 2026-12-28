"""python3 strength.py name=log ...   one row per run of strength.sh: how often the pool uses the planted column, against chance"""
import re
import sys

print("run,pool,uses,chance,times_chance,passed_luck_test,months,bar,exported")
for name, log in (a.split("=", 1) for a in sys.argv[1:]):
    text = re.sub(r"\x1b\[[0-9;]*m", "", open(log).read())
    pool, uses, chance = re.search(r"^pool: (\d+) strategies, planted column active in (\d+), by chance ([\d.]+)", text, re.M).groups()
    luck = next(x for x in text.splitlines() if "luck test" in x and "before=" in x)
    value = lambda key: re.search(rf"\b{key}=(\S+)", luck).group(1)
    exported = re.search(r"^portfolio=(\d+)", text, re.M).group(1)
    print(name, pool, uses, chance, f"{int(uses) / float(chance):.1f}", value("after"), value("months"), f"{float(value('luck_sharpe_per_month')):.3f}", exported, sep=",")
