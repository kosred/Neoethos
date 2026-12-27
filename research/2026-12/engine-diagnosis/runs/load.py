import sys, numpy as np, vortex
def load(tf, root="/home/claude/data/x/symbol=EURUSD"):
    t = vortex.open(f"{root}/timeframe={tf}/data.vortex").to_arrow().read_all()
    return t
if __name__ == "__main__":
    for tf in ["M15","H1","D1","M1"]:
        t = load(tf)
        print(tf, t.num_rows, t.schema.names, [str(f.type) for f in t.schema])
        print(t.slice(0,2).to_pylist()); print(t.slice(t.num_rows-2,2).to_pylist())
