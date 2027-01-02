import sys; sys.path.insert(0, "/home/claude/work/an")
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("lt", "/home/claude/work/an/lucktest.py")
src = open("/home/claude/work/an/lucktest.py").read().split("run, unseen =")[0]
exec(src)
ids, r = load("control/xp_oracle_luck")
x = r[:, -43:]
sd = x.std(1, ddof=1)
s = np.where(sd > 0, x.mean(1)/np.where(sd > 0, sd, 1), 0)
i = int(np.argmax(s))
q = [x[i][j*11:(j+1)*11] for j in range(4)]
print("best oracle row, mean monthly return by quarter of the unseen span:", [round(float(a.mean()), 3) for a in q])
print("its total return over 43 unseen months: %.1f x initial" % x[i].sum())
