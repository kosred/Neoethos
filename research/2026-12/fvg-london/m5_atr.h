/* M5 bars from m5.txt and Wilder ATR, shared by atr.c and fvg.c. */
typedef struct { int day, year, lm; double o, h, l, c; } Bar;
#define PIP 0.0001

/* Wilder ATR(14) of tfm-minute bars, in pips, from completed bars only. */
static void wilder(const Bar *B, int N, int tfm, float *out) {
    double atr = 0, hi = 0, lo = 0, pc = 0, c = 0;
    long key = -1;
    int count = 0;
    for (int i = 0; i < N; i++) {
        long k = (long)B[i].day * 1000 + (B[i].lm + 1440) / tfm;
        if (k != key) {
            if (key >= 0) {
                double tr = hi - lo;
                if (pc > 0) {
                    if (fabs(hi - pc) > tr) tr = fabs(hi - pc);
                    if (fabs(lo - pc) > tr) tr = fabs(lo - pc);
                }
                count++;
                atr += (tr - atr) / (count <= 14 ? count : 14);
                pc = c;
            }
            key = k;
            hi = B[i].h;
            lo = B[i].l;
        } else {
            if (B[i].h > hi) hi = B[i].h;
            if (B[i].l < lo) lo = B[i].l;
        }
        c = B[i].c;
        out[i] = count >= 14 ? atr / PIP : 0;
    }
}
