/* Top-down London setup on M1 bid bars (EURUSD, GBPUSD 2012-2024):
 * Asia range -> London sweep -> (market structure shift) -> fair value gap on
 * M3/M5 -> limit entry, stop behind the sweep, target 2R, one trade a day.
 * Higher timeframe filters: M30/H1 structure and an H1 gap as point of interest.
 * First version (kept for its own, slightly different rules).
 * gcc -O3 -march=native -o mtf_v1 mtf_v1.c -lm */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { E3, E5, H30, H60, NTF };
static const int TFM[NTF] = {3, 5, 30, 60};
static const char *BIAS[] = {"no filter", "H1 structure", "H1+M30 structure", "H1 gap touched", "H1 struct+gap"};
#include "mtf_common.h"

static Stat S[2][2][5][2][2][2][2]; /* pair, tf, bias, conf, entry, stop, period */

/* did the sweep extreme reach a still-open H1 gap of the last three days? */
static int h1_gap_touched(int upto, int dir, double ext) {
    const Bar *b = B[H60];
    double worst = dir > 0 ? 1e18 : -1e18; /* lowest / highest close after the gap */
    for (int j = upto; j > upto - 72 && j >= 2; j--) {
        if (fvg(b, j, dir, 2 * PIP)) {
            double far = dir > 0 ? b[j - 2].h : b[j - 2].l, near = dir > 0 ? b[j].l : b[j].h;
            int open = dir > 0 ? worst >= far : worst <= far;
            int hit = dir > 0 ? (ext <= near && ext >= far - 5 * PIP) : (ext >= near && ext <= far + 5 * PIP);
            if (open && hit) return 1;
        }
        if (dir > 0 ? b[j].c < worst : b[j].c > worst) worst = b[j].c;
    }
    return 0;
}

/* returns 1 if the setup produced a filled trade */
static int attempt(int pair, int s, int e, int tf, int bias, int conf, int entry, int stop, int dir, int sweep) {
    const Bar *b = B[tf];
    int gapbar;
    double ext;
    int done = sweep_gap(s, tf, conf, PIP, dir, sweep, &gapbar, &ext);
    if (done < 0 || m[b[done].i0].lm >= 660) return 0;
    if (bias >= 3 && !h1_gap_touched(IDX[H60][b[done].i1] - 1, dir, ext)) return 0;

    double edge = dir > 0 ? b[gapbar].l : b[gapbar].h;
    double other = dir > 0 ? b[gapbar - 2].h : b[gapbar - 2].l;
    double lim = entry ? (edge + other) / 2 : edge;
    double slp = stop ? FIXSL : (dir > 0 ? lim - ext : ext - lim) / PIP + 1.0, tpp = 2 * slp;
    if (!stop && (slp < 5 || slp > SLMAX)) return 0;

    int f = -1;
    for (int t = b[done].i1 + 1; t < e && m[t].lm < 720; t++) {
        if (dir > 0 ? m[t].l <= lim - SPR : m[t].h >= lim) { f = t; break; }
        if (dir > 0 ? m[t].h >= lim + tpp * PIP : m[t].l <= lim - tpp * PIP) break; /* left without us */
    }
    if (f < 0) return 0;

    double sl = dir > 0 ? lim - slp * PIP : lim + slp * PIP - SPR;
    double tp = dir > 0 ? lim + tpp * PIP : lim - tpp * PIP - SPR;
    double pnl = 0;
    int res = 2, last = f;
    for (int u = f; u < e && m[u].lm < 960; u++) {
        last = u;
        if (dir > 0 ? m[u].l <= sl : m[u].h >= sl) { pnl = -slp; res = 0; break; }
        if (u > f && (dir > 0 ? m[u].h >= tp : m[u].l <= tp)) { pnl = tpp; res = 1; break; }
    }
    if (res == 2) pnl = (dir > 0 ? m[last].c - lim : lim - (m[last].c + SPR)) / PIP;
    pnl -= COMM;

    record(&S[pair][tf][bias][conf][entry][stop][m[s].year >= 2019], pnl, slp, res);
    return 1;
}

static void day(int pair, int s, int e) {
    int sw[2];
    if (!asia_sweeps(s, e, sw)) return;
    for (int tf = 0; tf < 2; tf++)
        for (int bias = 0; bias < 5; bias++)
            for (int conf = 0; conf < 2; conf++)
                for (int entry = 0; entry < 2; entry++)
                    for (int stop = 0; stop < 2; stop++) {
                        int order[2] = {0, 1};
                        if (sw[1] >= 0 && (sw[0] < 0 || sw[1] < sw[0])) { order[0] = 1; order[1] = 0; }
                        for (int q = 0; q < 2; q++) {
                            int side = order[q], dir = side == 0 ? 1 : -1;
                            if (sw[side] < 0) continue;
                            if (bias == 0 && q > 0) break; /* only the first side swept */
                            if (bias == 0 && sw[0] == sw[1]) break;
                            int h1 = ST[H60][IDX[H60][sw[side]] - 1], m30 = ST[H30][IDX[H30][sw[side]] - 1];
                            if ((bias == 1 || bias == 4) && h1 != dir) continue;
                            if (bias == 2 && (h1 != dir || m30 != dir)) continue;
                            if (attempt(pair, s, e, tf, bias, conf, entry, stop, dir, sw[side])) break;
                        }
                    }
}

typedef struct { int pair, tf, bias, conf, entry, stop; Stat a, b; } Row;

static void label(const Row *w) {
    printf("%s M%d %-16s %-7s %-5s %-5s", w->pair ? "GBPUSD" : "EURUSD", TFM[w->tf], BIAS[w->bias],
           w->conf ? "MSS+gap" : "gap", w->entry ? "50%" : "edge", w->stop ? "fixed" : "swing");
}

static void line(const char *name, Stat a, Stat b) {
    printf("  %-18s 2012-18: n=%6d win %4.1f%% %+6.3fR  | 2019-24: n=%6d win %4.1f%% %+6.3fR\n", name, a.n,
           a.n ? 100.0 * a.wins / a.n : 0, a.n ? a.r / a.n : 0, b.n, b.n ? 100.0 * b.wins / b.n : 0,
           b.n ? b.r / b.n : 0);
}

static void add(Stat *x, const Stat *y) {
    x->n += y->n;
    x->wins += y->wins;
    x->tps += y->tps;
    x->sum += y->sum;
    x->r += y->r;
    x->rsq += y->rsq;
}

int main(void) {
    run_pairs();
    static Row rows[400];
    int nr = 0, both = 0, big = 0;
    for (int p = 0; p < 2; p++)
        for (int tf = 0; tf < 2; tf++)
            for (int bias = 0; bias < 5; bias++)
                for (int conf = 0; conf < 2; conf++)
                    for (int entry = 0; entry < 2; entry++)
                        for (int stop = 0; stop < 2; stop++) {
                            Row *w = &rows[nr++];
                            *w = (Row){p, tf, bias, conf, entry, stop, S[p][tf][bias][conf][entry][stop][0],
                                       S[p][tf][bias][conf][entry][stop][1]};
                            if (w->a.n >= 100) {
                                big++;
                                both += w->a.r > 0 && w->b.r > 0;
                            }
                        }
    printf("variants %d, with 100+ trades 2012-18: %d, of those positive after costs in both periods: %d\n", nr,
           big, both);
    static const char *FNAME[5] = {"pair", "entry timeframe", "higher-TF filter", "confirmation", "entry price"};
    for (int fac = 0; fac < 6; fac++) {
        int levels = fac == 2 ? 5 : 2;
        printf("\n%s\n", fac < 5 ? FNAME[fac] : "stop");
        for (int lv = 0; lv < levels; lv++) {
            Stat a = {0}, b = {0};
            for (int i = 0; i < nr; i++) {
                Row *w = &rows[i];
                int v = fac == 0 ? w->pair : fac == 1 ? w->tf : fac == 2 ? w->bias : fac == 3 ? w->conf
                        : fac == 4 ? w->entry : w->stop;
                if (v != lv) continue;
                add(&a, &w->a);
                add(&b, &w->b);
            }
            const char *nm = fac == 0 ? (lv ? "GBPUSD" : "EURUSD")
                             : fac == 1 ? (lv ? "M5" : "M3")
                             : fac == 2 ? BIAS[lv]
                             : fac == 3 ? (lv ? "shift + gap" : "gap only")
                             : fac == 4 ? (lv ? "middle of gap" : "edge of gap")
                                        : (lv ? "fixed 10/20 (12/24)" : "behind the sweep");
            line(nm, a, b);
        }
    }
    printf("\nbest 10 by 2012-18 (100+ trades) and what they did in 2019-24\n");
    static int used[400];
    for (int q = 0; q < 10; q++) {
        int best = -1;
        for (int i = 0; i < nr; i++)
            if (!used[i] && rows[i].a.n >= 100 &&
                (best < 0 || rows[i].a.r / rows[i].a.n > rows[best].a.r / rows[best].a.n))
                best = i;
        used[best] = 1;
        Row *w = &rows[best];
        label(w);
        double tb = w->b.n > 1 ? w->b.r / w->b.n / sqrt((w->b.rsq / w->b.n - pow(w->b.r / w->b.n, 2)) / w->b.n) : 0;
        printf(" | %3d win %4.1f%% %+6.3fR | %3d win %4.1f%% %+6.3fR t %+4.1f | /week %.1f\n", w->a.n,
               100.0 * w->a.wins / w->a.n, w->a.r / w->a.n, w->b.n, w->b.n ? 100.0 * w->b.wins / w->b.n : 0,
               w->b.n ? w->b.r / w->b.n : 0, tb, (w->a.n + w->b.n) / (13 * 52.0));
    }
    double wa = 0, wb = 0;
    for (int i = 0; i < nr; i++) {
        if (rows[i].a.n >= 100 && 100.0 * rows[i].a.wins / rows[i].a.n > wa) wa = 100.0 * rows[i].a.wins / rows[i].a.n;
        if (rows[i].b.n >= 100 && 100.0 * rows[i].b.wins / rows[i].b.n > wb) wb = 100.0 * rows[i].b.wins / rows[i].b.n;
    }
    printf("\nhighest win rate of any variant with 100+ trades: 2012-18 %.1f%%, 2019-24 %.1f%%\n", wa, wb);
    return 0;
}
