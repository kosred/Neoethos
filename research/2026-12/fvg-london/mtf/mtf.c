/* Top-down London setup on M1 bid bars (EURUSD, GBPUSD 2012-2024):
 * Asia range -> London sweep -> (market structure shift) -> fair value gap on
 * M3/M5 -> limit entry, stop behind the sweep, target 2R, one trade a day.
 * Higher timeframe filters: M30/H1 structure and an H1 gap as point of interest.
 * Final version: M15/M30/H1 gaps, gap sizes, market entry, partial exit at 1R.
 * gcc -O3 -march=native -o mtf mtf.c -lm */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { E3, E5, H30, H60, H15, NTF };
static const int TFM[NTF] = {3, 5, 30, 60, 15};
static const char *BIAS[] = {"no filter", "H1 structure", "H1+M30 structure", "M15/30/H1 gap", "H1 struct + gap"};
static const double GAPS[4] = {0.5, 1.0, 1.5, 2.5};
static const char *ENTRY[3] = {"market", "edge", "50%"};
#include "mtf_common.h"

static Stat S[2][2][5][2][4][3][2][2]; /* pair, tf, bias, conf, gap, entry, stop, period */

/* did the sweep extreme reach a still-open M15, M30 or H1 gap of the last three days? */
static int htf_gap_touched(int m1, int dir, double ext) {
    static const int TFS[3] = {H15, H30, H60}, BACK[3] = {288, 144, 72};
    for (int q = 0; q < 3; q++) {
        const Bar *b = B[TFS[q]];
        int upto = IDX[TFS[q]][m1] - 1;
        double worst = dir > 0 ? 1e18 : -1e18;
        for (int j = upto; j > upto - BACK[q] && j >= 2; j--) {
            if (fvg(b, j, dir, 1.5 * PIP)) {
                double far = dir > 0 ? b[j - 2].h : b[j - 2].l, near = dir > 0 ? b[j].l : b[j].h;
                int open = dir > 0 ? worst >= far : worst <= far;
                int hit = dir > 0 ? (ext <= near && ext >= far - 5 * PIP) : (ext >= near && ext <= far + 5 * PIP);
                if (open && hit) return 1;
            }
            if (dir > 0 ? b[j].c < worst : b[j].c > worst) worst = b[j].c;
        }
    }
    return 0;
}

/* returns 1 if the setup produced a filled trade */
static int attempt(int pair, int s, int e, int tf, int bias, int conf, int gk, int entry, int stop, int dir, int sweep) {
    double gmin = GAPS[gk] * PIP;
    const Bar *b = B[tf];
    int gapbar;
    double ext;
    int done = sweep_gap(s, tf, conf, gmin, dir, sweep, &gapbar, &ext);
    if (done < 0 || m[b[done].i0].lm >= 660) return 0;
    if (bias >= 3 && !htf_gap_touched(b[done].i1, dir, ext)) return 0;

    double lim, slp, tpp;
    int f = -1;
    if (entry == 0) { /* market at the next minute */
        f = b[done].i1 + 1;
        if (f >= e || m[f].lm >= 720) return 0;
        lim = dir > 0 ? m[f].o + SPR : m[f].o;
        slp = stop ? FIXSL : (dir > 0 ? lim - ext : ext - lim) / PIP + 1.0;
        tpp = 2 * slp;
        if (!stop && (slp < 5 || slp > SLMAX)) return 0;
    } else {
        double edge = dir > 0 ? b[gapbar].l : b[gapbar].h;
        double other = dir > 0 ? b[gapbar - 2].h : b[gapbar - 2].l;
        lim = entry == 2 ? (edge + other) / 2 : edge;
        slp = stop ? FIXSL : (dir > 0 ? lim - ext : ext - lim) / PIP + 1.0;
        tpp = 2 * slp;
        if (!stop && (slp < 5 || slp > SLMAX)) return 0;
        for (int t = b[done].i1 + 1; t < e && m[t].lm < 720; t++) {
            if (dir > 0 ? m[t].l <= lim - SPR : m[t].h >= lim) { f = t; break; }
            if (dir > 0 ? m[t].h >= lim + tpp * PIP : m[t].l <= lim - tpp * PIP) break; /* left without us */
        }
        if (f < 0) return 0;
    }

    double sl = dir > 0 ? lim - slp * PIP : lim + slp * PIP - SPR;
    double tp = dir > 0 ? lim + tpp * PIP : lim - tpp * PIP - SPR;
    double pnl = 0;
    int res = 2, last = f;
    for (int u = f; u < e && m[u].lm < 960; u++) {
        last = u;
        if (dir > 0 ? m[u].l <= sl : m[u].h >= sl) { pnl = -slp; res = 0; break; }
        if ((u > f || entry == 0) && (dir > 0 ? m[u].h >= tp : m[u].l <= tp)) { pnl = tpp; res = 1; break; }
    }
    if (res == 2) pnl = (dir > 0 ? m[last].c - lim : lim - (m[last].c + SPR)) / PIP;
    pnl -= COMM;

    /* half off at +1R, stop to entry, rest to 2R */
    double one = dir > 0 ? lim + slp * PIP : lim - slp * PIP - SPR;
    double be = dir > 0 ? lim : lim - SPR, mg = 0;
    int got = 0, u, lm_u = f;
    for (u = f; u < e && m[u].lm < 960; u++) {
        lm_u = u;
        if (!got) {
            if (dir > 0 ? m[u].l <= sl : m[u].h >= sl) { mg = -slp; break; }
            if ((u > f || entry == 0) && (dir > 0 ? m[u].h >= one : m[u].l <= one)) got = 1;
        } else {
            if (dir > 0 ? m[u].l <= be : m[u].h >= be) { mg = 0.5 * slp; break; }
            if (dir > 0 ? m[u].h >= tp : m[u].l <= tp) { mg = 0.5 * slp + 0.5 * tpp; break; }
        }
    }
    if (u >= e || m[u].lm >= 960) {
        double x = (dir > 0 ? m[lm_u].c - lim : lim - (m[lm_u].c + SPR)) / PIP;
        mg = got ? 0.5 * slp + 0.5 * x : x;
    }
    mg -= COMM;

    Stat *st = &S[pair][tf][bias][conf][gk][entry][stop][m[s].year >= 2019];
    int fast = m[last].lm - m[f].lm <= 20;
    st->tp20 += res == 1 && fast;
    st->sl20 += res == 0 && fast;
    st->one += got;
    st->mgr += mg / slp;
    record(st, pnl, slp, res);
    return 1;
}

static void day(int pair, int s, int e) {
    int sw[2];
    if (!asia_sweeps(s, e, sw)) return;
    for (int tf = 0; tf < 2; tf++)
        for (int bias = 0; bias < 5; bias++)
            for (int conf = 0; conf < 2; conf++)
                for (int gk = 0; gk < 4; gk++)
                    for (int entry = 0; entry < 3; entry++)
                        for (int stop = 0; stop < 2; stop++) {
                            int order[2] = {0, 1};
                            if (sw[1] >= 0 && (sw[0] < 0 || sw[1] < sw[0])) { order[0] = 1; order[1] = 0; }
                            for (int q = 0; q < 2; q++) {
                                int side = order[q], dir = side == 0 ? 1 : -1;
                                if (sw[side] < 0) continue;
                                if (bias == 0 && (q > 0 || sw[0] == sw[1])) break;
                                int h1 = ST[H60][IDX[H60][sw[side]] - 1], m30 = ST[H30][IDX[H30][sw[side]] - 1];
                                if ((bias == 1 || bias == 4) && h1 != dir) continue;
                                if (bias == 2 && (h1 != dir || m30 != dir)) continue;
                                if (attempt(pair, s, e, tf, bias, conf, gk, entry, stop, dir, sw[side])) break;
                            }
                        }
}

typedef struct { int k[7]; Stat a, b; } Row; /* pair tf bias conf gap entry stop */

static void add(Stat *x, const Stat *y) {
    x->n += y->n;
    x->wins += y->wins;
    x->tps += y->tps;
    x->one += y->one;
    x->mgr += y->mgr;
    x->tp20 += y->tp20;
    x->sl20 += y->sl20;
    x->sum += y->sum;
    x->r += y->r;
    x->rsq += y->rsq;
}

static double mr(Stat s) { return s.n ? s.r / s.n : 0; }
static double wr(Stat s) { return s.n ? 100.0 * s.wins / s.n : 0; }

int main(void) {
    run_pairs();
    static Row rows[2 * 2 * 5 * 2 * 4 * 3 * 2];
    int nr = 0, both = 0, big = 0;
    static const int DIM[7] = {2, 2, 5, 2, 4, 3, 2};
    for (int i = 0; i < 960; i++) {
        Row *w = &rows[nr++];
        int v = i;
        for (int d = 6; d >= 0; d--) { w->k[d] = v % DIM[d]; v /= DIM[d]; }
        int *k = w->k;
        w->a = S[k[0]][k[1]][k[2]][k[3]][k[4]][k[5]][k[6]][0];
        w->b = S[k[0]][k[1]][k[2]][k[3]][k[4]][k[5]][k[6]][1];
        if (w->a.n >= 100) {
            big++;
            both += mr(w->a) > 0 && mr(w->b) > 0;
        }
    }
    printf("variants %d, with 100+ trades in 2012-18: %d, positive after costs in both periods: %d\n", nr, big, both);
    static const char *FN[7] = {"pair", "entry timeframe", "higher-timeframe filter", "confirmation",
                                "smallest gap (pips)", "entry", "stop"};
    for (int d = 0; d < 7; d++) {
        printf("\n%s\n", FN[d]);
        for (int lv = 0; lv < DIM[d]; lv++) {
            Stat a = {0}, b = {0};
            for (int i = 0; i < nr; i++)
                if (rows[i].k[d] == lv) { add(&a, &rows[i].a); add(&b, &rows[i].b); }
            char nm[32];
            if (d == 0) snprintf(nm, 32, "%s", lv ? "GBPUSD" : "EURUSD");
            else if (d == 1) snprintf(nm, 32, "M%d", TFM[lv]);
            else if (d == 2) snprintf(nm, 32, "%s", BIAS[lv]);
            else if (d == 3) snprintf(nm, 32, "%s", lv ? "break + gap" : "gap only");
            else if (d == 4) snprintf(nm, 32, "%.1f", GAPS[lv]);
            else if (d == 5) snprintf(nm, 32, "%s", ENTRY[lv]);
            else snprintf(nm, 32, "%s", lv ? "fixed 10/20 (12/24)" : "behind sweep");
            printf("  %-19s win %4.1f%% %+6.3fR | %4.1f%% %+6.3fR | in 20 min: target %4.1f%% stop %4.1f%%\n", nm,
                   wr(a), mr(a), wr(b), mr(b), 100.0 * (a.tp20 + b.tp20) / (a.n + b.n),
                   100.0 * (a.sl20 + b.sl20) / (a.n + b.n));
        }
    }
    printf("\nbest 10 by 2012-18 and their 2019-24\n");
    static char used[960];
    double sum20 = 0;
    int pos20 = 0;
    for (int q = 0; q < 20; q++) {
        int best = -1;
        for (int i = 0; i < nr; i++)
            if (!used[i] && rows[i].a.n >= 100 && (best < 0 || mr(rows[i].a) > mr(rows[best].a))) best = i;
        used[best] = 1;
        Row *w = &rows[best];
        sum20 += mr(w->b);
        pos20 += mr(w->b) > 0;
        if (q >= 10) continue;
        int *k = w->k;
        double sd = w->b.n > 1 ? sqrt(w->b.rsq / w->b.n - mr(w->b) * mr(w->b)) : 0;
        printf("%s M%d %-16s %-11s gap %.1f %-6s %-5s | %3d %4.1f%% %+6.3fR | %3d %4.1f%% %+6.3fR t %+4.1f\n",
               k[0] ? "GBPUSD" : "EURUSD", TFM[k[1]], BIAS[k[2]], k[3] ? "break+gap" : "gap only", GAPS[k[4]],
               ENTRY[k[5]], k[6] ? "fixed" : "swing", w->a.n, wr(w->a), mr(w->a), w->b.n, wr(w->b), mr(w->b),
               sd > 0 ? mr(w->b) / sd * sqrt(w->b.n) : 0);
    }
    printf("top 20 by 2012-18: average in 2019-24 %+.3fR, %d of 20 positive\n", sum20 / 20, pos20);
    double wa = 0, wb = 0;
    for (int i = 0; i < nr; i++) {
        if (rows[i].a.n >= 100 && wr(rows[i].a) > wa) wa = wr(rows[i].a);
        if (rows[i].b.n >= 100 && wr(rows[i].b) > wb) wb = wr(rows[i].b);
    }
    Stat A = {0}, Bb = {0};
    for (int i = 0; i < nr; i++) { add(&A, &rows[i].a); add(&Bb, &rows[i].b); }
    printf("\nreached +1R before the stop: %.1f%% (2012-18), %.1f%% (2019-24)\n", 100.0 * A.one / A.n, 100.0 * Bb.one / Bb.n);
    printf("half at 1R then break-even: %+.3fR, %+.3fR (plain 2R target: %+.3fR, %+.3fR)\n", A.mgr / A.n, Bb.mgr / Bb.n, mr(A), mr(Bb));
    double o1 = 0, o2 = 0;
    for (int i = 0; i < nr; i++) {
        if (rows[i].a.n >= 100 && 100.0 * rows[i].a.one / rows[i].a.n > o1) o1 = 100.0 * rows[i].a.one / rows[i].a.n;
        if (rows[i].b.n >= 100 && 100.0 * rows[i].b.one / rows[i].b.n > o2) o2 = 100.0 * rows[i].b.one / rows[i].b.n;
    }
    printf("highest share reaching 1R: %.1f%%, %.1f%%\n", o1, o2);
    printf("highest win rate with 100+ trades: 2012-18 %.1f%%, 2019-24 %.1f%%\n", wa, wb);
    return 0;
}
