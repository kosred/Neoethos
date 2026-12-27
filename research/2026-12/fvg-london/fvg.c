/* London-open FVG rules against the Asian range, EURUSD M5 bid bars 2012-2024.
 * Input lines: day year london_minute o h l c  (from prep.py)
 * gcc -O3 -march=native -o fvg fvg.c -lm
 * ./fvg        ranked summary of 112 variants; also writes trades.txt for filters.py
 * ./fvg table  full table of the 48 variants with the 10/20, 12/24 and swing exits */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "m5_atr.h"
typedef struct { double o, h, l, c; int first, last, lm; } Bar15;

#define SPR (0.35 * PIP)
#define COMM 0.65          /* pips, round trip */
#define ASIA_END 420       /* 07:00 London */
#define ENTRY_END 660      /* 11:00 London */
#define FLAT 960           /* 16:00 London */

static const char *RULE[] = {"reverse-after-sweep", "follow-sweep", "with-asia", "against-asia"};
static const char *EXITS[] = {"10/20", "12/24", "behind-swing",
                              "1xATR-M15", "1.5xATR-M15", "1xATR-H1", "0.15xADR"};
#define NX 7
static float *ATR15, *ATR60, *ADR; /* pips, from completed bars only */

typedef struct { int n, wins, tps; double sum, sq, flip, d, dsq; } Stat;
static Stat S[4][2][2][NX][2]; /* rule, tf, entry, exit, period */

/* Bid-bar simulation. Returns net pips. */
static double run(const Bar *b, int k, int end, int dir, double bid, int limit, double slp,
                  double tpp, int *tp_hit) {
    double e = dir > 0 ? bid + SPR : bid;
    double sl = dir > 0 ? e - slp * PIP : e + slp * PIP - SPR;
    double tp = dir > 0 ? e + tpp * PIP : e - tpp * PIP - SPR;
    int last = k;
    *tp_hit = 0;
    for (int m = k; m < end && b[m].lm < FLAT; m++) {
        last = m;
        if (dir > 0 ? b[m].l <= sl : b[m].h >= sl) return -slp - COMM;
        if (limit && m == k) continue; /* fill bar: only the stop can be trusted */
        if (dir > 0 ? b[m].h >= tp : b[m].l <= tp) { *tp_hit = 1; return tpp - COMM; }
    }
    double pnl = dir > 0 ? b[last].c - e : e - (b[last].c + SPR);
    return pnl / PIP - COMM;
}

static FILE *DUMP;
static double PDH, PDL, PDC, EMA, AR[20], ADRD;
static int NAR;

static int cmpd(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return a < b ? -1 : a > b;
}

static void day_trades(const Bar *b, int s, int end) {
    int year = b[s].year, per = year >= 2019;
    double ah = -1e9, al = 1e9, ao = 0, ac = 0;
    int na = 0, w = -1;
    for (int i = s; i < end; i++) {
        if (b[i].lm >= ASIA_END) { w = i; break; }
        if (!na) ao = b[i].o;
        ac = b[i].c;
        if (b[i].h > ah) ah = b[i].h;
        if (b[i].l < al) al = b[i].l;
        na++;
    }
    if (w < 0 || na < 96) return;

    int sweep = -1, side = 0;
    for (int i = w; i < end && b[i].lm < ENTRY_END; i++) {
        int up = b[i].h > ah + PIP, dn = b[i].l < al - PIP;
        if (up && dn) break;
        if (up || dn) { sweep = i; side = up ? 1 : -1; break; }
    }

    static Bar15 q[128];
    int nq = 0, key = -100000;
    for (int i = s; i < end && b[i].lm < FLAT; i++) {
        int kq = (b[i].lm + 1440) / 15;
        if (kq != key) {
            if (nq >= 128) break;
            key = kq;
            q[nq++] = (Bar15){b[i].o, b[i].h, b[i].l, b[i].c, i, i, b[i].lm};
        } else {
            Bar15 *x = &q[nq - 1];
            if (b[i].h > x->h) x->h = b[i].h;
            if (b[i].l < x->l) x->l = b[i].l;
            x->c = b[i].c;
            x->last = i;
        }
    }

    for (int rule = 0; rule < 4; rule++) {
        int dir, start;
        if (rule < 2) {
            if (sweep < 0) continue;
            dir = rule == 0 ? -side : side;
            start = sweep;
        } else {
            if (ac == ao) continue;
            dir = (ac > ao ? 1 : -1) * (rule == 2 ? 1 : -1);
            start = w;
        }
        for (int tf = 0; tf < 2; tf++) {
            /* first fair value gap in the trade direction */
            int done = -1;          /* last M5 bar of the third candle */
            double edge = 0, first_ext = 0;
            if (tf == 0) {
                for (int i = start + 1; i < end && b[i].lm < ENTRY_END; i++) {
                    if (i - 2 < s || b[i].lm - b[i - 2].lm != 10) continue;
                    double gap = dir > 0 ? b[i].l - b[i - 2].h : b[i - 2].l - b[i].h;
                    int body = dir > 0 ? b[i - 1].c > b[i - 1].o : b[i - 1].c < b[i - 1].o;
                    if (gap >= PIP - 1e-9 && body) {
                        done = i;
                        edge = dir > 0 ? b[i].l : b[i].h;
                        first_ext = dir > 0 ? b[i - 2].l : b[i - 2].h;
                        break;
                    }
                }
            } else {
                for (int j = 2; j < nq && q[j].lm < ENTRY_END; j++) {
                    if (q[j - 1].last < start || q[j].lm - q[j - 2].lm != 30) continue;
                    double gap = dir > 0 ? q[j].l - q[j - 2].h : q[j - 2].l - q[j].h;
                    int body = dir > 0 ? q[j - 1].c > q[j - 1].o : q[j - 1].c < q[j - 1].o;
                    if (gap >= PIP - 1e-9 && body) {
                        done = q[j].last;
                        edge = dir > 0 ? q[j].l : q[j].h;
                        first_ext = dir > 0 ? q[j - 2].l : q[j - 2].h;
                        break;
                    }
                }
            }
            if (done < 0) continue;

            for (int entry = 0; entry < 2; entry++) {
                int k = -1;
                double bid = 0;
                if (entry == 0) {
                    if (done + 1 < end && b[done + 1].lm < ENTRY_END) { k = done + 1; bid = b[k].o; }
                } else {
                    for (int m = done + 1; m < end && m <= done + 12 && b[m].lm < ENTRY_END + 60; m++) {
                        if (dir > 0 ? b[m].l <= edge - SPR : b[m].h >= edge) {
                            k = m;
                            bid = dir > 0 ? edge - SPR : edge;
                            break;
                        }
                    }
                }
                if (k < 0) continue;
                double e = dir > 0 ? bid + SPR : bid;

                for (int ex = 0; ex < NX; ex++) {
                    double slp = ex == 0 ? 10 : 12, tpp = 2 * slp;
                    if (ex == 2) {
                        double ext = first_ext;
                        if (rule == 0) {
                            for (int m = start; m < (entry ? k + 1 : k); m++) {
                                if (dir > 0 && b[m].l < ext) ext = b[m].l;
                                if (dir < 0 && b[m].h > ext) ext = b[m].h;
                            }
                        }
                        slp = (dir > 0 ? e - ext : ext - e) / PIP + 1.0;
                        if (slp < 5 || slp > 15) continue;
                        tpp = 2 * slp;
                    } else if (ex > 2) {
                        slp = ex == 3   ? ATR15[k]
                              : ex == 4 ? 1.5 * ATR15[k]
                              : ex == 5 ? ATR60[k]
                                        : 0.15 * ADR[k];
                        if (slp <= 0) continue;
                        slp = slp < 5 ? 5 : slp > 30 ? 30 : slp;
                        tpp = 2 * slp;
                    }
                    int tp, tpf;
                    double r = run(b, k, end, dir, bid, entry, slp, tpp, &tp);
                    if (DUMP && NAR >= 20 && EMA > 0) {
                        double med[20], hh = -1e9, ll = 1e9;
                        memcpy(med, AR, sizeof med);
                        qsort(med, 20, sizeof *med, cmpd);
                        for (int m = s; m < k; m++) {
                            if (b[m].h > hh) hh = b[m].h;
                            if (b[m].l < ll) ll = b[m].l;
                        }
                        int flags = (ah - al < (med[9] + med[10]) / 2)        /* quiet Asia */
                                    | (dir * (PDC - EMA) > 0) << 1             /* with daily trend */
                                    | ((dir > 0 ? ll < PDL : hh > PDH)) << 2   /* took yesterday's extreme */
                                    | (fabs(ac - ao) >= 0.15 * ADRD) << 3;     /* Asia moved a lot */
                        fprintf(DUMP, "%d %d %d %d %d %d %d %.3f\n", rule, tf, entry, ex, b[s].year,
                                (b[s].day - 1) % 7, flags, r);
                    }
                    double f = run(b, k, end, -dir, bid, entry, slp, tpp, &tpf);
                    Stat *t = &S[rule][tf][entry][ex][per];
                    t->n++;
                    t->wins += r > 0;
                    t->tps += tp;
                    t->sum += r;
                    t->sq += r * r;
                    t->flip += f;
                    t->d += (r - f) / 2;
                    t->dsq += (r - f) * (r - f) / 4;
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    int cap = 1100000, n = 0;
    Bar *b = malloc(cap * sizeof *b);
    FILE *f = fopen("m5.txt", "r");
    while (n < cap && fscanf(f, "%d %d %d %lf %lf %lf %lf", &b[n].day, &b[n].year, &b[n].lm,
                             &b[n].o, &b[n].h, &b[n].l, &b[n].c) == 7)
        n++;
    fclose(f);
    ATR15 = calloc(n, sizeof *ATR15);
    ATR60 = calloc(n, sizeof *ATR60);
    ADR = calloc(n, sizeof *ADR);
    wilder(b, n, 15, ATR15);
    wilder(b, n, 60, ATR60);
    {
        double ring[14] = {0};
        int filled = 0;
        for (int s = 0, e; s < n; s = e) {
            double hi = b[s].h, lo = b[s].l;
            for (e = s; e < n && b[e].day == b[s].day; e++) {
                if (b[e].h > hi) hi = b[e].h;
                if (b[e].l < lo) lo = b[e].l;
            }
            double sum = 0;
            for (int i = 0; i < 14; i++) sum += ring[i];
            for (int i = s; i < e; i++) ADR[i] = filled >= 14 ? sum / 14 / PIP : 0;
            ring[filled++ % 14] = hi - lo;
        }
    }
    int days = 0;
    DUMP = fopen("trades.txt", "w");
    for (int s = 0, e; s < n; s = e) {
        for (e = s + 1; e < n && b[e].day == b[s].day; e++) {}
        day_trades(b, s, e);
        {
            double hi = -1e9, lo = 1e9, ah = -1e9, al = 1e9;
            int na = 0;
            for (int i = s; i < e; i++) {
                if (b[i].h > hi) hi = b[i].h;
                if (b[i].l < lo) lo = b[i].l;
                if (b[i].lm < ASIA_END) {
                    if (b[i].h > ah) ah = b[i].h;
                    if (b[i].l < al) al = b[i].l;
                    na++;
                }
            }
            if (na >= 96) AR[NAR++ % 20] = ah - al;
            ADRD = ADRD > 0 ? ADRD + (hi - lo - ADRD) / 14 : hi - lo;
            PDH = hi;
            PDL = lo;
            PDC = b[e - 1].c;
            EMA = EMA > 0 ? EMA + (PDC - EMA) * 2.0 / 21 : PDC;
        }
        days++;
    }
    printf("bars %d days %d\n", n, days);
    if (argc > 1 && strcmp(argv[1], "table") == 0) {
        int both = 0, total = 0;
        printf("rule tf entry exit | 2012-18: n win%% tp%% net t flip | 2019-24: n win%% tp%% net t flip\n");
        for (int rule = 0; rule < 4; rule++)
            for (int tf = 0; tf < 2; tf++)
                for (int entry = 0; entry < 2; entry++)
                    for (int ex = 0; ex < 3; ex++) {
                        printf("%-19s M%-2d %-6s %-12s", RULE[rule], tf ? 15 : 5,
                               entry ? "limit" : "market", EXITS[ex]);
                        double m[2] = {0, 0};
                        for (int p = 0; p < 2; p++) {
                            Stat *t = &S[rule][tf][entry][ex][p];
                            double mean = t->n ? t->sum / t->n : 0;
                            double var = t->n > 1 ? (t->sq - t->n * mean * mean) / (t->n - 1) : 0;
                            double tv = var > 0 ? mean / sqrt(var / t->n) : 0;
                            printf(" | %4d %4.1f %4.1f %+5.2f %+5.2f %+5.2f", t->n,
                                   t->n ? 100.0 * t->wins / t->n : 0, t->n ? 100.0 * t->tps / t->n : 0,
                                   mean, tv, t->n ? t->flip / t->n : 0);
                            m[p] = mean;
                        }
                        printf("\n");
                        total++;
                        both += m[0] > 0 && m[1] > 0;
                    }
        printf("positive in both periods: %d of %d\n", both, total);
        return 0;
    }
    typedef struct { int rule, tf, entry, ex; double m[2], t[2], wr[2], edge, et; int n[2]; } Row;
    static Row rows[4 * 2 * 2 * NX];
    int nr = 0, both = 0;
    for (int rule = 0; rule < 4; rule++)
        for (int tf = 0; tf < 2; tf++)
            for (int entry = 0; entry < 2; entry++)
                for (int ex = 0; ex < NX; ex++) {
                    Row *w = &rows[nr++];
                    *w = (Row){.rule = rule, .tf = tf, .entry = entry, .ex = ex};
                    double dsum = 0, dsq = 0;
                    int dn = 0;
                    for (int p = 0; p < 2; p++) {
                        Stat *t = &S[rule][tf][entry][ex][p];
                        double mean = t->n ? t->sum / t->n : 0;
                        double var = t->n > 1 ? (t->sq - t->n * mean * mean) / (t->n - 1) : 0;
                        w->n[p] = t->n;
                        w->m[p] = mean;
                        w->t[p] = var > 0 ? mean / sqrt(var / t->n) : 0;
                        w->wr[p] = t->n ? 100.0 * t->wins / t->n : 0;
                        dsum += t->d;
                        dsq += t->dsq;
                        dn += t->n;
                    }
                    w->edge = dsum / dn;
                    w->et = w->edge / sqrt((dsq / dn - w->edge * w->edge) / dn);
                    both += w->m[0] > 0 && w->m[1] > 0;
                }
    printf("variants %d, positive after costs in both periods: %d\n", nr, both);
    printf("\naverage net pips per trade by rule (all variants)\n");
    for (int rule = 0; rule < 4; rule++) {
        double a[2] = {0, 0}, e = 0;
        int c = 0, pos = 0;
        for (int i = 0; i < nr; i++)
            if (rows[i].rule == rule) {
                a[0] += rows[i].m[0];
                a[1] += rows[i].m[1];
                e += rows[i].edge;
                pos += rows[i].m[0] > 0 && rows[i].m[1] > 0;
                c++;
            }
        printf("%-19s 2012-18 %+5.2f  2019-24 %+5.2f  direction edge %+5.2f  both>0: %d/%d\n",
               RULE[rule], a[0] / c, a[1] / c, e / c, pos, c);
    }
    printf("\nbest 10 chosen on 2012-18 -> their 2019-24\n");
    static int used[4 * 2 * 2 * NX];
    for (int q = 0; q < 10; q++) {
        int best = -1;
        for (int i = 0; i < nr; i++)
            if (!used[i] && rows[i].n[0] > 200 && (best < 0 || rows[i].m[0] > rows[best].m[0])) best = i;
        used[best] = 1;
        Row *w = &rows[best];
        printf("%-19s M%-2d %-6s %-12s | 2012-18 n=%4d win %4.1f%% net %+5.2f t %+4.1f | 2019-24 n=%4d win %4.1f%% net %+5.2f t %+4.1f | edge %+5.2f t %+4.1f\n",
               RULE[w->rule], w->tf ? 15 : 5, w->entry ? "limit" : "market", EXITS[w->ex], w->n[0],
               w->wr[0], w->m[0], w->t[0], w->n[1], w->wr[1], w->m[1], w->t[1], w->edge, w->et);
    }
    return 0;
}
