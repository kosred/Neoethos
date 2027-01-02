/* Does a "wrong" ATR make the stop get hit more often? Random-time entries,
 * long and short at the same instant (so direction cannot matter), stop =
 * k x volatility, target = 2 x stop. EURUSD M5 bid bars 2012-2024 (m5.txt).
 * gcc -O3 -march=native -o atr atr.c -lm */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "m5_atr.h"

#define MAXH 576 /* two trading days of M5 bars */

static Bar *B;
static int N;
static float *ATR15, *ATR60, *TOD, *NEXT2H; /* pips */

/* Usual M15 range of this time of day (previous 20 days), averaged over the
 * next two hours; and the range that actually came. */
static void time_of_day(void) {
    static double ring[200][20];
    static int fill[200];
    static int slot_of[1100000];
    static float rng15[1100000];
    int start[1024], nq;
    for (int s = 0, e; s < N; s = e) {
        for (e = s + 1; e < N && B[e].day == B[s].day; e++) {}
        nq = 0;
        int key = -1;
        double hi = 0, lo = 0;
        for (int i = s; i < e; i++) {
            int k = (B[i].lm + 1440) / 15;
            if (k != key) {
                if (key >= 0) rng15[start[nq - 1]] = (hi - lo) / PIP;
                key = k;
                start[nq++] = i;
                hi = B[i].h;
                lo = B[i].l;
            } else {
                if (B[i].h > hi) hi = B[i].h;
                if (B[i].l < lo) lo = B[i].l;
            }
            slot_of[i] = ((B[i].lm % 1440 + 1440) % 1440) / 15; /* London time of day */
        }
        rng15[start[nq - 1]] = (hi - lo) / PIP;
        for (int q = 0; q < nq; q++) {
            double usual = 0, real = 0;
            int nu = 0, nr = 0;
            for (int d = 0; d < 8 && q + d < nq; d++) {
                int sl = slot_of[start[q + d]];
                if (sl < 200 && fill[sl] >= 20) {
                    double sum = 0;
                    for (int j = 0; j < 20; j++) sum += ring[sl][j];
                    usual += sum / 20;
                    nu++;
                }
                real += rng15[start[q + d]];
                nr++;
            }
            int last = q + 1 < nq ? start[q + 1] : e;
            for (int i = start[q]; i < last; i++) {
                TOD[i] = nu ? usual / nu : 0;
                NEXT2H[i] = nr ? real / nr : 0;
            }
        }
        for (int q = 0; q < nq; q++) {
            int sl = slot_of[start[q]];
            if (sl < 200) ring[sl][fill[sl]++ % 20] = rng15[start[q]];
        }
    }
}

static double FIXED_TP; /* argv[1]: fixed target in pips; default 2 x stop */

/* 0 stop, 1 target, 2 neither */
static int trade(int i, int dir, double slp, double spr, double *pips, int *bars, int *amb) {
    double e = dir > 0 ? B[i].o + spr : B[i].o, tpp = FIXED_TP > 0 ? FIXED_TP : 2 * slp;
    double sl = dir > 0 ? e - slp * PIP : e + slp * PIP - spr;
    double tp = dir > 0 ? e + tpp * PIP : e - tpp * PIP - spr;
    int m;
    for (m = i; m < N && m < i + MAXH; m++) {
        int hs = dir > 0 ? B[m].l <= sl : B[m].h >= sl;
        int ht = dir > 0 ? B[m].h >= tp : B[m].l <= tp;
        if (hs || ht) {
            *bars = m - i + 1;
            *amb = hs && ht;
            *pips = hs ? -slp : tpp;
            return hs ? 0 : 1;
        }
    }
    m--;
    *bars = m - i + 1;
    *amb = 0;
    *pips = (dir > 0 ? B[m].c - e : e - (B[m].c + spr)) / PIP;
    return 2;
}

static int cmpf(const void *a, const void *b) {
    return (*(const float *)a > *(const float *)b) - (*(const float *)a < *(const float *)b);
}

int main(int argc, char **argv) {
    FIXED_TP = argc > 1 ? atof(argv[1]) : 0;
    int cap = 1100000;
    B = malloc(cap * sizeof *B);
    FILE *f = fopen("m5.txt", "r");
    while (N < cap && fscanf(f, "%d %d %d %lf %lf %lf %lf", &B[N].day, &B[N].year, &B[N].lm,
                             &B[N].o, &B[N].h, &B[N].l, &B[N].c) == 7)
        N++;
    fclose(f);
    ATR15 = calloc(N, sizeof(float));
    ATR60 = calloc(N, sizeof(float));
    TOD = calloc(N, sizeof(float));
    NEXT2H = calloc(N, sizeof(float));
    wilder(B, N, 15, ATR15);
    wilder(B, N, 60, ATR60);
    time_of_day();

    /* per day at 07:00 London: the estimates against what London then did */
    FILE *o = fopen("open.txt", "w");
    for (int s = 0, e; s < N; s = e) {
        for (e = s + 1; e < N && B[e].day == B[s].day; e++) {}
        int at = -1;
        double sum = 0, hi = 0, lo = 0;
        int n = 0, key = -1;
        for (int i = s; i < e; i++) {
            if (B[i].lm < 420) continue;
            if (at < 0) at = i;
            if (B[i].lm >= 660) break;
            int k = (B[i].lm + 1440) / 15;
            if (k != key) {
                if (key >= 0) { sum += (hi - lo) / PIP; n++; }
                key = k;
                hi = B[i].h;
                lo = B[i].l;
            } else {
                if (B[i].h > hi) hi = B[i].h;
                if (B[i].l < lo) lo = B[i].l;
            }
        }
        if (key >= 0) { sum += (hi - lo) / PIP; n++; }
        if (at >= 0 && n >= 14 && ATR15[at] > 0 && TOD[at] > 0)
            fprintf(o, "%d %.3f %.3f %.3f %.3f\n", B[at].year, ATR15[at], ATR60[at], TOD[at], sum / n);
    }
    fclose(o);

    static const double K[] = {0.75, 1, 1.5, 2, 3};
    for (int cost = 0; cost < 2; cost++) {
        double spr = cost ? 0.35 * PIP : 0, comm = cost ? 0.65 : 0;
        printf("\n== %s ==\n", cost ? "with spread 0.35 + commission 0.65" : "no costs");
        printf("basis   k   n      stop%%  target%% neither%% | stop share of resolved | same-bar%% | median stop pips | median bars | net pips | net R\n");
        for (int basis = 0; basis < 2; basis++)
            for (int ki = 0; ki < 5; ki++) {
                long n = 0, ns = 0, nt = 0, nn = 0, na = 0;
                double net = 0, netr = 0;
                static int hist_b[MAXH + 1], hist_s[2000];
                for (int j = 0; j <= MAXH; j++) hist_b[j] = 0;
                for (int j = 0; j < 2000; j++) hist_s[j] = 0;
                for (int i = 0; i < N; i++) {
                    if (B[i].lm < 420 || B[i].lm > 900 || B[i].lm % 30) continue;
                    double v = basis ? TOD[i] : ATR15[i];
                    if (v <= 0 || ATR15[i] <= 0) continue;
                    double slp = K[ki] * v;
                    if (slp < 2) slp = 2;
                    for (int dir = -1; dir <= 1; dir += 2) {
                        double pips;
                        int bars, amb;
                        int r = trade(i, dir, slp, spr, &pips, &bars, &amb);
                        n++;
                        ns += r == 0;
                        nt += r == 1;
                        nn += r == 2;
                        na += amb;
                        net += pips - comm;
                        netr += (pips - comm) / slp;
                        hist_b[bars]++;
                        int sp = (int)(slp * 10);
                        hist_s[sp < 1999 ? sp : 1999]++;
                    }
                }
                long acc = 0;
                int mb = 0, ms = 0;
                for (mb = 0; mb <= MAXH && (acc += hist_b[mb]) < n / 2; mb++) {}
                for (acc = 0, ms = 0; ms < 2000 && (acc += hist_s[ms]) < n / 2; ms++) {}
                printf("%-7s %4.2f %6ld  %5.1f  %5.1f  %5.1f | %5.1f | %4.1f | %5.1f | %3d | %+5.2f | %+5.3f\n",
                       basis ? "time" : "ATR15", K[ki], n, 100.0 * ns / n, 100.0 * nt / n,
                       100.0 * nn / n, 100.0 * ns / (ns + nt), 100.0 * na / n, ms / 10.0, mb,
                       net / n, netr / n);
            }
    }

    /* ATR was "wrong": what came in the next two hours against ATR, k = 1.5 */
    static float ratio[1100000];
    int m = 0;
    for (int i = 0; i < N; i++)
        if (B[i].lm >= 420 && B[i].lm <= 900 && B[i].lm % 30 == 0 && ATR15[i] > 0)
            ratio[m++] = NEXT2H[i] / ATR15[i];
    qsort(ratio, m, sizeof *ratio, cmpf);
    float cut[4] = {ratio[m / 5], ratio[2 * m / 5], ratio[3 * m / 5], ratio[4 * m / 5]};
    printf("\nby how far off ATR was (actual next-2h range / ATR), stop = 1.5 x ATR, with costs\n");
    printf("group              ratio     stop%%  target%% neither%% | stop share of resolved | net R\n");
    for (int g = 0; g < 5; g++) {
        long n = 0, ns = 0, nt = 0;
        double netr = 0, rsum = 0;
        for (int i = 0; i < N; i++) {
            if (B[i].lm < 420 || B[i].lm > 900 || B[i].lm % 30 || ATR15[i] <= 0) continue;
            double r = NEXT2H[i] / ATR15[i];
            int q = r < cut[0] ? 0 : r < cut[1] ? 1 : r < cut[2] ? 2 : r < cut[3] ? 3 : 4;
            if (q != g) continue;
            double slp = 1.5 * ATR15[i];
            for (int dir = -1; dir <= 1; dir += 2) {
                double pips;
                int bars, amb;
                int res = trade(i, dir, slp, 0.35 * PIP, &pips, &bars, &amb);
                n++;
                ns += res == 0;
                nt += res == 1;
                netr += (pips - 0.65) / slp;
                rsum += r;
            }
        }
        printf("%-18s %5.2f     %5.1f  %5.1f  %5.1f | %5.1f | %+5.3f\n",
               g == 0 ? "ATR far too big" : g == 4 ? "ATR far too small" : g == 2 ? "about right" : "",
               rsum / n, 100.0 * ns / n, 100.0 * nt / n, 100.0 * (n - ns - nt) / n,
               100.0 * ns / (ns + nt), netr / n);
    }
    return 0;
}
