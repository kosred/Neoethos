/* Do indicators with clear roles find an edge?  Fixed before any result was seen.
 *
 * A strategy = direction filter x entry trigger x market filter x exit.
 * Signals at an H4 bar close, entry at that close, one position at a time,
 * stop before target when one bar touches both, flat before the weekend.
 * Periods: train 2012-01..2019-10, unseen 2019-10..2023-11, late 2023-11..2025.
 *
 * usage: roles BARS.csv COST_PIPS PAIR DATASET [SEED]   -> one TSV row per strategy
 * BARS.csv is H4 (all.tsv) or H1 (h1.tsv). With SEED the entries are random
 * (control with the same exits, H4 only).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXN 200000
#define PIP 0.0001
static long long ts[MAXN];
static double o[MAXN], h[MAXN], l[MAXN], c[MAXN];
static int n;

static double ema50[MAXN], ema200[MAXN], atr[MAXN], atrmed[MAXN], rsi[MAXN];
static double adx[MAXN], pdi[MAXN], mdi[MAXN], hist[MAXN], stk[MAXN], std_[MAXN];
static double dclose_prev[MAXN], dema_prev[MAXN];
static int weekend_after[MAXN];

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static void load(const char *path) {
    FILE *f = fopen(path, "r");
    char line[256];
    if (!f) { perror(path); exit(1); }
    if (!fgets(line, sizeof line, f)) exit(1);
    while (n < MAXN && fgets(line, sizeof line, f)) {
        double vol;
        if (sscanf(line, "%lld,%lf,%lf,%lf,%lf,%lf", &ts[n], &o[n], &h[n], &l[n], &c[n], &vol) < 5) continue;
        if (ts[n] >= 1735689600000LL) break; /* 2025 onwards stays sealed: never read it */
        n++;
    }
    fclose(f);
}

static void indicators(void) {
    double e50 = c[0], e200 = c[0], e12 = c[0], e26 = c[0], sig = 0;
    double a = 0, up = 0, dn = 0, pdm = 0, mdm = 0, tr_s = 0, dx_s = 0;
    static double rawk[MAXN];
    static double win[200];
    long long day = ts[0] / 86400000;
    double dema = c[0], last_day_close = c[0], last_day_ema = c[0];
    for (int i = 0; i < n; i++) {
        e50 += 2.0 / 51 * (c[i] - e50);
        e200 += 2.0 / 201 * (c[i] - e200);
        e12 += 2.0 / 13 * (c[i] - e12);
        e26 += 2.0 / 27 * (c[i] - e26);
        sig += 2.0 / 10 * ((e12 - e26) - sig);
        ema50[i] = e50;
        ema200[i] = e200;
        hist[i] = (e12 - e26) - sig;
        if (i > 0) {
            double tr = fmax(h[i] - l[i], fmax(fabs(h[i] - c[i - 1]), fabs(l[i] - c[i - 1])));
            a += (tr - a) / 14;
            double d = c[i] - c[i - 1];
            up += ((d > 0 ? d : 0) - up) / 14;
            dn += ((d < 0 ? -d : 0) - dn) / 14;
            double um = h[i] - h[i - 1], dm = l[i - 1] - l[i];
            tr_s += (tr - tr_s) / 14;
            pdm += (((um > dm && um > 0) ? um : 0) - pdm) / 14;
            mdm += (((dm > um && dm > 0) ? dm : 0) - mdm) / 14;
        }
        atr[i] = a;
        rsi[i] = (up + dn) > 0 ? 100 * up / (up + dn) : 50;
        pdi[i] = tr_s > 0 ? 100 * pdm / tr_s : 0;
        mdi[i] = tr_s > 0 ? 100 * mdm / tr_s : 0;
        double dx = (pdi[i] + mdi[i]) > 0 ? 100 * fabs(pdi[i] - mdi[i]) / (pdi[i] + mdi[i]) : 0;
        dx_s += (dx - dx_s) / 14;
        adx[i] = dx_s;
        double hi = h[i], lo = l[i];
        for (int k = i > 13 ? i - 13 : 0; k < i; k++) { hi = fmax(hi, h[k]); lo = fmin(lo, l[k]); }
        rawk[i] = hi > lo ? 100 * (c[i] - lo) / (hi - lo) : 50;
        stk[i] = i >= 2 ? (rawk[i] + rawk[i - 1] + rawk[i - 2]) / 3 : rawk[i];
        std_[i] = i >= 2 ? (stk[i] + stk[i - 1] + stk[i - 2]) / 3 : stk[i];
        if (i >= 200) {
            memcpy(win, atr + i - 199, sizeof win);
            qsort(win, 200, sizeof *win, cmp);
            atrmed[i] = win[100];
        } else {
            atrmed[i] = a;
        }
        /* daily trend uses completed days only */
        if (ts[i] / 86400000 != day) {
            last_day_close = c[i - 1];
            dema += 2.0 / 51 * (last_day_close - dema);
            last_day_ema = dema;
            day = ts[i] / 86400000;
        }
        dclose_prev[i] = last_day_close;
        dema_prev[i] = last_day_ema;
        weekend_after[i] = (i + 1 >= n) || (ts[i + 1] - ts[i] > 24LL * 3600000);
    }
}

static int direction(int d, int i) {
    switch (d) {
    case 0: return 0; /* no direction filter */
    case 1: return c[i] > ema200[i] ? 1 : -1;
    case 2: return ema50[i] > ema200[i] ? 1 : -1;
    case 3: return dclose_prev[i] > dema_prev[i] ? 1 : -1;
    default: return adx[i] > 20 ? (pdi[i] > mdi[i] ? 1 : -1) : 2; /* 2 = stand aside */
    }
}

static int trigger(int t, int i) {
    if (t == 0) { /* RSI pullback */
        if (rsi[i - 1] < 40 && rsi[i] >= 40) return 1;
        if (rsi[i - 1] > 60 && rsi[i] <= 60) return -1;
    } else if (t == 1) { /* 20-bar breakout */
        double hi = h[i - 1], lo = l[i - 1];
        for (int k = i - 20; k < i; k++) { hi = fmax(hi, h[k]); lo = fmin(lo, l[k]); }
        if (c[i] > hi) return 1;
        if (c[i] < lo) return -1;
    } else if (t == 2) { /* MACD histogram crosses zero */
        if (hist[i - 1] <= 0 && hist[i] > 0) return 1;
        if (hist[i - 1] >= 0 && hist[i] < 0) return -1;
    } else { /* stochastic cross in the extreme */
        if (stk[i - 1] <= std_[i - 1] && stk[i] > std_[i] && std_[i] < 20) return 1;
        if (stk[i - 1] >= std_[i - 1] && stk[i] < std_[i] && std_[i] > 80) return -1;
    }
    return 0;
}

static int market(int f, int i) {
    if (f == 0) return 1;
    if (f == 1) return atr[i] > atrmed[i];
    int hour = (int)((ts[i] / 3600000) % 24);
    return hour >= 8 && hour < 20; /* London and New York, server time */
}

struct acc { int n; double s, ss; };
static void add(struct acc *a, double x) { a->n++; a->s += x; a->ss += x * x; }
static void show(const struct acc *a) {
    double m = a->n ? a->s / a->n : 0;
    double v = a->n > 1 ? (a->ss - a->n * m * m) / (a->n - 1) : 0;
    printf("\t%d\t%.2f\t%.2f", a->n, m, v > 0 ? m / sqrt(v / a->n) : 0);
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) { fprintf(stderr, "usage: roles BARS.csv COST_PIPS PAIR DATASET [SEED]\n"); return 1; }
    load(argv[1]);
    indicators();
    if (argc == 6) srand(atoi(argv[5]));
    double cost = atof(argv[2]);
    const long long T0 = 1325376000000LL, T1 = 1569888000000LL, T2 = 1698796800000LL, T3 = 1735689600000LL;
    static const double SL[2] = {1.5, 2.5};
    static const int HOLD[2] = {12, 30};
    for (int d = 0; d < 5; d++)
    for (int t = 0; t < 4; t++)
    for (int f = 0; f < 3; f++)
    for (int s = 0; s < 2; s++)
    for (int r = 1; r <= 3; r++)
    for (int q = 0; q < 2; q++) {
        struct acc a[3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        int i = 250;
        while (i < n) {
            int sig = 0;
            if (argc == 6) { if (ts[i] >= T0 && !weekend_after[i] && rand() % 12 == 0) sig = rand() % 2 ? 1 : -1; }
            else if (ts[i] >= T0 && ts[i] < T3 && !weekend_after[i] && market(f, i)) {
                int dir = direction(d, i), tg = trigger(t, i);
                if (tg && (dir == 0 || dir == tg)) sig = tg;
            }
            if (!sig) { i++; continue; }
            double entry = c[i], dist = SL[s] * atr[i];
            double stop = entry - sig * dist, target = entry + sig * r * dist, out = entry;
            int j = i + 1;
            for (; j < n; j++) {
                int hit_stop = sig > 0 ? l[j] <= stop : h[j] >= stop;
                int hit_target = sig > 0 ? h[j] >= target : l[j] <= target;
                if (hit_stop) { out = sig > 0 ? fmin(stop, o[j]) : fmax(stop, o[j]); break; }
                if (hit_target) { out = target; break; }
                if (j - i >= HOLD[q] || weekend_after[j]) { out = c[j]; break; }
            }
            if (j >= n) break;
            double pips = sig * (out - entry) / PIP - cost;
            if (ts[i] < T3) add(&a[ts[i] < T1 ? 0 : ts[i] < T2 ? 1 : 2], pips);
            i = j > i ? j : i + 1;
        }
        printf("%s\t%s\tD%d\tT%d\tF%d\t%.1f\t%d\t%d", argv[3], argv[4], d, t, f, SL[s], r, HOLD[q]);
        show(&a[0]);
        show(&a[1]);
        show(&a[2]);
        printf("\n");
    }
    return 0;
}
