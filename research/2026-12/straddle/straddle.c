// Orders on both sides of the price: does a break of +/-X pips continue (follow)
// or return (fade)? M5 bars, one attempt per full hour, window W bars.
// Conservative inside a bar: stop counted before target; 2025+ is never read.
// usage: straddle M5.csv pip [cost_pips] [by_hour]  (by_hour: one row per server hour)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEALED_MS 1735689600000LL
#define SPLIT_MS 1569888000000LL /* 2019-10-01, same split as the GA runs */

typedef struct { long long t; double o, h, l, c; } Bar;
typedef struct { long n, win; double sum, sq; } Acc;

static void add(Acc *a, double v) { a->n++; a->win += v > 0; a->sum += v; a->sq += v * v; }
static double mean(const Acc *a) { return a->n ? a->sum / a->n : NAN; }
static double tstat(const Acc *a) {
    if (a->n < 2) return NAN;
    double m = mean(a), var = (a->sq - a->n * m * m) / (a->n - 1);
    return m / sqrt(var / a->n);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: straddle M5.csv pip [cost_pips] [by_hour]\n"); return 2; }
    double pip = atof(argv[2]), cost = argc > 3 ? atof(argv[3]) : 1.0;
    int by_hour = argc > 4 && strcmp(argv[4], "by_hour") == 0;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("csv"); return 1; }
    size_t cap = 1 << 21, n = 0;
    Bar *b = malloc(cap * sizeof *b);
    char line[256];
    if (!fgets(line, sizeof line, f)) return 1;
    while (fgets(line, sizeof line, f)) {
        Bar x;
        if (sscanf(line, "%lld,%lf,%lf,%lf,%lf", &x.t, &x.o, &x.h, &x.l, &x.c) != 5) continue;
        if (x.t >= SEALED_MS) break;
        if (n == cap) { cap *= 2; b = realloc(b, cap * sizeof *b); }
        b[n++] = x;
    }
    fclose(f);
    fprintf(stderr, "bars %zu\n", n);

    const int W[] = {12, 36, 96}, X[] = {5, 10, 15}, TP[] = {10, 18, 30}, SL[] = {10, 18, 30};
    printf("mode,hours,win_bars,x,tp,sl,period,n,winpct,mean_pips,t,double_pct\n");
    for (int mode = 0; mode < 2; mode++)          /* 0 follow the break, 1 fade it */
    for (int hs = 0; hs < (by_hour ? 24 : 2); hs++) /* 0 all hours, 1 London/NY; or the hour */
    for (int wi = 0; wi < 3; wi++)
    for (int xi = 0; xi < 3; xi++)
    for (int ti = 0; ti < 3; ti++)
    for (int si = 0; si < 3; si++) {
        Acc acc[2] = {{0}};
        long dbl = 0, trig = 0;
        double x = X[xi] * pip, tp = TP[ti] * pip, sl = SL[si] * pip;
        int w = W[wi];
        for (size_t i = 0; i + w <= n; i++) {
            if (b[i].t % 3600000LL) continue;
            int hour = (int)((b[i].t / 3600000LL) % 24); /* broker server time */
            if (by_hour ? hour != hs : hs == 1 && (hour < 9 || hour >= 18)) continue;
            if (b[i + w - 1].t - b[i].t != (long long)(w - 1) * 300000LL) continue;
            double p0 = b[i].o, net = 0;
            size_t end = i + w, j;
            int up = 0, dn = 0;
            for (j = i; j < end; j++) {
                up = b[j].h >= p0 + x;
                dn = b[j].l <= p0 - x;
                if (up || dn) break;
            }
            if (j == end) continue;
            trig++;
            if (up && dn) { /* both sides inside one 5-minute bar: assume the worst */
                dbl++;
                net = -(double)SL[si] - cost;
            } else {
                int side = up ? 1 : -1;
                double e = p0 + side * x;
                if (mode == 1) side = -side;
                int done = 0;
                for (size_t k = j; k < end && !done; k++) {
                    double adverse = side > 0 ? e - b[k].l : b[k].h - e;
                    double favour = side > 0 ? b[k].h - e : e - b[k].l;
                    if (adverse >= sl) { net = -(double)SL[si] - cost; done = 1; }
                    else if (favour >= tp && !(mode == 1 && k == j)) { net = (double)TP[ti] - cost; done = 1; }
                }
                if (!done) net = side * (b[end - 1].c - e) / pip - cost;
            }
            add(&acc[b[i].t >= SPLIT_MS], net);
        }
        char where[12];
        snprintf(where, sizeof where, by_hour ? "%d" : hs ? "london_ny" : "all", hs);
        for (int p = 0; p < 2; p++)
            printf("%s,%s,%d,%d,%d,%d,%s,%ld,%.1f,%.3f,%.2f,%.2f\n", mode ? "fade" : "follow",
                   where, w, X[xi], TP[ti], SL[si], p ? "2019-2024" : "2012-2019",
                   acc[p].n, acc[p].n ? 100.0 * acc[p].win / acc[p].n : 0, mean(&acc[p]), tstat(&acc[p]),
                   trig ? 100.0 * dbl / trig : 0);
    }
    free(b);
    return 0;
}
