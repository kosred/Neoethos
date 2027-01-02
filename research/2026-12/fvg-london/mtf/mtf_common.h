/* Code shared by mtf.c and mtf_v1.c: M1 data, higher-timeframe bars with
 * market structure, and the fair value gap test. The including file defines
 * the NTF enum and TFM[NTF] first. */
typedef struct { int32_t day, year, lm, pad; double o, h, l, c; } M1;
typedef struct { double o, h, l, c; int i0, i1; } Bar;
#define PIP 0.0001
#define COMM 0.65

/* Results of one setup in one period. tp20 .. mgr are filled by mtf.c only. */
typedef struct { int n, wins, tps, tp20, sl20, one; double sum, r, rsq, mgr; } Stat;

/* res: 1 target, 0 stop, 2 closed at the time limit. */
static void record(Stat *st, double pnl, double slp, int res) {
    st->n++;
    st->wins += pnl > 0;
    st->tps += res == 1;
    st->sum += pnl;
    st->r += pnl / slp;
    st->rsq += (pnl / slp) * (pnl / slp);
}

static M1 *m;
static int n;
static Bar *B[NTF];
static int nb[NTF];
static int *IDX[NTF];
static signed char *ST[NTF];  /* structure direction after the bar closed */
static double *SH[NTF], *SW[NTF]; /* last confirmed swing high / low */
static double SPR, SLMAX, FIXSL;

static void build(int t) {
    B[t] = malloc(n * sizeof(Bar));
    IDX[t] = malloc(n * sizeof(int));
    long key = -1;
    int c = 0;
    for (int i = 0; i < n; i++) {
        long k = (long)m[i].day * 10000 + (m[i].lm + 1440) / TFM[t];
        if (k != key) {
            key = k;
            B[t][c++] = (Bar){m[i].o, m[i].h, m[i].l, m[i].c, i, i};
        } else {
            Bar *x = &B[t][c - 1];
            if (m[i].h > x->h) x->h = m[i].h;
            if (m[i].l < x->l) x->l = m[i].l;
            x->c = m[i].c;
            x->i1 = i;
        }
        IDX[t][i] = c - 1;
    }
    nb[t] = c;
    ST[t] = calloc(c, 1);
    SH[t] = calloc(c, sizeof(double));
    SW[t] = calloc(c, sizeof(double));
    double sh = 0, sl = 0;
    int dir = 0;
    const Bar *b = B[t];
    for (int i = 0; i < c; i++) {
        if (i >= 4) {
            int j = i - 2;
            if (b[j].h > b[j - 1].h && b[j].h > b[j - 2].h && b[j].h > b[j + 1].h && b[j].h > b[j + 2].h) sh = b[j].h;
            if (b[j].l < b[j - 1].l && b[j].l < b[j - 2].l && b[j].l < b[j + 1].l && b[j].l < b[j + 2].l) sl = b[j].l;
        }
        if (sh > 0 && b[i].c > sh) dir = 1;
        if (sl > 0 && b[i].c < sl) dir = -1;
        ST[t][i] = dir;
        SH[t][i] = sh;
        SW[t][i] = sl;
    }
}

/* fair value gap completed by bar j in direction dir */
static int fvg(const Bar *b, int j, int dir, double min) {
    if (j < 2) return 0;
    double gap = dir > 0 ? b[j].l - b[j - 2].h : b[j - 2].l - b[j].h;
    int body = dir > 0 ? b[j - 1].c > b[j - 1].o : b[j - 1].c < b[j - 1].o;
    return body && gap >= min - 1e-9;
}

static void load(const char *path) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END);
    n = ftell(f) / sizeof(M1);
    fseek(f, 0, SEEK_SET);
    m = malloc(n * sizeof(M1));
    if (fread(m, sizeof(M1), n, f) != (size_t)n) exit(1);
    fclose(f);
}

static void day(int pair, int s, int e); /* defined by the including file */

/* Both pairs, day by day; the spread and the stop limits differ per pair. */
static void run_pairs(void) {
    static const char *FILES[2] = {"EURUSD.bin", "GBPUSD.bin"};
    for (int pair = 0; pair < 2; pair++) {
        SPR = (pair ? 0.75 : 0.35) * PIP;
        SLMAX = pair ? 18 : 15;
        FIXSL = pair ? 12 : 10;
        load(FILES[pair]);
        for (int t = 0; t < NTF; t++) build(t);
        for (int s = 0, e; s < n; s = e) {
            for (e = s + 1; e < n && m[e].day == m[s].day; e++) {}
            day(pair, s, e);
        }
        free(m);
        for (int t = 0; t < NTF; t++) { free(B[t]); free(IDX[t]); free(ST[t]); free(SH[t]); free(SW[t]); }
    }
}

/* Asia range 00:00-07:00 London. sw[0] / sw[1]: first M1 bar before 11:00 that
 * takes its low / high, or -1. Returns 0 if the day has too few Asian bars. */
static int asia_sweeps(int s, int e, int sw[2]) {
    double hi = -1e9, lo = 1e9;
    int na = 0, i;
    for (i = s; i < e && m[i].lm < 420; i++, na++) {
        if (m[i].h > hi) hi = m[i].h;
        if (m[i].l < lo) lo = m[i].l;
    }
    if (na < 300) return 0;
    sw[0] = sw[1] = -1; /* 0: low swept (go long), 1: high swept (go short) */
    for (; i < e && m[i].lm < 660; i++) {
        if (sw[0] < 0 && m[i].l < lo - 0.5 * PIP) sw[0] = i;
        if (sw[1] < 0 && m[i].h > hi + 0.5 * PIP) sw[1] = i;
    }
    return 1;
}

/* The M3/M5 fair value gap after the sweep (conf 0) or after a structure shift
 * (conf 1). Returns the bar that completes it or -1; gapbar is the third candle of
 * the gap and ext the sweep extreme. */
static int sweep_gap(int s, int tf, int conf, double gmin, int dir, int sweep, int *gapbar, double *ext) {
    const Bar *b = B[tf];
    int k0 = IDX[tf][sweep], x = k0, done = -1;
    *gapbar = -1;
    *ext = dir > 0 ? b[k0].l : b[k0].h;
    for (int i = k0; i < nb[tf] && m[b[i].i0].day == m[s].day && m[b[i].i0].lm < 660; i++) {
        if (dir > 0 ? b[i].l < *ext : b[i].h > *ext) {
            *ext = dir > 0 ? b[i].l : b[i].h;
            x = i;
        }
        if (conf == 0) {
            if (i - 1 >= k0 && fvg(b, i, dir, gmin)) { done = i; *gapbar = i; break; }
        } else {
            double ref = dir > 0 ? SH[tf][x] : SW[tf][x];
            if (i > x && ref > 0 && (dir > 0 ? b[i].c > ref : b[i].c < ref)) { /* structure shift */
                for (int j = i; j >= x + 2; j--)
                    if (fvg(b, j, dir, gmin)) { done = i; *gapbar = j; break; }
                if (done < 0 && i + 1 < nb[tf] && m[b[i + 1].i0].day == m[s].day && fvg(b, i + 1, dir, gmin)) {
                    done = *gapbar = i + 1;
                }
                break;
            }
        }
    }
    return done;
}
