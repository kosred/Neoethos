// ICT/SMC + indicator candidate generator. Every feature uses only completed bars
// (or M1 bars strictly before the decision minute); only the outcome looks ahead.
// Usage: gen A.bin B.bin symid spread_pips minrisk maxrisk out.csv [cut_minute]
//        gen A.bin B.bin symid spread_pips minrisk maxrisk out.csv asia START END [cut_minute]
// Default: decisions 07:00-17:00 London, Asia range 00:00-07:00.
// "asia": Asia range START..END (London minutes), decisions END..12:00, and two
// extra features measured from the Asia close.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int day, year, lm, sm; double o, h, l, c; } M1;
#define PIP 0.0001
#define R 1024
#define NF 40

typedef struct { double top, bot; int dir; } Gap;
typedef struct {
  int per;                 // minutes, 0 = daily
  long key; int has; double o, h, l, c;
  int n;                   // completed bars
  double O[R], H[R], L[R], C[R], RSI[R];
  double atr, atr_slow, ag, al, rsi, ema20, ema50, ema200, e12, e26, sig, trs, pdm, mdm, adx;
  double sh, sl, sh_prev, sl_prev; int sh_ok, sl_ok, sh_broken, sl_broken, have_sh, have_sl;
  int bos, last_bull, last_bear;
  double bob_hi, bob_lo, sob_hi, sob_lo; int bob_ok, sob_ok;
  Gap gap[NF]; int ng;
} TF;

#define AT(a, i) ((a)[((i) % R + R) % R])

static void close_bar(TF *t) {
  int i = t->n++;
  AT(t->O, i) = t->o; AT(t->H, i) = t->h; AT(t->L, i) = t->l; AT(t->C, i) = t->c;
  t->has = 0;
  double pc = i ? AT(t->C, i - 1) : t->o;
  double tr = fmax(t->h - t->l, fmax(fabs(t->h - pc), fabs(t->l - pc)));
  if (i == 0) { t->atr = tr; t->atr_slow = tr; t->ema20 = t->ema50 = t->ema200 = t->e12 = t->e26 = t->c; t->sig = 0; t->rsi = 50; }
  else {
    t->atr += (tr - t->atr) / 14.0;
    t->atr_slow += (t->atr - t->atr_slow) / 500.0;
    double d = t->c - pc, g = d > 0 ? d : 0, lo = d < 0 ? -d : 0;
    t->ag += (g - t->ag) / 14.0; t->al += (lo - t->al) / 14.0;
    t->rsi = (t->ag + t->al) > 0 ? 100.0 * t->ag / (t->ag + t->al) : 50.0;
    t->ema20 += (t->c - t->ema20) * 2.0 / 21; t->ema50 += (t->c - t->ema50) * 2.0 / 51;
    t->ema200 += (t->c - t->ema200) * 2.0 / 201;
    t->e12 += (t->c - t->e12) * 2.0 / 13; t->e26 += (t->c - t->e26) * 2.0 / 27;
    t->sig += ((t->e12 - t->e26) - t->sig) * 2.0 / 10;
    double up = t->h - AT(t->H, i - 1), dn = AT(t->L, i - 1) - t->l;
    double pdm = (up > dn && up > 0) ? up : 0, mdm = (dn > up && dn > 0) ? dn : 0;
    t->trs += (tr - t->trs) / 14.0; t->pdm += (pdm - t->pdm) / 14.0; t->mdm += (mdm - t->mdm) / 14.0;
    double pdi = t->trs > 0 ? 100 * t->pdm / t->trs : 0, mdi = t->trs > 0 ? 100 * t->mdm / t->trs : 0;
    double dx = (pdi + mdi) > 0 ? 100 * fabs(pdi - mdi) / (pdi + mdi) : 0;
    t->adx += (dx - t->adx) / 14.0;
  }
  AT(t->RSI, i) = t->rsi;
  if (i >= 4) {
    int m = i - 2;
    double h = AT(t->H, m), l = AT(t->L, m);
    if (h > AT(t->H, m - 1) && h > AT(t->H, m - 2) && h > AT(t->H, m + 1) && h >= AT(t->H, m + 2)) {
      t->sh_prev = t->sh; t->sh = h; t->sh_broken = 0; t->have_sh++;
    }
    if (l < AT(t->L, m - 1) && l < AT(t->L, m - 2) && l < AT(t->L, m + 1) && l <= AT(t->L, m + 2)) {
      t->sl_prev = t->sl; t->sl = l; t->sl_broken = 0; t->have_sl++;
    }
  }
  if (t->have_sh && !t->sh_broken && t->c > t->sh) {
    t->sh_broken = 1; t->bos = 1; t->last_bull = i;
    for (int j = i - 1; j >= 0 && j >= i - 10; j--)
      if (AT(t->C, j) < AT(t->O, j)) { t->bob_hi = AT(t->H, j); t->bob_lo = AT(t->L, j); t->bob_ok = 1; break; }
  }
  if (t->have_sl && !t->sl_broken && t->c < t->sl) {
    t->sl_broken = 1; t->bos = -1; t->last_bear = i;
    for (int j = i - 1; j >= 0 && j >= i - 10; j--)
      if (AT(t->C, j) > AT(t->O, j)) { t->sob_hi = AT(t->H, j); t->sob_lo = AT(t->L, j); t->sob_ok = 1; break; }
  }
  if (t->bob_ok && t->c < t->bob_lo) t->bob_ok = 0;
  if (t->sob_ok && t->c > t->sob_hi) t->sob_ok = 0;
  int w = 0;
  for (int k = 0; k < t->ng; k++) {
    Gap g = t->gap[k];
    if ((g.dir > 0 && t->l <= g.bot) || (g.dir < 0 && t->h >= g.top)) continue;
    t->gap[w++] = g;
  }
  t->ng = w;
  if (i >= 2) {
    Gap g = {0, 0, 0};
    if (t->l > AT(t->H, i - 2)) g = (Gap){t->l, AT(t->H, i - 2), 1};
    else if (t->h < AT(t->L, i - 2)) g = (Gap){AT(t->L, i - 2), t->h, -1};
    if (g.dir) {
      if (t->ng == NF) { memmove(t->gap, t->gap + 1, sizeof(Gap) * (NF - 1)); t->ng--; }
      t->gap[t->ng++] = g;
    }
  }
}

static int in_gap(const TF *t, double px, int dir) {
  for (int k = 0; k < t->ng; k++)
    if (t->gap[k].dir == dir && px <= t->gap[k].top && px >= t->gap[k].bot) return 1;
  return 0;
}

static M1 *load(const char *p, long *n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
  M1 *m = malloc(sz); *n = sz / sizeof(M1);
  if (fread(m, sizeof(M1), *n, f) != (size_t)*n) exit(1);
  fclose(f); return m;
}
#define T(m) ((long)(m).day * 1440 + (m).sm)

static const char *NAMES[] = {
  "lm","dow","tf","sym","kz_london","kz_ny","sb_london","sb_nyam","risk_pips","gap_pips","displacement",
  "asia_size","asia_sweep_against","asia_sweep_with","mins_since_sweep","pos_in_asia","pd_sweep_against",
  "pd_sweep_with","room_to_pd","pw_sweep_against","room_to_pw","eq_pool_sweep","mss","sweep_then_mss",
  "bos_m15","bos_h1","bos_h4","prev_day_dir","day_break","prev_week_dir","order_block","in_h1_fvg",
  "in_m15_fvg","in_opp_h1_fvg","in_h1_ob","discount_day","discount_h1","ote_retrace","smt","rsi_m5",
  "rsi_h1","rsi_divergence","ema200_h1","ema50_m15","macd_m15","adx_h1","bb_m15","stoch_m5",
  "atr_regime","adr_used","from_london_open","from_midnight_open","asia_direction",
  "from_asia_close","asia_close_location"};
#define NFEAT ((int)(sizeof(NAMES) / sizeof(NAMES[0])))

int main(int argc, char **argv) {
  if (argc < 8) return 2;
  long n, nb;
  M1 *a = load(argv[1], &n), *b = load(argv[2], &nb);
  int symid = atoi(argv[3]);
  double spread = atof(argv[4]) * PIP, minr = atof(argv[5]) * PIP, maxr = atof(argv[6]) * PIP;
  int asia = argc > 10 && !strcmp(argv[8], "asia");
  int cut_arg = asia ? 11 : 8;
  long cut = argc > cut_arg ? atol(argv[cut_arg]) : 0;
  int asia_start = asia ? atoi(argv[9]) : 0, asia_end = asia ? atoi(argv[10]) : 420;
  int window_end = asia ? 720 : 1020;
  int nfeat = asia ? NFEAT : NFEAT - 2; /* the last two exist only in asia mode */
  if (cut) { while (n && T(a[n - 1]) >= cut) n--; while (nb && T(b[nb - 1]) >= cut) nb--; }
  long t0 = T(a[0]) < T(b[0]) ? T(a[0]) : T(b[0]);
  long t1 = T(a[n - 1]) > T(b[nb - 1]) ? T(a[n - 1]) : T(b[nb - 1]);
  long span = t1 - t0 + 1;
  double *blo = malloc(span * 8), *bhi = malloc(span * 8), *alo = malloc(span * 8), *ahi = malloc(span * 8);
  for (long i = 0; i < span; i++) alo[i] = blo[i] = INFINITY, ahi[i] = bhi[i] = -INFINITY;
  for (long i = 0; i < n; i++) alo[T(a[i]) - t0] = a[i].l, ahi[T(a[i]) - t0] = a[i].h;
  for (long i = 0; i < nb; i++) blo[T(b[i]) - t0] = b[i].l, bhi[T(b[i]) - t0] = b[i].h;

  static TF m3 = {.per = 3}, m5 = {.per = 5}, m15 = {.per = 15}, h1 = {.per = 60}, h4 = {.per = 240}, d1 = {.per = 0};
  TF *tfs[] = {&d1, &h4, &h1, &m15, &m5, &m3};
  int day = -1;
  double asia_hi = -INFINITY, asia_lo = INFINITY, asia_o = 0, asia_c = 0, day_hi = 0, day_lo = 0;
  double lon_open = NAN, mid_open = NAN;
  long sweep_lo_t = 0, sweep_hi_t = 0, eq_lo_t = 0, eq_hi_t = 0;
  double wk_hi = -INFINITY, wk_lo = INFINITY, pwh = NAN, pwl = NAN, pw_dir = 0, wk_o = NAN, wk_c = NAN;
  long week = -1;
  double adr[20]; int nadr = 0;
  FILE *out = fopen(argv[7], "w");
  fprintf(out, "day,year,t,dir,");
  for (int k = 0; k < nfeat; k++) fprintf(out, "%s,", NAMES[k]);
  fprintf(out, "filled,fill_t,exit_t,win,hit1r,gross_r,net_r\n");

  for (long i = 0; i < n; i++) {
    M1 m = a[i];
    long t = T(m);
    int closed3 = 0, closed5 = 0;
    for (int k = 0; k < 6; k++) {
      TF *x = tfs[k];
      long key = x->per ? t / x->per : m.day;
      if (x->has && key != x->key) {
        long end = x->per ? (x->key + 1) * x->per : 0;
        close_bar(x);
        if (x == &d1) { adr[(nadr++) % 20] = AT(d1.H, d1.n - 1) - AT(d1.L, d1.n - 1); }
        if ((x == &m3 || x == &m5) && t - end <= 5 && end / 1440 == m.day) { if (x == &m3) closed3 = 1; else closed5 = 1; }
      }
    }
    if (m.day != day) {
      long w = (m.day + 3) / 7;
      if (w != week) {
        if (week >= 0) { pwh = wk_hi; pwl = wk_lo; pw_dir = wk_c > wk_o ? 1 : -1; }
        week = w; wk_hi = -INFINITY; wk_lo = INFINITY; wk_o = m.o;
      }
      day = m.day; asia_hi = -INFINITY; asia_lo = INFINITY; day_hi = -INFINITY; day_lo = INFINITY;
      lon_open = mid_open = NAN; sweep_lo_t = sweep_hi_t = 0; asia_o = 0;
    }
    if (m.lm >= 420 && isnan(lon_open)) lon_open = m.o;
    if (m.sm >= 420 && isnan(mid_open)) mid_open = m.o;

    int lm = m.lm, nym = m.sm - 420;
    if ((closed3 || closed5) && lm >= asia_end && lm < window_end && d1.n >= 25 && h1.n >= 250 && nadr >= 20 && !isnan(pwh)) {
      for (int s = 0; s < 2; s++) {
        TF *x = s ? &m5 : &m3;
        if (!(s ? closed5 : closed3)) continue;
        int j = x->n - 1;
        double top, bot; int d = 0;
        if (AT(x->L, j) - AT(x->H, j - 2) >= 0.5 * PIP) d = 1, top = AT(x->L, j), bot = AT(x->H, j - 2);
        else if (AT(x->L, j - 2) - AT(x->H, j) >= 0.5 * PIP) d = -1, top = AT(x->L, j - 2), bot = AT(x->H, j);
        if (!d) continue;
        double entry = (top + bot) / 2, ext6 = d > 0 ? INFINITY : -INFINITY;
        for (int q = j - 5; q <= j; q++) ext6 = d > 0 ? fmin(ext6, AT(x->L, q)) : fmax(ext6, AT(x->H, q));
        double stop = ext6 - d * 0.5 * PIP, risk = d * (entry - stop);
        if (risk < minr) risk = minr, stop = entry - d * risk;
        if (risk > maxr) continue;
        double tp = entry + d * 2 * risk;

        double f[64]; int k = 0;
        double atr_tf = x->atr > 0 ? x->atr : PIP;
        double adrv = 0; for (int q = 0; q < 20; q++) adrv += adr[q]; adrv /= 20;
        double asia_rng = asia_hi - asia_lo; int asia_ok = asia_rng > 0;
        double pdh = AT(d1.H, d1.n - 1), pdl = AT(d1.L, d1.n - 1);
        long against_t = d > 0 ? sweep_lo_t : sweep_hi_t, with_t = d > 0 ? sweep_hi_t : sweep_lo_t;
        int pd_against = d > 0 ? day_lo < pdl : day_hi > pdh;
        int mss_i = d > 0 ? x->last_bull : x->last_bear, opp_i = d > 0 ? x->last_bear : x->last_bull;
        int mss = mss_i > 0 && j - mss_i <= 12 && mss_i > opp_i;
        f[k++] = lm; f[k++] = (m.day + 3) % 7; f[k++] = x->per; f[k++] = symid;
        f[k++] = lm >= 420 && lm < 600;
        f[k++] = nym >= 420 && nym < 600;
        f[k++] = nym >= 180 && nym < 240;
        f[k++] = nym >= 600 && nym < 660;
        f[k++] = risk / PIP;
        f[k++] = (top - bot) / PIP;
        f[k++] = fabs(AT(x->C, j - 1) - AT(x->O, j - 1)) / atr_tf;
        f[k++] = asia_ok ? asia_rng / PIP : NAN;
        f[k++] = against_t > 0;
        f[k++] = with_t > 0;
        f[k++] = against_t > 0 ? (double)(t - against_t) : 9999;
        f[k++] = asia_ok ? d * (entry - (asia_hi + asia_lo) / 2) / asia_rng : NAN;
        f[k++] = pd_against;
        f[k++] = d > 0 ? day_hi > pdh : day_lo < pdl;
        f[k++] = (d > 0 ? pdh - entry : entry - pdl) / risk;
        f[k++] = d > 0 ? fmin(wk_lo, INFINITY) < pwl : wk_hi > pwh;
        f[k++] = (d > 0 ? pwh - entry : entry - pwl) / risk;
        { long e = d > 0 ? eq_lo_t : eq_hi_t; f[k++] = e > 0 && t - e <= 120; }
        f[k++] = mss;
        f[k++] = mss && (against_t > 0 || pd_against);
        f[k++] = d * m15.bos; f[k++] = d * h1.bos; f[k++] = d * h4.bos;
        f[k++] = d * (AT(d1.C, d1.n - 1) > AT(d1.O, d1.n - 1) ? 1 : -1);
        f[k++] = d * (AT(d1.C, d1.n - 1) > AT(d1.H, d1.n - 2) ? 1 : AT(d1.C, d1.n - 1) < AT(d1.L, d1.n - 2) ? -1 : 0);
        f[k++] = d * pw_dir;
        { double o2 = AT(x->O, j - 2), c2 = AT(x->C, j - 2);
          f[k++] = d > 0 ? (c2 < o2 && AT(x->C, j - 1) > AT(x->H, j - 2)) : (c2 > o2 && AT(x->C, j - 1) < AT(x->L, j - 2)); }
        f[k++] = in_gap(&h1, entry, d);
        f[k++] = in_gap(&m15, entry, d);
        f[k++] = in_gap(&h1, entry, -d);
        f[k++] = d > 0 ? (h1.bob_ok && entry <= h1.bob_hi && entry >= h1.bob_lo) : (h1.sob_ok && entry <= h1.sob_hi && entry >= h1.sob_lo);
        { double rng = day_hi - day_lo; f[k++] = rng > 0 ? (d > 0 ? (entry - day_lo) / rng : (day_hi - entry) / rng) : 0.5; }
        { double rng = h1.sh - h1.sl; f[k++] = rng > 0 ? (d > 0 ? (entry - h1.sl) / rng : (h1.sh - entry) / rng) : NAN; }
        { double hi = -INFINITY, lo = INFINITY;
          for (int q = j - 11; q <= j; q++) hi = fmax(hi, AT(x->H, q)), lo = fmin(lo, AT(x->L, q));
          f[k++] = hi > lo ? (d > 0 ? (hi - entry) / (hi - lo) : (entry - lo) / (hi - lo)) : NAN; }
        { long now = t - t0; double ar = INFINITY, ap = INFINITY, br = INFINITY, bp = INFINITY;
          for (long q = now - 240 < 0 ? 0 : now - 240; q < now; q++) {
            double av = d > 0 ? alo[q] : -ahi[q], bv = d > 0 ? blo[q] : -bhi[q];
            if (q >= now - 60) ar = fmin(ar, av), br = fmin(br, bv); else ap = fmin(ap, av), bp = fmin(bp, bv);
          }
          int all = ar < ap, bll = br < bp; f[k++] = all && !bll ? 1 : (!all && bll ? -1 : 0); }
        f[k++] = d > 0 ? m5.rsi : 100 - m5.rsi;
        f[k++] = d > 0 ? h1.rsi : 100 - h1.rsi;
        { int q = m5.n - 1, inew = q, iold = q - 6; double vn = INFINITY, vo = INFINITY;
          for (int r = q - 4; r <= q; r++) { double v = d > 0 ? AT(m5.L, r) : -AT(m5.H, r); if (v < vn) vn = v, inew = r; }
          for (int r = q - 30; r <= q - 6; r++) { double v = d > 0 ? AT(m5.L, r) : -AT(m5.H, r); if (v < vo) vo = v, iold = r; }
          double rn = d > 0 ? AT(m5.RSI, inew) : 100 - AT(m5.RSI, inew), ro = d > 0 ? AT(m5.RSI, iold) : 100 - AT(m5.RSI, iold);
          f[k++] = vn < vo && rn > ro; }
        f[k++] = d * (m.o - h1.ema200) / (h1.atr > 0 ? h1.atr : PIP);
        f[k++] = d * (m.o - m15.ema50) / (m15.atr > 0 ? m15.atr : PIP);
        f[k++] = d * ((m15.e12 - m15.e26) - m15.sig) / (m15.atr > 0 ? m15.atr : PIP);
        f[k++] = h1.adx;
        { double s1 = 0, s2 = 0; for (int r = m15.n - 20; r < m15.n; r++) s1 += AT(m15.C, r), s2 += AT(m15.C, r) * AT(m15.C, r);
          double mu = s1 / 20, sd = sqrt(fmax(s2 / 20 - mu * mu, 0)); double pb = sd > 0 ? (AT(m15.C, m15.n - 1) - (mu - 2 * sd)) / (4 * sd) : 0.5;
          f[k++] = d > 0 ? pb : 1 - pb; }
        { double hi = -INFINITY, lo = INFINITY; for (int r = m5.n - 14; r < m5.n; r++) hi = fmax(hi, AT(m5.H, r)), lo = fmin(lo, AT(m5.L, r));
          double st = hi > lo ? (AT(m5.C, m5.n - 1) - lo) / (hi - lo) : 0.5; f[k++] = d > 0 ? st : 1 - st; }
        f[k++] = m15.atr / (m15.atr_slow > 0 ? m15.atr_slow : PIP);
        f[k++] = day_hi > day_lo ? (day_hi - day_lo) / adrv : 0;
        f[k++] = isnan(lon_open) ? NAN : d * (entry - lon_open) / adrv;
        f[k++] = isnan(mid_open) ? NAN : d * (entry - mid_open) / adrv;
        f[k++] = asia_ok && asia_o > 0 ? d * (asia_c - asia_o) / asia_rng : NAN;
        if (asia) {
          f[k++] = asia_ok ? d * (entry - asia_c) / asia_rng : NAN;
          f[k++] = asia_ok ? d * (asia_c - (asia_hi + asia_lo) / 2) / asia_rng : NAN;
        }
        if (k != nfeat) { fprintf(stderr, "feature count %d != %d\n", k, nfeat); exit(1); }

        // outcome: limit order at the gap midpoint, 60 minutes to fill, 1:2, SL first, out at 21:00 London
        int filled = 0, win = 0, hit1 = 0; double gross = 0; long ft = 0, xt = 0, q;
        for (q = i; q < n && a[q].day == m.day && T(a[q]) - t < 60; q++) {
          if (d > 0 ? a[q].l <= entry - spread : a[q].h >= entry) { filled = 1; ft = T(a[q]); break; }
          if (d > 0 ? a[q].h >= tp : a[q].l <= tp - spread) break;
        }
        if (filled) {
          long fq = q; int done = 0;
          for (; q < n && a[q].day == m.day && a[q].lm < 1260; q++) {
            if (d > 0 ? a[q].l <= stop : a[q].h >= stop - spread) { gross = -1; done = 1; xt = T(a[q]); break; }
            if (q == fq) continue;
            if (d > 0 ? a[q].h >= entry + risk : a[q].l <= entry - risk - spread) hit1 = 1;
            if (d > 0 ? a[q].h >= tp : a[q].l <= tp - spread) { gross = 2; win = 1; done = 1; xt = T(a[q]); break; }
          }
          if (!done) {
            long last = q - 1; double px = d > 0 ? a[last].c : a[last].c + spread;
            gross = d * (px - entry) / risk; xt = T(a[last]);
          }
        }
        double net = filled ? gross - 0.65 * PIP / risk : 0;
        fprintf(out, "%d,%d,%ld,%d,", m.day, m.year, t, d);
        for (int q2 = 0; q2 < nfeat; q2++) fprintf(out, "%.5g,", f[q2]);
        fprintf(out, "%d,%ld,%ld,%d,%d,%.4f,%.4f\n", filled, ft, xt, win, hit1, gross, net);
      }
    }

    // state updates with the current minute (used only by later decisions)
    if (m.lm >= asia_start && m.lm < asia_end) { if (asia_o == 0) asia_o = m.o; asia_c = m.c; asia_hi = fmax(asia_hi, m.h); asia_lo = fmin(asia_lo, m.l); }
    if (m.lm >= asia_end && asia_hi > asia_lo) {
      if (m.h > asia_hi) sweep_hi_t = t;
      if (m.l < asia_lo) sweep_lo_t = t;
    }
    if (m15.have_sh >= 2 && fabs(m15.sh - m15.sh_prev) <= 2 * PIP && m.h > fmax(m15.sh, m15.sh_prev) && !m15.sh_broken) eq_hi_t = t;
    if (m15.have_sl >= 2 && fabs(m15.sl - m15.sl_prev) <= 2 * PIP && m.l < fmin(m15.sl, m15.sl_prev) && !m15.sl_broken) eq_lo_t = t;
    day_hi = fmax(day_hi, m.h); day_lo = fmin(day_lo, m.l);
    wk_hi = fmax(wk_hi, m.h); wk_lo = fmin(wk_lo, m.l); wk_c = m.c;
    for (int k = 0; k < 6; k++) {
      TF *x = tfs[k];
      if (!x->has) { x->has = 1; x->key = x->per ? t / x->per : m.day; x->o = m.o; x->h = m.h; x->l = m.l; x->c = m.c; }
      else { x->h = fmax(x->h, m.h); x->l = fmin(x->l, m.l); x->c = m.c; }
    }
  }
  fclose(out);
  return 0;
}
