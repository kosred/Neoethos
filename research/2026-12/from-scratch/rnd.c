// Random entries (random day-time 08:00-16:00 London, random side), held to stop or target.
#include <stdio.h>
#include <stdlib.h>
typedef struct { int day, year, lm, sm; double o, h, l, c; } M1;
static int month_of(int z) { z += 719468; int era = z / 146097, doe = z - era * 146097;
  int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365, doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  int mp = (5 * doy + 2) / 153; return mp < 10 ? mp + 3 : mp - 9; }
int main(void) {
  FILE *f = fopen("EURUSD.bin", "rb"); fseek(f, 0, SEEK_END); long n = ftell(f) / sizeof(M1); rewind(f);
  M1 *a = malloc(n * sizeof(M1)); if (fread(a, sizeof(M1), n, f) != (size_t)n) return 1;
  long *first = malloc(8 * 6000), *cnt = malloc(8 * 6000); int nd = 0, last = -1;
  for (long i = 0; i < n; i++) {
    if (a[i].lm < 480 || a[i].lm >= 960) continue;
    if (a[i].day != last) { last = a[i].day; first[nd] = i; cnt[nd] = 0; nd++; }
    cnt[nd - 1]++;
  }
  double sp = 0.35e-4, com = 0.65;
  int sl[4] = {30, 10, 10, 10}, tp[4] = {10, 10, 20, 30};
  printf("days %d\n stop target | wins  theory | net pips/trade | months in profit\n", nd);
  for (int k = 0; k < 4; k++) {
    double S = sl[k] * 1e-4, T = tp[k] * 1e-4, net = 0; long w = 0, t = 0, mpos = 0, mall = 0;
    srand(1);
    for (int seed = 0; seed < 100; seed++) {
      double msum = 0; int mkey = -1;
      for (int d = 0; d < nd; d++) {
        long i = first[d] + rand() % cnt[d]; int lng = rand() & 1; double c = a[i].c; int win = -1;
        for (long j = i + 1; j < n; j++) {
          if (lng) { if (a[j].l <= c + sp - S) { win = 0; break; } if (a[j].h >= c + sp + T) { win = 1; break; } }
          else     { if (a[j].h >= c + S - sp) { win = 0; break; } if (a[j].l <= c - T - sp) { win = 1; break; } }
        }
        if (win < 0) continue;
        double p = (win ? tp[k] : -sl[k]) - com; net += p; w += win; t++;
        int key = a[i].year * 12 + month_of(a[i].day);
        if (key != mkey) { if (mkey >= 0) { mall++; mpos += msum > 0; } mkey = key; msum = 0; }
        msum += p;
      }
    }
    printf("  %3d   %3d  | %4.1f%%  %4.1f%% | %+.2f | %.0f%%\n", sl[k], tp[k], 100.0 * w / t, 100.0 * sl[k] / (sl[k] + tp[k]), net / t, 100.0 * mpos / mall);
  }
  return 0;
}
