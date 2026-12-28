/* Every pair of conditions (and every single one, i == j) against several labels at once.
   gcc -O3 -march=native -shared -fPIC -o scan.so scan.c -lpthread
   A row is one decision, a condition is a bitset over the rows of the training window, padded to 512 bits.
   Label l (of four) is a pair of bitsets: base[l] the rows that count, hit[l] those where the price did what it says.
   A combination is scored by its WORST third of the window: z of its hit rate against the rate of all rows of that
   third. So it must have worked in each third, not once. sign 1 keeps rates above the rest, -1 below.
   The best `keep` per output list, as (score, i, j). */
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TI 128
#define TJ 384

typedef struct { float s; int32_t i, j; } item;
typedef struct { item *h; int n, keep; } heap;

static void push(heap *q, float s, int i, int j) {
    item *h = q->h; int k;
    if (q->n < q->keep) { k = q->n++; while (k && h[(k - 1) / 2].s > s) { h[k] = h[(k - 1) / 2]; k = (k - 1) / 2; } }
    else {
        if (s <= h[0].s) return;
        k = 0;
        for (;;) { int c = 2 * k + 1; if (c >= q->n) break; if (c + 1 < q->n && h[c + 1].s < h[c].s) c++; if (h[c].s >= s) break; h[k] = h[c]; k = c; }
    }
    h[k] = (item){s, i, j};
}

typedef struct {
    const __m512i *c; int nc, w; const int *cut; const __m512i *base, *hit; const float *rate;
    int min_n, min_third, id, threads; heap q[8]; const int32_t *left; int nleft, split; int64_t tried;
} job;

/* Eight vectors of eight counts to one vector of their eight sums. */
static inline __m512i sums(const __m512i v[8]) {
    __m512i a = _mm512_add_epi64(_mm512_unpacklo_epi64(v[0], v[1]), _mm512_unpackhi_epi64(v[0], v[1]));
    __m512i b = _mm512_add_epi64(_mm512_unpacklo_epi64(v[2], v[3]), _mm512_unpackhi_epi64(v[2], v[3]));
    __m512i c = _mm512_add_epi64(_mm512_unpacklo_epi64(v[4], v[5]), _mm512_unpackhi_epi64(v[4], v[5]));
    __m512i d = _mm512_add_epi64(_mm512_unpacklo_epi64(v[6], v[7]), _mm512_unpackhi_epi64(v[6], v[7]));
    __m512i x = _mm512_add_epi64(_mm512_shuffle_i64x2(a, b, 0x88), _mm512_shuffle_i64x2(a, b, 0xdd));
    __m512i y = _mm512_add_epi64(_mm512_shuffle_i64x2(c, d, 0x88), _mm512_shuffle_i64x2(c, d, 0xdd));
    return _mm512_add_epi64(_mm512_shuffle_i64x2(x, y, 0x88), _mm512_shuffle_i64x2(x, y, 0xdd));
}

/* Four labels; labels 2 and 3 count the same rows. Per condition and word: base 0-2, hit 0-3. */
static void *work(void *arg) {
    job *J = arg; int w = J->w;
    __m512i *a = aligned_alloc(64, sizeof(__m512i) * (size_t)TI * 7 * w);
    __m128 p[3], q[3];
    for (int t = 0; t < 3; t++) {
        p[t] = _mm_setr_ps(J->rate[t], J->rate[3 + t], J->rate[6 + t], J->rate[9 + t]);
        q[t] = _mm_mul_ps(p[t], _mm_sub_ps(_mm_set1_ps(1), p[t]));
    }
    const __m128 third = _mm_set1_ps(J->min_third), total = _mm_set1_ps(J->min_n);
    const __m128i take_n = _mm_setr_epi32(0, 1, 2, 2);
    float least[2][4] = {{0}};
    int left = J->left ? J->nleft : J->split ? J->split : J->nc;
    for (int bi = J->id; bi * TI < left; bi += J->threads) {
        int i0 = bi * TI, i1 = i0 + TI < left ? i0 + TI : left;
        for (int i = i0; i < i1; i++) for (int k = 0; k < w; k++) {
            __m512i v = J->left ? _mm512_and_si512(J->c[(size_t)J->left[2 * i] * w + k], J->c[(size_t)J->left[2 * i + 1] * w + k])
                                : J->c[(size_t)i * w + k], *x = a + ((size_t)(i - i0) * w + k) * 7;
            for (int l = 0; l < 3; l++) x[l] = _mm512_and_si512(v, J->base[l * w + k]);
            for (int l = 0; l < 4; l++) x[3 + l] = _mm512_and_si512(v, J->hit[l * w + k]);
        }
        for (int j0 = J->left ? 0 : J->split ? J->split : i0; j0 < J->nc; j0 += TJ) {
            int j1 = j0 + TJ < J->nc ? j0 + TJ : J->nc;
            for (int i = i0; i < i1; i++) {
                int from = !J->left && j0 <= i ? i : j0;
                if (from >= j1) continue;
                J->tried += j1 - from;
                for (int j = from; j < j1; j++) {
                    const __m512i *b = J->c + (size_t)j * w, *x = a + (size_t)(i - i0) * w * 7;
                    __m128 up = _mm_set1_ps(1e9f), down = up, N = _mm_setzero_ps(), good = _mm_castsi128_ps(_mm_set1_epi32(-1));
                    for (int t = 0; t < 3; t++) {
                        __m512i s[8]; for (int m = 0; m < 8; m++) s[m] = _mm512_setzero_si512();
                        for (int k = J->cut[t]; k < J->cut[t + 1]; k++)
                            for (int m = 0; m < 7; m++) s[m] = _mm512_add_epi64(s[m], _mm512_popcnt_epi64(_mm512_and_si512(x[k * 7 + m], b[k])));
                        __m256i r = _mm512_cvtepi64_epi32(sums(s));
                        __m128 n = _mm_cvtepi32_ps(_mm_castps_si128(_mm_permutevar_ps(_mm_castsi128_ps(_mm256_castsi256_si128(r)), take_n)));
                        __m128 h = _mm_cvtepi32_ps(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(r, _mm256_setr_epi32(3, 4, 5, 6, 0, 0, 0, 0))));
                        __m128 z = _mm_div_ps(_mm_sub_ps(h, _mm_mul_ps(p[t], n)), _mm_sqrt_ps(_mm_mul_ps(q[t], n)));
                        up = _mm_min_ps(up, z); down = _mm_min_ps(down, _mm_sub_ps(_mm_setzero_ps(), z));
                        N = _mm_add_ps(N, n); good = _mm_and_ps(good, _mm_cmpge_ps(n, third));
                    }
                    good = _mm_and_ps(good, _mm_cmpge_ps(N, total));
                    int hi = _mm_movemask_ps(_mm_and_ps(good, _mm_cmpgt_ps(up, _mm_loadu_ps(least[0]))));
                    int lo = _mm_movemask_ps(_mm_and_ps(good, _mm_cmpgt_ps(down, _mm_loadu_ps(least[1]))));
                    if (!(hi | lo)) continue;
                    float u[4], d[4]; _mm_storeu_ps(u, up); _mm_storeu_ps(d, down);
                    for (int l = 0; l < 4; l++) {
                        heap *A = &J->q[2 * l], *B = A + 1;
                        if (hi >> l & 1) { push(A, u[l], i, j); if (A->n == A->keep) least[0][l] = A->h[0].s; }
                        if (lo >> l & 1) { push(B, d[l], i, j); if (B->n == B->keep) least[1][l] = B->h[0].s; }
                    }
                }
            }
        }
    }
    free(a);
    return 0;
}

static int cmp(const void *a, const void *b) {
    const item *x = a, *y = b;
    if (x->s != y->s) return (x->s < y->s) - (x->s > y->s);
    return x->i != y->i ? (x->i > y->i) - (x->i < y->i) : (x->j > y->j) - (x->j < y->j);
}

/* split: when above 0, a pair has one condition below it and one from it on. Triples take any third.
   left: NULL for pairs, else nleft pairs (i, j) that are extended by every condition (triples; i is then the index in left). */
int64_t scan(const void *c, int nc, int w, const int *cut, const void *base, const void *hit, const float *rate,
             int min_n, int min_third, int keep, const int32_t *left, int nleft, int split, int threads, item *out, int *count) {
    pthread_t t[16]; job J[16]; int64_t tried = 0;
    for (int k = 0; k < threads; k++) {
        J[k] = (job){.c = c, .nc = nc, .w = w, .cut = cut, .base = base, .hit = hit, .rate = rate, .min_n = min_n,
                     .min_third = min_third, .id = k, .threads = threads, .left = left, .nleft = nleft, .split = split};
        for (int q = 0; q < 8; q++) J[k].q[q] = (heap){malloc(sizeof(item) * keep), 0, keep};
        pthread_create(&t[k], 0, work, &J[k]);
    }
    for (int k = 0; k < threads; k++) { pthread_join(t[k], 0); tried += J[k].tried; }
    for (int q = 0; q < 8; q++) {
        item *all = malloc(sizeof(item) * keep * threads); int n = 0;
        for (int k = 0; k < threads; k++) { memcpy(all + n, J[k].q[q].h, sizeof(item) * J[k].q[q].n); n += J[k].q[q].n; free(J[k].q[q].h); }
        qsort(all, n, sizeof(item), cmp); count[q] = n < keep ? n : keep;
        memcpy(out + (size_t)q * keep, all, sizeof(item) * count[q]); free(all);
    }
    return tried;
}
