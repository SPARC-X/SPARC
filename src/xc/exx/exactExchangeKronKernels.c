/**
 * @file    exactExchangeKronKernels.c
 * @brief   Cache-blocked and folded Kronecker-product Poisson solves for the exact-exchange KRON method
 *          (no SPARC dependencies; see exactExchangeKronKernels.h).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <assert.h>
#include <unistd.h>
#ifdef USE_MKL
    #include <mkl.h>
#else
    #include <cblas.h>
#endif
#include "exactExchangeKronKernels.h"

typedef double _Complex dc;

size_t exx_cache_budget(void)
{
    static size_t b = 0;
    if (b) return b;
    long l2 = -1;
#ifdef _SC_LEVEL2_CACHE_SIZE
    l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
#endif
    if (l2 <= 0) {   // Linux sysfs fallback
        FILE *fp = fopen("/sys/devices/system/cpu/cpu0/cache/index2/size", "r");
        if (fp) { char u = 0; long v = 0; if (fscanf(fp, "%ld%c", &v, &u) >= 1) l2 = v * (u == 'K' ? 1024 : (u == 'M' ? 1048576 : 1)); fclose(fp); }
    }
    if (l2 <= 0) l2 = 1048576;
    b = (size_t) l2 / 2;   // half of L2 for the working block, the rest for matrices and other data
    return b;
}

static void *grow(void **p, size_t *have, size_t need)
{
    if (need > *have) { free(*p); *p = malloc(need); assert(*p != NULL); *have = need; }
    return *p;
}

static int chunk_rows(size_t budget, size_t bytes_per_row, int nrows)
{
    long R = (long) (budget / (bytes_per_row ? bytes_per_row : 1));
    if (R >= 8) R -= R % 8;
    if (R < 8) R = 8;
    if (R > nrows) R = nrows;
    return (int) R;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* Blocked complex solve                                                                                              */
/* ---------------------------------------------------------------------------------------------------------------- */
void kron_cplx_blocked(int Nx, int Ny, int Nz, const dc *Vx, const dc *Vy, const dc *Vz, const dc *VyH, const dc *VzH,
    const double *rin, const dc *cin, const double *diag, double *rout, dc *cout, size_t budget)
{
    static void *pW = NULL, *pT = NULL, *pS = NULL, *pC = NULL;
    static size_t nW = 0, nT = 0, nS = 0, nC = 0;
    const int NxNy = Nx * Ny;
    const size_t Nd = (size_t) NxNy * Nz;
    const dc one = 1, zero = 0;
    dc *W = grow(&pW, &nW, sizeof(dc) * Nd);
    dc *T = grow(&pT, &nT, sizeof(dc) * NxNy);
    dc *S = grow(&pS, &nS, sizeof(dc) * NxNy);
    const int R = chunk_rows(budget, 2 * sizeof(dc) * (size_t) Nz, NxNy);
    dc *C = grow(&pC, &nC, sizeof(dc) * (size_t) R * Nz);

    // phase 1: per z-slab, x then y (forward, V^H)
    for (int k = 0; k < Nz; k++) {
        const dc *X;
        if (cin) X = cin + (size_t) k * NxNy;
        else { const double *r = rin + (size_t) k * NxNy; for (int i = 0; i < NxNy; i++) S[i] = r[i]; X = S; }
        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, Nx, Ny, Nx, &one, Vx, Nx, X, Nx, &zero, T, Nx);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, Nx, Ny, Ny, &one, T, Nx, VyH, Ny, &zero, W + (size_t) k * NxNy, Nx);
    }
    // phase 2: per chunk of R rows of the (NxNy x Nz) field: forward z, kernel, inverse z
    for (int r0 = 0; r0 < NxNy; r0 += R) {
        const int r = (R < NxNy - r0) ? R : NxNy - r0;
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, r, Nz, Nz, &one, W + r0, NxNy, VzH, Nz, &zero, C, r);
        for (int k = 0; k < Nz; k++) {
            const double *d = diag + r0 + (size_t) k * NxNy;
            dc *c = C + (size_t) k * r;
            for (int i = 0; i < r; i++) c[i] *= d[i];
        }
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasTrans, r, Nz, Nz, &one, C, r, Vz, Nz, &zero, W + r0, NxNy);
    }
    // phase 3: per z-slab, inverse y then x (V)
    for (int k = 0; k < Nz; k++) {
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasTrans, Nx, Ny, Ny, &one, W + (size_t) k * NxNy, Nx, Vy, Ny, &zero, T, Nx);
        if (cout) {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, Nx, Ny, Nx, &one, Vx, Nx, T, Nx, &zero, cout + (size_t) k * NxNy, Nx);
        } else {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, Nx, Ny, Nx, &one, Vx, Nx, T, Nx, &zero, S, Nx);
            double *o = rout + (size_t) k * NxNy;
            for (int i = 0; i < NxNy; i++) o[i] = creal(S[i]);
        }
    }
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* Blocked real solve (orthogonal Gamma: real eigenvectors), out = V diag V^T in, same 3 phases as kron_cplx_blocked */
/* ---------------------------------------------------------------------------------------------------------------- */
void kron_real_blocked(int Nx, int Ny, int Nz, const double *Vx, const double *Vy, const double *Vz,
    const double *in, const double *diag, double *out, size_t budget)
{
    static void *pW = NULL, *pT = NULL, *pC = NULL;
    static size_t nW = 0, nT = 0, nC = 0;
    const int NxNy = Nx * Ny;
    const size_t Nd = (size_t) NxNy * Nz;
    double *W = grow(&pW, &nW, sizeof(double) * Nd);
    double *T = grow(&pT, &nT, sizeof(double) * NxNy);
    const int R = chunk_rows(budget, 2 * sizeof(double) * (size_t) Nz, NxNy);
    double *C = grow(&pC, &nC, sizeof(double) * (size_t) R * Nz);
    for (int k = 0; k < Nz; k++) {   // phase 1: per z-slab, x then y (forward, V^T)
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, Nx, Ny, Nx, 1.0, Vx, Nx, in + (size_t) k * NxNy, Nx, 0.0, T, Nx);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, Nx, Ny, Ny, 1.0, T, Nx, Vy, Ny, 0.0, W + (size_t) k * NxNy, Nx);
    }
    for (int r0 = 0; r0 < NxNy; r0 += R) {   // phase 2: per row chunk, forward z, kernel, inverse z
        const int r = (R < NxNy - r0) ? R : NxNy - r0;
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, r, Nz, Nz, 1.0, W + r0, NxNy, Vz, Nz, 0.0, C, r);
        for (int k = 0; k < Nz; k++) {
            const double *d = diag + r0 + (size_t) k * NxNy;
            double *c = C + (size_t) k * r;
            for (int i = 0; i < r; i++) c[i] *= d[i];
        }
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, r, Nz, Nz, 1.0, C, r, Vz, Nz, 0.0, W + r0, NxNy);
    }
    for (int k = 0; k < Nz; k++) {   // phase 3: per z-slab, inverse y then x (V)
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, Nx, Ny, Ny, 1.0, W + (size_t) k * NxNy, Nx, Vy, Ny, 0.0, T, Nx);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, Nx, Ny, Nx, 1.0, Vx, Nx, T, Nx, 0.0, out + (size_t) k * NxNy, Nx);
    }
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* Blocked folded solve (Gamma plane-wave basis, two real right-hand sides as one split complex field)                */
/* ---------------------------------------------------------------------------------------------------------------- */
void fold1d_init(FOLD1D *f, int N)
{
    if (f->N == N && f->C) return;
    free(f->C); free(f->S);
    f->N = N; f->h = N / 2; f->ho = (N - 1) / 2;
    int h1 = f->h + 1, ho = f->ho;
    f->C = malloc(sizeof(double) * h1 * h1);
    f->S = malloc(sizeof(double) * (ho > 0 ? ho * ho : 1));
    assert(f->C != NULL && f->S != NULL);
    double sc = 1.0 / sqrt(N);
    for (int m = 0; m < h1; m++)
        for (int j = 0; j < h1; j++) f->C[j + m * h1] = sc * cos(2 * M_PI * (double) (((long) m * j) % N) / N);
    for (int m = 1; m <= ho; m++)
        for (int j = 1; j <= ho; j++) f->S[(j - 1) + (m - 1) * ho] = sc * sin(2 * M_PI * (double) (((long) m * j) % N) / N);
}

/* Y[a, m, b] = sum_j X[a, j, b] (C + s i S)[j, m]; split complex: b < n3/2 real part, b >= n3/2 imaginary part */
static void fstage(const FOLD1D *f, int n1, int n3, double s, const double *X, double *Y,
    double *E, double *O, double *Pc, double *Ps)
{
    const int N = f->N, h = f->h, h1 = h + 1, ho = f->ho, nb = n3 / 2;
    for (int b = 0; b < n3; b++) {
        const double *Xb = X + (size_t) n1 * N * b;
        double *Eb = E + (size_t) n1 * h1 * b, *Ob = O + (size_t) n1 * ho * b;
        memcpy(Eb, Xb, sizeof(double) * n1);
        for (int j = 1; j <= ho; j++) {
            const double *x1 = Xb + (size_t) n1 * j, *x2 = Xb + (size_t) n1 * (N - j);
            double *e = Eb + (size_t) n1 * j, *o = Ob + (size_t) n1 * (j - 1);
            for (int a = 0; a < n1; a++) { e[a] = x1[a] + x2[a]; o[a] = x1[a] - x2[a]; }
        }
        if (N % 2 == 0 && h > 0) memcpy(Eb + (size_t) n1 * h, Xb + (size_t) n1 * h, sizeof(double) * n1);
    }
    if (n1 == 1) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, h1, n3, h1, 1.0, f->C, h1, E, h1, 0.0, Pc, h1);
        if (ho > 0) cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ho, n3, ho, 1.0, f->S, ho, O, ho, 0.0, Ps, ho);
    } else {
        for (int b = 0; b < n3; b++) {
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n1, h1, h1, 1.0, E + (size_t) n1 * h1 * b, n1,
                        f->C, h1, 0.0, Pc + (size_t) n1 * h1 * b, n1);
            if (ho > 0)
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n1, ho, ho, 1.0, O + (size_t) n1 * ho * b, n1,
                            f->S, ho, 0.0, Ps + (size_t) n1 * ho * b, n1);
        }
    }
    for (int b = 0; b < n3; b++) {
        const int c = b / nb, b2 = c == 0 ? b + nb : b - nb;
        const double sg = c == 0 ? -s : s;
        const double *pc = Pc + (size_t) n1 * h1 * b, *ps = Ps + (size_t) n1 * ho * b2;
        double *Yb = Y + (size_t) n1 * N * b;
        memcpy(Yb, pc, sizeof(double) * n1);
        for (int m = 1; m <= ho; m++) {
            const double *p = pc + (size_t) n1 * m, *q = ps + (size_t) n1 * (m - 1);
            double *y1 = Yb + (size_t) n1 * m, *y2 = Yb + (size_t) n1 * (N - m);
            for (int a = 0; a < n1; a++) { y1[a] = p[a] + sg * q[a]; y2[a] = p[a] - sg * q[a]; }
        }
        if (N % 2 == 0 && h > 0) memcpy(Yb + (size_t) n1 * h, pc + (size_t) n1 * h, sizeof(double) * n1);
    }
}

static size_t fbuf(int n1, int N, int n3) { return (size_t) n1 * (N / 2 + 1) * n3; }

void kron_fold_blocked(const FOLD1D F[3], const double *r1, const double *r2, const double *diag,
    double *s1, double *s2, size_t budget)
{
    static void *pW = NULL, *pG = NULL, *pH = NULL, *pCb = NULL, *pDb = NULL, *pE = NULL, *pO = NULL, *pPc = NULL, *pPs = NULL;
    static size_t nW = 0, nG = 0, nH = 0, nCb = 0, nDb = 0, nE = 0, nO = 0, nPc = 0, nPs = 0;
    const int Nx = F[0].N, Ny = F[1].N, Nz = F[2].N, NxNy = Nx * Ny;
    const size_t Nd = (size_t) NxNy * Nz;
    const int R = chunk_rows(budget, 8 * sizeof(double) * (size_t) Nz, NxNy);
    size_t nb = fbuf(1, Nx, 2 * Ny), t;
    if ((t = fbuf(Nx, Ny, 2)) > nb) nb = t;
    if ((t = fbuf(R, Nz, 2)) > nb) nb = t;
    double *Wr = grow(&pW, &nW, sizeof(double) * 2 * Nd), *Wi = Wr + Nd;
    double *G = grow(&pG, &nG, sizeof(double) * 2 * NxNy), *H = grow(&pH, &nH, sizeof(double) * 2 * NxNy);
    double *Cb = grow(&pCb, &nCb, sizeof(double) * 2 * (size_t) R * Nz), *Db = grow(&pDb, &nDb, sizeof(double) * 2 * (size_t) R * Nz);
    double *E = grow(&pE, &nE, sizeof(double) * nb), *O = grow(&pO, &nO, sizeof(double) * nb);
    double *Pc = grow(&pPc, &nPc, sizeof(double) * nb), *Ps = grow(&pPs, &nPs, sizeof(double) * nb);

    // phase 1: per z-slab, forward x then y
    for (int k = 0; k < Nz; k++) {
        memcpy(G, r1 + (size_t) k * NxNy, sizeof(double) * NxNy);
        if (r2) memcpy(G + NxNy, r2 + (size_t) k * NxNy, sizeof(double) * NxNy);
        else memset(G + NxNy, 0, sizeof(double) * NxNy);
        fstage(&F[0], 1, 2 * Ny, -1.0, G, H, E, O, Pc, Ps);
        fstage(&F[1], Nx, 2, -1.0, H, G, E, O, Pc, Ps);
        memcpy(Wr + (size_t) k * NxNy, G, sizeof(double) * NxNy);
        memcpy(Wi + (size_t) k * NxNy, G + NxNy, sizeof(double) * NxNy);
    }
    // phase 2: per row chunk, forward z, kernel, inverse z
    for (int r0 = 0; r0 < NxNy; r0 += R) {
        const int r = (R < NxNy - r0) ? R : NxNy - r0;
        for (int k = 0; k < Nz; k++) {
            memcpy(Cb + (size_t) k * r, Wr + r0 + (size_t) k * NxNy, sizeof(double) * r);
            memcpy(Cb + (size_t) r * Nz + (size_t) k * r, Wi + r0 + (size_t) k * NxNy, sizeof(double) * r);
        }
        fstage(&F[2], r, 2, -1.0, Cb, Db, E, O, Pc, Ps);
        for (int k = 0; k < Nz; k++) {
            const double *d = diag + r0 + (size_t) k * NxNy;
            double *a = Db + (size_t) k * r, *b = Db + (size_t) r * Nz + (size_t) k * r;
            for (int i = 0; i < r; i++) { a[i] *= d[i]; b[i] *= d[i]; }
        }
        fstage(&F[2], r, 2, 1.0, Db, Cb, E, O, Pc, Ps);
        for (int k = 0; k < Nz; k++) {
            memcpy(Wr + r0 + (size_t) k * NxNy, Cb + (size_t) k * r, sizeof(double) * r);
            memcpy(Wi + r0 + (size_t) k * NxNy, Cb + (size_t) r * Nz + (size_t) k * r, sizeof(double) * r);
        }
    }
    // phase 3: per z-slab, inverse y then x
    for (int k = 0; k < Nz; k++) {
        memcpy(G, Wr + (size_t) k * NxNy, sizeof(double) * NxNy);
        memcpy(G + NxNy, Wi + (size_t) k * NxNy, sizeof(double) * NxNy);
        fstage(&F[1], Nx, 2, 1.0, G, H, E, O, Pc, Ps);
        fstage(&F[0], 1, 2 * Ny, 1.0, H, G, E, O, Pc, Ps);
        memcpy(s1 + (size_t) k * NxNy, G, sizeof(double) * NxNy);
        if (s2) memcpy(s2 + (size_t) k * NxNy, G + NxNy, sizeof(double) * NxNy);
    }
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* Unblocked folded solve over the whole grid for P split complex fields, layout [re_1 .. re_P | im_1 .. im_P]       */
/* (used when the fields fit in the cache budget; P > 1 puts several right-hand sides through each stage)           */
/* ---------------------------------------------------------------------------------------------------------------- */
void kron_fold_whole(const FOLD1D F[3], int P, const double *in, const double *diag, double *out)
{
    static void *pA = NULL, *pE = NULL, *pO = NULL, *pPc = NULL, *pPs = NULL;
    static size_t nA = 0, nE = 0, nO = 0, nPc = 0, nPs = 0;
    const int Nx = F[0].N, Ny = F[1].N, Nz = F[2].N, NxNy = Nx * Ny;
    const size_t Nd = (size_t) NxNy * Nz;
    size_t nb = fbuf(1, Nx, 2 * Ny * Nz * P), t;
    if ((t = fbuf(Nx, Ny, 2 * Nz * P)) > nb) nb = t;
    if ((t = fbuf(NxNy, Nz, 2 * P)) > nb) nb = t;
    double *A = grow(&pA, &nA, sizeof(double) * 2 * (size_t) P * Nd);
    double *E = grow(&pE, &nE, sizeof(double) * nb), *O = grow(&pO, &nO, sizeof(double) * nb);
    double *Pc = grow(&pPc, &nPc, sizeof(double) * nb), *Ps = grow(&pPs, &nPs, sizeof(double) * nb);
    fstage(&F[0], 1, 2 * Ny * Nz * P, -1.0, in, A, E, O, Pc, Ps);
    fstage(&F[1], Nx, 2 * Nz * P, -1.0, A, out, E, O, Pc, Ps);
    fstage(&F[2], NxNy, 2 * P, -1.0, out, A, E, O, Pc, Ps);
    for (int b = 0; b < 2 * P; b++) { double *a = A + (size_t) b * Nd; for (size_t i = 0; i < Nd; i++) a[i] *= diag[i]; }
    fstage(&F[2], NxNy, 2 * P, 1.0, A, out, E, O, Pc, Ps);
    fstage(&F[1], Nx, 2 * Nz * P, 1.0, out, A, E, O, Pc, Ps);
    fstage(&F[0], 1, 2 * Ny * Nz * P, 1.0, A, out, E, O, Pc, Ps);
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* Dirichlet (isolated) fold: the 1D Dirichlet FD Laplacian is centrosymmetric, so each eigenvector is symmetric or  */
/* antisymmetric about the centre: V[N-1-j,m] = +-V[j,m]. Even and odd eigenvectors act on half-length sums/diffs.  */
/* The transformed index is permuted: even modes first, then odd modes (perm[] gives the original eigen index).     */
/* ---------------------------------------------------------------------------------------------------------------- */
int dfold1d_init(DFOLD1D *f, int N, const double *V)
{
    f->N = N; f->H = N / 2; f->odd = N % 2;
    const int He = f->H + f->odd, H = f->H;
    int *cls = malloc(sizeof(int) * N);
    f->ne = f->no = 0;
    for (int m = 0; m < N; m++) {
        double se = 0, so = 0, sc = 0;
        for (int j = 0; j < N; j++) {
            double a = V[j + (size_t) m * N], b = V[N - 1 - j + (size_t) m * N];
            if (fabs(a - b) > se) se = fabs(a - b);
            if (fabs(a + b) > so) so = fabs(a + b);
            if (fabs(a) > sc) sc = fabs(a);
        }
        if (se <= 1e-10 * sc) { cls[m] = 0; f->ne++; }
        else if (so <= 1e-10 * sc) { cls[m] = 1; f->no++; }
        else { free(cls); return 0; }          // not centrosymmetric (e.g. a degenerate pair mixed): caller keeps the original path
    }
    if (f->ne != He || f->no != H) { free(cls); return 0; }
    f->Ve = malloc(sizeof(double) * (size_t) He * f->ne);
    f->Vo = malloc(sizeof(double) * (size_t) (H > 0 ? H : 1) * (f->no > 0 ? f->no : 1));
    f->perm = malloc(sizeof(int) * N);
    int e = 0, o = 0;
    for (int m = 0; m < N; m++) {
        if (cls[m] == 0) {
            for (int j = 0; j < He; j++) f->Ve[j + (size_t) He * e] = V[j + (size_t) m * N];
            f->perm[e++] = m;
        } else {
            for (int j = 0; j < H; j++) f->Vo[j + (size_t) H * o] = V[j + (size_t) m * N];
            f->perm[f->ne + o++] = m;
        }
    }
    free(cls);
    return 1;
}

/* Y = V^T X (forward, output in permuted order) or X = V Y (inverse, input in permuted order) along the middle index of
   the layout (n1, N, n3); buffers E, O, Pe, Po of n1 * (N/2 + 1) * n3 doubles */
static void dstage(const DFOLD1D *f, int n1, int n3, int forward, const double *X, double *Y,
    double *E, double *O, double *Pe, double *Po)
{
    const int N = f->N, H = f->H, He = H + f->odd, ne = f->ne, no = f->no;
    if (forward) {
        for (int b = 0; b < n3; b++) {
            const double *Xb = X + (size_t) n1 * N * b;
            double *Eb = E + (size_t) n1 * He * b, *Ob = O + (size_t) n1 * H * b;
            for (int j = 0; j < H; j++) {
                const double *x1 = Xb + (size_t) n1 * j, *x2 = Xb + (size_t) n1 * (N - 1 - j);
                double *e = Eb + (size_t) n1 * j, *o = Ob + (size_t) n1 * j;
                for (int a = 0; a < n1; a++) { e[a] = x1[a] + x2[a]; o[a] = x1[a] - x2[a]; }
            }
            if (f->odd) memcpy(Eb + (size_t) n1 * H, Xb + (size_t) n1 * H, sizeof(double) * n1);
        }
        if (n1 == 1) {
            cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, ne, n3, He, 1.0, f->Ve, He, E, He, 0.0, Y, N);
            if (no > 0) cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, no, n3, H, 1.0, f->Vo, H, O, H, 0.0, Y + ne, N);
        } else {
            for (int b = 0; b < n3; b++) {
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n1, ne, He, 1.0, E + (size_t) n1 * He * b, n1,
                            f->Ve, He, 0.0, Y + (size_t) n1 * N * b, n1);
                if (no > 0)
                    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n1, no, H, 1.0, O + (size_t) n1 * H * b, n1,
                                f->Vo, H, 0.0, Y + (size_t) n1 * N * b + (size_t) n1 * ne, n1);
            }
        }
    } else {
        if (n1 == 1) {
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, He, n3, ne, 1.0, f->Ve, He, X, N, 0.0, Pe, He);
            if (no > 0) cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, H, n3, no, 1.0, f->Vo, H, X + ne, N, 0.0, Po, H);
        } else {
            for (int b = 0; b < n3; b++) {
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, n1, He, ne, 1.0, X + (size_t) n1 * N * b, n1,
                            f->Ve, He, 0.0, Pe + (size_t) n1 * He * b, n1);
                if (no > 0)
                    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, n1, H, no, 1.0, X + (size_t) n1 * N * b + (size_t) n1 * ne, n1,
                                f->Vo, H, 0.0, Po + (size_t) n1 * H * b, n1);
            }
        }
        for (int b = 0; b < n3; b++) {
            const double *pe = Pe + (size_t) n1 * He * b, *po = Po + (size_t) n1 * H * b;
            double *Yb = Y + (size_t) n1 * N * b;
            for (int j = 0; j < H; j++) {
                const double *p = pe + (size_t) n1 * j, *q = po + (size_t) n1 * j;
                double *y1 = Yb + (size_t) n1 * j, *y2 = Yb + (size_t) n1 * (N - 1 - j);
                if (no > 0) for (int a = 0; a < n1; a++) { y1[a] = p[a] + q[a]; y2[a] = p[a] - q[a]; }
                else for (int a = 0; a < n1; a++) { y1[a] = p[a]; y2[a] = p[a]; }
            }
            if (f->odd) memcpy(Yb + (size_t) n1 * H, pe + (size_t) n1 * H, sizeof(double) * n1);
        }
    }
}

/* out = V diag V^T in for a real field with Dirichlet folded transforms; Kp = kernel in permuted (even|odd) order.
   Whole-grid stages if the field fits the budget, else blocked (z-slabs / row chunks) as in kron_fold_blocked. */
void dfold_solve(const DFOLD1D D[3], const double *in, const double *Kp, double *out, size_t budget)
{
    static void *pA = NULL, *pB = NULL, *pE = NULL, *pO = NULL, *pPe = NULL, *pPo = NULL, *pC = NULL, *pC2 = NULL;
    static size_t nA = 0, nB = 0, nE = 0, nO = 0, nPe = 0, nPo = 0, nC = 0, nC2 = 0;
    const int Nx = D[0].N, Ny = D[1].N, Nz = D[2].N, NxNy = Nx * Ny;
    const size_t Nd = (size_t) NxNy * Nz;
    if (8 * Nd <= budget) {
        size_t nb = (size_t) (Nx / 2 + 1) * Ny * Nz, t;
        if ((t = (size_t) Nx * (Ny / 2 + 1) * Nz) > nb) nb = t;
        if ((t = (size_t) NxNy * (Nz / 2 + 1)) > nb) nb = t;
        double *A = grow(&pA, &nA, sizeof(double) * Nd);
        double *E = grow(&pE, &nE, sizeof(double) * nb), *O = grow(&pO, &nO, sizeof(double) * nb);
        double *Pe = grow(&pPe, &nPe, sizeof(double) * nb), *Po = grow(&pPo, &nPo, sizeof(double) * nb);
        dstage(&D[0], 1, Ny * Nz, 1, in, A, E, O, Pe, Po);
        dstage(&D[1], Nx, Nz, 1, A, out, E, O, Pe, Po);
        dstage(&D[2], NxNy, 1, 1, out, A, E, O, Pe, Po);
        for (size_t i = 0; i < Nd; i++) A[i] *= Kp[i];
        dstage(&D[2], NxNy, 1, 0, A, out, E, O, Pe, Po);
        dstage(&D[1], Nx, Nz, 0, out, A, E, O, Pe, Po);
        dstage(&D[0], 1, Ny * Nz, 0, A, out, E, O, Pe, Po);
        return;
    }
    const int R = chunk_rows(budget, 4 * sizeof(double) * (size_t) Nz, NxNy);
    size_t nb = (size_t) (Nx / 2 + 1) * Ny, t;
    if ((t = (size_t) Nx * (Ny / 2 + 1)) > nb) nb = t;
    if ((t = (size_t) R * (Nz / 2 + 1)) > nb) nb = t;
    double *W = grow(&pA, &nA, sizeof(double) * Nd), *S = grow(&pB, &nB, sizeof(double) * 2 * (size_t) NxNy);
    double *E = grow(&pE, &nE, sizeof(double) * nb), *O = grow(&pO, &nO, sizeof(double) * nb);
    double *Pe = grow(&pPe, &nPe, sizeof(double) * nb), *Po = grow(&pPo, &nPo, sizeof(double) * nb);
    double *C = grow(&pC, &nC, sizeof(double) * (size_t) R * Nz), *C2 = grow(&pC2, &nC2, sizeof(double) * (size_t) R * Nz);
    for (int k = 0; k < Nz; k++) {                       // phase 1: per z-slab, x then y
        dstage(&D[0], 1, Ny, 1, in + (size_t) k * NxNy, S, E, O, Pe, Po);
        dstage(&D[1], Nx, 1, 1, S, W + (size_t) k * NxNy, E, O, Pe, Po);
    }
    for (int r0 = 0; r0 < NxNy; r0 += R) {               // phase 2: per row chunk, z forward, kernel, z inverse
        const int r = (R < NxNy - r0) ? R : NxNy - r0;
        for (int k = 0; k < Nz; k++) memcpy(C + (size_t) k * r, W + r0 + (size_t) k * NxNy, sizeof(double) * r);
        dstage(&D[2], r, 1, 1, C, C2, E, O, Pe, Po);
        for (int k = 0; k < Nz; k++) { const double *kp = Kp + r0 + (size_t) k * NxNy; double *c = C2 + (size_t) k * r; for (int i = 0; i < r; i++) c[i] *= kp[i]; }
        dstage(&D[2], r, 1, 0, C2, C, E, O, Pe, Po);
        for (int k = 0; k < Nz; k++) memcpy(W + r0 + (size_t) k * NxNy, C + (size_t) k * r, sizeof(double) * r);
    }
    for (int k = 0; k < Nz; k++) {                       // phase 3: per z-slab, y then x inverse
        dstage(&D[1], Nx, 1, 0, W + (size_t) k * NxNy, S, E, O, Pe, Po);
        dstage(&D[0], 1, Ny, 0, S, out + (size_t) k * NxNy, E, O, Pe, Po);
    }
}
