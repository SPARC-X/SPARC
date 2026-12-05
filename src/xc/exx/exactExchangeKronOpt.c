/**
 * @file    exactExchangeKronOpt.c
 * @brief   Faster paths of the exact-exchange KRON method:
 *          - Gamma point, non-orthogonal cells (plane-wave basis): two real right-hand sides per complex solve with
 *            folded half-size real transforms, cache-blocked when one field exceeds the cache budget;
 *          - isolated systems (Dirichlet): folded transforms of the centrosymmetric 1D eigenvectors, and the multipole
 *            correction from Cartesian moments and a boundary matrix built once;
 *          - non-ACE energy and stress from rho_hat = V^H rho only (no inverse transform, no gradients);
 *          - k-point ACE build: each pair solve also gives the partner pair (the kernel is even in k - q), with the
 *            pair blocks balanced over the k-point groups.
 *          Every path checks that it is exact for the case at hand; otherwise the original code runs.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <assert.h>
#include <mpi.h>
#ifdef USE_MKL
    #include <mkl.h>
#else
    #include <cblas.h>
    #include <lapacke.h>
#endif
#include "isddft.h"
#include "kroneckerLaplacian.h"
#include "electrostatics.h"
#include "exactExchange.h"
#include "exactExchangeKpt.h"
#include "tools.h"
#include "exactExchangeKronKernels.h"
#include "exactExchangeKronOpt.h"

static void *grow(void **p, size_t *have, size_t need)
{
    if (need > *have) { free(*p); *p = malloc(need); assert(*p != NULL); *have = need; }
    return *p;
}

/* 1D basis check: V[j,m] = exp(i (2 pi m j / N + theta0 j)) / sqrt(N) in index order; gamma: theta0 = 0 */
static int pw1d_ok(int N, const double _Complex *V, int gamma)
{
    if (V == NULL) return 0;
    const double th0 = N > 1 ? carg(V[1]) : 0, sc = 1.0 / sqrt(N);
    if (gamma && fabs(th0) > 1e-12) return 0;
    for (int m = 0; m < N; m++)
        for (int j = 0; j < N; j++) {
            const double ph = 2 * M_PI * (double) (((long) m * j) % N) / N + th0 * j;
            if (cabs(V[j + (size_t) m * N] - sc * (cos(ph) + I * sin(ph))) > 1e-10) return 0;
        }
    return 1;
}

/* ------------------------------------------------------------------------------------------------------------------ */
/* Gamma point, plane-wave basis: folded solve, two real right-hand sides per complex field                          */
/* ------------------------------------------------------------------------------------------------------------------ */
int pois_kron_gamma_fold(KRON_LAP *kl, double *rhs, double *pois_const, int ncol, double *sol)
{
    static const KRON_LAP *kl_checked = NULL;
    static int Nchk[3] = {0, 0, 0}, ok = 0;
    if (kl != kl_checked || Nchk[0] != kl->Nx || Nchk[1] != kl->Ny || Nchk[2] != kl->Nz) {
        kl_checked = kl; Nchk[0] = kl->Nx; Nchk[1] = kl->Ny; Nchk[2] = kl->Nz;
        ok = pw1d_ok(kl->Nx, kl->Vx_kpt, 1) && pw1d_ok(kl->Ny, kl->Vy_kpt, 1) && pw1d_ok(kl->Nz, kl->Vz_kpt, 1);
    }
    if (!ok) return 0;
    static FOLD1D F[3];
    static void *ptmp = NULL; static size_t ntmp = 0;
    const int Nx = kl->Nx, Ny = kl->Ny, Nz = kl->Nz;
    const size_t Nd = (size_t) Nx * Ny * Nz, bud = exx_cache_budget();
    fold1d_init(&F[0], Nx); fold1d_init(&F[1], Ny); fold1d_init(&F[2], Nz);
    for (int c0 = 0; c0 < ncol; c0 += 2) {
        const int two = (c0 + 1 < ncol);
        double *r1 = rhs + (size_t) c0 * Nd, *s1 = sol + (size_t) c0 * Nd;
        if (16 * Nd > bud) {
            kron_fold_blocked(F, r1, two ? r1 + Nd : NULL, pois_const, s1, two ? s1 + Nd : NULL, bud);
        } else if (two) {
            kron_fold_whole(F, 1, r1, pois_const, s1);             // [re | im] = the two columns, contiguous
        } else {
            double *in = grow(&ptmp, &ntmp, sizeof(double) * 4 * Nd), *out = in + 2 * Nd;
            memcpy(in, r1, sizeof(double) * Nd);
            memset(in + Nd, 0, sizeof(double) * Nd);
            kron_fold_whole(F, 1, in, pois_const, out);
            memcpy(s1, out, sizeof(double) * Nd);
        }
    }
    return 1;
}

/* ------------------------------------------------------------------------------------------------------------------ */
/* Isolated systems: fast multipole correction                                                                       */
/*   r^l Y_lm is a polynomial of degree l in the grid coordinates, so Q_lm = dV sum_abc coef[lm][abc] M_abc with the   */
/*   Cartesian moments M_abc = sum rho u^a v^b w^c (a+b+c <= 6), contracted along x, y, z (one pass, one dgemm for all */
/*   columns); coef is fitted once and checked on other grid points. The correction is linear in Q: d = C Q with     */
/*   C (boundary points x 49) built once from the original boundary formula, applied only on the 6 boundary layers.  */
/*   Setup order fit -> free the grid-sized Y_lm and r arrays -> build C -> free the boundary arrays (memory).        */
/*   If the fit check fails, the original routine is used.                                                            */
/* ------------------------------------------------------------------------------------------------------------------ */
#define MP_LMAX 6
#define MP_NLM ((MP_LMAX + 1) * (MP_LMAX + 1))
#define MP_NP (MP_LMAX + 1)

static struct { int state, Nx, Ny, Nz, FDn, nmono, ncor; double dx, dy, dz; int *ma, *mb, *mc, *cidx;
                double *Up, *Vp, *Wp, *coef, *C; } MP;

static void mp_free(void)
{
    free(MP.ma); free(MP.mb); free(MP.mc); free(MP.cidx); free(MP.Up); free(MP.Vp); free(MP.Wp); free(MP.coef); free(MP.C);
    memset(&MP, 0, sizeof(MP));
}

static int mp_init(SPARC_OBJ *pSPARC, MPEXP_OBJ *MpExp, int Nx, int Ny, int Nz)
{
    const int Nd = Nx * Ny * Nz, NLM = MP_NLM, NP = MP_NP;
    const double dx = pSPARC->delta_x, dy = pSPARC->delta_y, dz = pSPARC->delta_z;
    const double Lx = (Nx - 1) * dx, Ly = (Ny - 1) * dy, Lz = (Nz - 1) * dz;
    const double Lm = fmax(Lx, fmax(Ly, Lz)), s = Lm > 0 ? 2.0 / Lm : 1.0;   // scaled coordinates in [-1, 1]
    MP.Nx = Nx; MP.Ny = Ny; MP.Nz = Nz; MP.FDn = pSPARC->order / 2; MP.dx = dx; MP.dy = dy; MP.dz = dz;   // grid key, also on failure
    if (MpExp->Ylm == NULL || MpExp->r_pos_r == NULL || MpExp->Ylm[0] == NULL) return 0;
    MP.Up = malloc(sizeof(double) * NP * Nx); MP.Vp = malloc(sizeof(double) * NP * Ny); MP.Wp = malloc(sizeof(double) * NP * Nz);
    for (int i = 0; i < Nx; i++) { double u = s * (i * dx - Lx / 2), t = 1; for (int a = 0; a < NP; a++) { MP.Up[a + NP * i] = t; t *= u; } }
    for (int j = 0; j < Ny; j++) { double u = s * (j * dy - Ly / 2), t = 1; for (int a = 0; a < NP; a++) { MP.Vp[a + NP * j] = t; t *= u; } }
    for (int k = 0; k < Nz; k++) { double u = s * (k * dz - Lz / 2), t = 1; for (int a = 0; a < NP; a++) { MP.Wp[a + NP * k] = t; t *= u; } }
    MP.nmono = 0;
    MP.ma = malloc(sizeof(int) * 84); MP.mb = malloc(sizeof(int) * 84); MP.mc = malloc(sizeof(int) * 84);
    for (int c = 0; c <= MP_LMAX; c++) for (int b = 0; b + c <= MP_LMAX; b++) for (int a = 0; a + b + c <= MP_LMAX; a++) {
        MP.ma[MP.nmono] = a; MP.mb[MP.nmono] = b; MP.mc[MP.nmono] = c; MP.nmono++;
    }
    const int nm = MP.nmono;
    // fit r^l Y_lm on npts grid points (fixed pseudo-random sample), then check on other points
    const int npts = Nd < 3000 ? Nd : 3000;
    double *A = malloc(sizeof(double) * npts * nm), *B = malloc(sizeof(double) * npts * NLM);
    int *pts = malloc(sizeof(int) * npts);
    unsigned long seed = 12345;
    for (int q = 0; q < npts; q++) { seed = seed * 6364136223846793005UL + 1442695040888963407UL; pts[q] = (Nd < 3000) ? q : (int) ((seed >> 33) % Nd); }
    for (int q = 0; q < npts; q++) {
        int p = pts[q], i = p % Nx, j = (p / Nx) % Ny, k = p / (Nx * Ny);
        for (int t = 0; t < nm; t++) A[q + npts * t] = MP.Up[MP.ma[t] + NP * i] * MP.Vp[MP.mb[t] + NP * j] * MP.Wp[MP.mc[t] + NP * k];
        int idx = 0; double rl = 1;
        for (int l = 0; l <= MP_LMAX; l++) { for (int m = -l; m <= l; m++) { B[q + npts * idx] = rl * MpExp->Ylm[idx][p]; idx++; } rl *= MpExp->r_pos_r[p]; }
    }
    double *A0 = malloc(sizeof(double) * npts * nm), *B0 = malloc(sizeof(double) * npts * NLM);
    memcpy(A0, A, sizeof(double) * npts * nm); memcpy(B0, B, sizeof(double) * npts * NLM);
    const int info = LAPACKE_dgels(LAPACK_COL_MAJOR, 'N', npts, nm, NLM, A, npts, B, npts);   // B(1:nm, :) = coefficients
    MP.coef = malloc(sizeof(double) * NLM * nm);                                               // coef[lm + NLM * t]
    for (int lm = 0; lm < NLM; lm++) for (int t = 0; t < nm; t++) MP.coef[lm + NLM * t] = B[t + npts * lm];
    double err = 0, bmax = 0;
    for (int q = 0; q < npts; q++) for (int lm = 0; lm < NLM; lm++) {
        double v = 0; for (int t = 0; t < nm; t++) v += A0[q + npts * t] * MP.coef[lm + NLM * t];
        if (fabs(v - B0[q + npts * lm]) > err) err = fabs(v - B0[q + npts * lm]);
        if (fabs(B0[q + npts * lm]) > bmax) bmax = fabs(B0[q + npts * lm]);
    }
    for (int p = 3; p < Nd; p += 7) {   // check on every 7th grid point (independent of the fit sample)
        int i = p % Nx, j = (p / Nx) % Ny, k = p / (Nx * Ny), idx = 0; double rl = 1;
        for (int l = 0; l <= MP_LMAX; l++) {
            for (int m = -l; m <= l; m++) {
                double v = 0;
                for (int t = 0; t < nm; t++) v += MP.coef[idx + NLM * t] * MP.Up[MP.ma[t] + NP * i] * MP.Vp[MP.mb[t] + NP * j] * MP.Wp[MP.mc[t] + NP * k];
                const double ref = rl * MpExp->Ylm[idx][p];
                if (fabs(v - ref) > err) err = fabs(v - ref);
                if (fabs(ref) > bmax) bmax = fabs(ref);
                idx++;
            }
            rl *= MpExp->r_pos_r[p];
        }
    }
    free(A); free(B); free(A0); free(B0); free(pts);
    if (!((info == 0) && (err <= 1e-10 * bmax))) return 0;           // keep the original routine (it needs Y_lm)
    // the grid-sized Y_lm and r arrays are no longer needed
    for (int lm = 0; lm < NLM; lm++) { free(MpExp->Ylm[lm]); MpExp->Ylm[lm] = NULL; }
    free(MpExp->r_pos_r); MpExp->r_pos_r = NULL;
    // correction matrix on the 6 boundary layers
    const int FDn = pSPARC->order / 2;
    MP.cidx = malloc(sizeof(int) * Nd); MP.ncor = 0;
    for (int k = 0; k < Nz; k++) for (int j = 0; j < Ny; j++) for (int i = 0; i < Nx; i++)
        if (i < FDn || i >= Nx - FDn || j < FDn || j >= Ny - FDn || k < FDn || k >= Nz - FDn) MP.cidx[MP.ncor++] = i + Nx * (j + Ny * k);
    MP.C = calloc((size_t) MP.ncor * NLM, sizeof(double));
    int *pos = malloc(sizeof(int) * Nd);                                // grid point -> correction row
    assert(MP.C != NULL && pos != NULL);
    for (int p = 0; p < Nd; p++) pos[p] = -1;
    for (int p = 0; p < MP.ncor; p++) pos[MP.cidx[p]] = p;
    const int Vf[6][6] = {{0, FDn - 1, 0, Ny - 1, 0, Nz - 1}, {Nx - FDn, Nx - 1, 0, Ny - 1, 0, Nz - 1}, {0, Nx - 1, 0, FDn - 1, 0, Nz - 1},
                          {0, Nx - 1, Ny - FDn, Ny - 1, 0, Nz - 1}, {0, Nx - 1, 0, Ny - 1, 0, FDn - 1}, {0, Nx - 1, 0, Ny - 1, Nz - FDn, Nz - 1}};
    for (int f = 0; f < 6; f++) {   // per face: A_lm at each halo point (all 49 moments), scattered into C as the original stencil does
        int is = Vf[f][0], ie = Vf[f][1], js = Vf[f][2], je = Vf[f][3], ks = Vf[f][4], ke = Vf[f][5];
        int isp = is, iep = ie, jsp = js, jep = je, ksp = ks, kep = ke;
        switch (f) {
            case 0: isp = is - FDn; iep = -1; break;  case 1: isp = Nx; iep = ie + FDn; break;
            case 2: jsp = js - FDn; jep = -1; break;  case 3: jsp = Ny; jep = je + FDn; break;
            case 4: ksp = ks - FDn; kep = -1; break;  case 5: ksp = Nz; kep = ke + FDn; break;
        }
        const int nxp = iep - isp + 1, nyp = jep - jsp + 1, nzp = kep - ksp + 1, ndp = nxp * nyp * nzp;
        double *Aphi = malloc(sizeof(double) * (size_t) ndp * NLM);       // Aphi[pt * NLM + lm]
        const double *r = MpExp->r_pos_r_aug[f]; double **Y = MpExp->Ylm_aug[f];
        for (int q = 0; q < ndp; q++) {
            double rp = 1.0; int idx = 0;
            for (int l = 0; l <= MP_LMAX; l++) {
                rp *= r[q];
                const double c = 1.0 / ((2 * l + 1) * rp);
                for (int m = -l; m <= l; m++, idx++) Aphi[(size_t) q * NLM + idx] = c * Y[idx][q];
            }
        }
        for (int k = ks; k <= ke; k++) for (int j = js; j <= je; j++) for (int i = is; i <= ie; i++) {
            const int row = pos[i + Nx * (j + Ny * k)], ip = i - isp, jp = j - jsp, kp = k - ksp;
            for (int p = 1; p <= FDn; p++) {
                int q = -1; double w = 0;
                switch (f) {
                    case 0: if (i - p < 0)   { q = (kp * nyp + jp) * nxp + ip - p; w = pSPARC->D2_stencil_coeffs_x[p]; } break;
                    case 1: if (i + p >= Nx) { q = (kp * nyp + jp) * nxp + ip + p; w = pSPARC->D2_stencil_coeffs_x[p]; } break;
                    case 2: if (j - p < 0)   { q = (kp * nyp + jp - p) * nxp + ip; w = pSPARC->D2_stencil_coeffs_y[p]; } break;
                    case 3: if (j + p >= Ny) { q = (kp * nyp + jp + p) * nxp + ip; w = pSPARC->D2_stencil_coeffs_y[p]; } break;
                    case 4: if (k - p < 0)   { q = ((kp - p) * nyp + jp) * nxp + ip; w = pSPARC->D2_stencil_coeffs_z[p]; } break;
                    case 5: if (k + p >= Nz) { q = ((kp + p) * nyp + jp) * nxp + ip; w = pSPARC->D2_stencil_coeffs_z[p]; } break;
                }
                if (q >= 0) for (int lm = 0; lm < NLM; lm++) MP.C[row + (size_t) MP.ncor * lm] -= w * Aphi[(size_t) q * NLM + lm];
            }
        }
        free(Aphi);
    }
    free(pos);
    for (int f = 0; f < 6; f++) {   // the boundary Y_lm and r arrays are folded into C
        if (MpExp->nd_cor[f] <= 0) continue;
        free(MpExp->r_pos_r_aug[f]); MpExp->r_pos_r_aug[f] = NULL;
        for (int lm = 0; lm < NLM; lm++) { free(MpExp->Ylm_aug[f][lm]); MpExp->Ylm_aug[f][lm] = NULL; }
    }
    return 1;
}

/* boundary correction of every column: dcor (ncor x ncol) for rhs_ = scale * rhs */
static void mp_apply(SPARC_OBJ *pSPARC, const double *rhs, int ncol, double scale, double *dcor)
{
    const int Nx = MP.Nx, Ny = MP.Ny, Nz = MP.Nz, NyNz = Ny * Nz, nm = MP.nmono, NLM = MP_NLM, NP = MP_NP;
    double *T1 = malloc(sizeof(double) * NP * NyNz * (size_t) ncol), *T2 = malloc(sizeof(double) * NP * NP * Nz);
    double *M = malloc(sizeof(double) * NP * NP * NP), *Q = malloc(sizeof(double) * NLM * ncol), *m84 = malloc(sizeof(double) * nm);
    assert(T1 && T2 && M && Q && m84);
    // x contraction for all columns at once: T1 (7 x Ny Nz ncol) = Up (7 x Nx) rhs (Nx x Ny Nz ncol)
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, NP, NyNz * ncol, Nx, 1.0, MP.Up, NP, rhs, Nx, 0.0, T1, NP);
    for (int n = 0; n < ncol; n++) {
        const double *t1 = T1 + (size_t) NP * NyNz * n;
        for (int k = 0; k < Nz; k++)            // y contraction: T2[a + 7 b + 49 k] = sum_j T1[a, j, k] v_j^b
            for (int b = 0; b < NP; b++)
                for (int a = 0; a < NP; a++) {
                    double sacc = 0;
                    for (int j = 0; j < Ny; j++) sacc += t1[a + NP * (j + Ny * k)] * MP.Vp[b + NP * j];
                    T2[a + NP * b + NP * NP * k] = sacc;
                }
        // z contraction: M (49 x 7) = T2 (49 x Nz) Wp^T (Nz x 7)
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, NP * NP, NP, Nz, 1.0, T2, NP * NP, MP.Wp, NP, 0.0, M, NP * NP);
        for (int t = 0; t < nm; t++) m84[t] = M[MP.ma[t] + NP * MP.mb[t] + NP * NP * MP.mc[t]];
        cblas_dgemv(CblasColMajor, CblasNoTrans, NLM, nm, scale * pSPARC->dV, MP.coef, NLM, m84, 1, 0.0, Q + NLM * n, 1);
    }
    // correction on the boundary layers for all columns: dcor = C (ncor x 49) Q (49 x ncol)
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, MP.ncor, ncol, NLM, 1.0, MP.C, MP.ncor, Q, NLM, 0.0, dcor, MP.ncor);
    free(T1); free(T2); free(M); free(Q); free(m84);
}

/* ------------------------------------------------------------------------------------------------------------------ */
/* Isolated systems: Dirichlet KRON solve                                                                             */
/* ------------------------------------------------------------------------------------------------------------------ */
static void dirichlet_transform(KRON_LAP *kl, const DFOLD1D *D, const double *Kp, const double *in, double *out)
{
    const size_t Nd = (size_t) kl->Nx * kl->Ny * kl->Nz, bud = exx_cache_budget();
    if (D != NULL) dfold_solve(D, in, Kp, out, bud);
    else if (8 * Nd > bud) kron_real_blocked(kl->Nx, kl->Ny, kl->Nz, kl->Vx, kl->Vy, kl->Vz, in, kl->inv_eig, out, bud);
    else LAP_KRON(kl->Nx, kl->Ny, kl->Nz, kl->Vx, kl->Vy, kl->Vz, (double *) in, kl->inv_eig, out);
}

void pois_kron_dirichlet(SPARC_OBJ *pSPARC, KRON_LAP *kl, double *rhs, int ncol, double *sol)
{
    static DFOLD1D D[3];
    static double *Kp = NULL;
    static int dok = 0, Nset[3] = {0, 0, 0};
    static const KRON_LAP *kl_set = NULL;
    const int Nx = kl->Nx, Ny = kl->Ny, Nz = kl->Nz, Nd = Nx * Ny * Nz;
    if (kl != kl_set || Nset[0] != Nx || Nset[1] != Ny || Nset[2] != Nz) {   // (re)build the Dirichlet fold
        kl_set = kl; Nset[0] = Nx; Nset[1] = Ny; Nset[2] = Nz;
        for (int a = 0; a < 3; a++) { free(D[a].Ve); free(D[a].Vo); free(D[a].perm); D[a].Ve = D[a].Vo = NULL; D[a].perm = NULL; }
        free(Kp); Kp = NULL;
        dok = dfold1d_init(&D[0], Nx, kl->Vx) && dfold1d_init(&D[1], Ny, kl->Vy) && dfold1d_init(&D[2], Nz, kl->Vz);
        if (dok) {
            Kp = (double *) malloc(sizeof(double) * Nd);
            assert(Kp != NULL);
            for (int k = 0; k < Nz; k++)
                for (int j = 0; j < Ny; j++)
                    for (int i = 0; i < Nx; i++)
                        Kp[i + Nx * (j + Ny * k)] = kl->inv_eig[D[0].perm[i] + Nx * (D[1].perm[j] + Ny * D[2].perm[k])];
        }
    }
    const DFOLD1D *Dp = dok ? D : NULL;
    double *rhs_ = (double *) malloc(sizeof(double) * Nd);
    assert(rhs_ != NULL);
    // fast multipole correction, (re)built when the grid changes
    if (MP.state != 0 && (MP.Nx != Nx || MP.Ny != Ny || MP.Nz != Nz || MP.FDn != pSPARC->order / 2 ||
        MP.dx != pSPARC->delta_x || MP.dy != pSPARC->delta_y || MP.dz != pSPARC->delta_z)) mp_free();
    if (MP.state == 0) MP.state = mp_init(pSPARC, pSPARC->MpExp_exx, Nx, Ny, Nz) ? 1 : -1;
    if (MP.state > 0) {
        double *dcor = (double *) malloc(sizeof(double) * (size_t) MP.ncor * ncol);
        assert(dcor != NULL);
        mp_apply(pSPARC, rhs, ncol, -4 * M_PI, dcor);
        for (int n = 0; n < ncol; n++) {
            for (int i = 0; i < Nd; i++) rhs_[i] = -4 * M_PI * rhs[i + (size_t) n * Nd];
            for (int p = 0; p < MP.ncor; p++) rhs_[MP.cidx[p]] -= dcor[p + (size_t) MP.ncor * n];
            dirichlet_transform(kl, Dp, Kp, rhs_, sol + (size_t) n * Nd);
        }
        free(dcor);
    } else {   // original multipole routine
        double *d_cor = (double *) malloc(sizeof(double) * Nd);
        assert(d_cor != NULL);
        int DMVertices[6] = {0, pSPARC->Nx - 1, 0, pSPARC->Ny - 1, 0, pSPARC->Nz - 1};
        for (int n = 0; n < ncol; n++) {
            for (int i = 0; i < Nd; i++) rhs_[i] = -4 * M_PI * rhs[i + (size_t) n * Nd];
            apply_multipole_expansion(pSPARC, pSPARC->MpExp_exx, pSPARC->Nx, pSPARC->Ny, pSPARC->Nz, pSPARC->Nx, pSPARC->Ny,
                                      pSPARC->Nz, DMVertices, rhs_, d_cor, MPI_COMM_SELF);
            for (int i = 0; i < Nd; i++) rhs_[i] -= d_cor[i];
            dirichlet_transform(kl, Dp, Kp, rhs_, sol + (size_t) n * Nd);
        }
        free(d_cor);
    }
    free(rhs_);
}

/* ------------------------------------------------------------------------------------------------------------------ */
/* Energy and stress from rho_hat = V^H rho only                                                                      */
/*   energy:  sum_grid conj(rho) phi          = sum_m K_m |rho_hat_m|^2          (any eigenbasis)                      */
/*   stress:  sum_grid conj(D_a rho) D_b phi  = sum_m 4 s_a s_b K_m |rho_hat_m|^2,  s_a = sum_p D1_a(p) sin(p theta_a)  */
/*            (plane-wave basis in index order: theta_m = 2 pi m / N + theta0)                                          */
/*   stress2: sum_grid conj(rho) phi2         = sum_m K2_m |rho_hat_m|^2                                               */
/* ------------------------------------------------------------------------------------------------------------------ */
int exx_half_ok(const SPARC_OBJ *pSPARC)
{
    return pSPARC->ExxMethod == 1 && pSPARC->BC != 1 && pSPARC->kron_lap_exx != NULL
        && pSPARC->kron_lap_exx[0]->isGammaPoint == 0;
}

int exx_pw_basis_ok(const SPARC_OBJ *pSPARC)
{
    if (!exx_half_ok(pSPARC)) return 0;
    for (int s = 0; s < pSPARC->Nkpts_shift; s++) {
        const KRON_LAP *kl = pSPARC->kron_lap_exx[s];
        if (!(pw1d_ok(kl->Nx, kl->Vx_kpt, 0) && pw1d_ok(kl->Ny, kl->Vy_kpt, 0) && pw1d_ok(kl->Nz, kl->Vz_kpt, 0))) return 0;
    }
    return 1;
}

static void s1d(int N, const double *D1, int FDn, double th0, double *s)
{
    for (int m = 0; m < N; m++) {
        const double th = 2 * M_PI * m / N + th0;
        s[m] = 0;
        for (int p = 1; p <= FDn; p++) s[m] += D1[p] * sin(p * th);
    }
}

void exx_half_sums(SPARC_OBJ *pSPARC, int iscomplex, void *rhs, int ncol, int DMnd, const double *w, const int *sidx,
    const double *Kene, const double *Kst, const double *Kst2, double *ene, double *st, MPI_Comm comm)
{
    int size, rank;
    MPI_Comm_size(comm, &size); MPI_Comm_rank(comm, &rank);
    const int Nx = pSPARC->Nx, Ny = pSPARC->Ny, Nz = pSPARC->Nz, Nd = pSPARC->Nd, NxNy = Nx * Ny;
    const size_t es = iscomplex ? sizeof(double _Complex) : sizeof(double);
    int gridsizes[3] = {Nx, Ny, Nz};
    const int ncolp = ncol / size + ((rank < ncol % size) ? 1 : 0);
    int c0 = 0;
    for (int t = 0; t < rank; t++) c0 += ncol / size + ((t < ncol % size) ? 1 : 0);
    void *cart = rhs;
    if (size > 1) {   // same redistribution as poissonSolve: each process gets whole grids of its columns
        int (*V)[6] = malloc(sizeof(int[6]) * size);
        int *sc = malloc(sizeof(int) * size), *sd = malloc(sizeof(int) * size), *rc = malloc(sizeof(int) * size), *rd = malloc(sizeof(int) * size);
        parallel_info_dp2bp(gridsizes, DMnd, ncol, V, sc, sd, rc, rd, NULL, 1, comm);
        void *rloc = malloc(es * (size_t) ncolp * Nd + 16);
        cart = malloc(es * (size_t) ncolp * Nd + 16);
        assert(rloc != NULL && cart != NULL);
        MPI_Alltoallv(rhs, sc, sd, iscomplex ? MPI_C_DOUBLE_COMPLEX : MPI_DOUBLE, rloc, rc, rd,
                      iscomplex ? MPI_C_DOUBLE_COMPLEX : MPI_DOUBLE, comm);
        exx_block_dp_to_cart(rloc, ncolp, V, rd, size, Nx, Ny, Nd, cart, (int) es);
        free(rloc); free(V); free(sc); free(sd); free(rc); free(rd);
    }
    const int FDn = pSPARC->order / 2;
    double *sx = malloc(sizeof(double) * Nx), *sy = malloc(sizeof(double) * Ny), *sz = malloc(sizeof(double) * Nz);
    double _Complex *a = malloc(sizeof(double _Complex) * Nd), *b = malloc(sizeof(double _Complex) * Nd);
    assert(sx && sy && sz && a && b);
    const double _Complex one = 1, zero = 0;
    int last = -1;
    for (int l = 0; l < ncolp; l++) {
        const int sh = sidx ? sidx[c0 + l] : 0;
        KRON_LAP *kl = pSPARC->kron_lap_exx[sh];
        if (Kst && sh != last) {
            s1d(Nx, pSPARC->D1_stencil_coeffs_x, FDn, Nx > 1 ? carg(kl->Vx_kpt[1]) : 0, sx);
            s1d(Ny, pSPARC->D1_stencil_coeffs_y, FDn, Ny > 1 ? carg(kl->Vy_kpt[1]) : 0, sy);
            s1d(Nz, pSPARC->D1_stencil_coeffs_z, FDn, Nz > 1 ? carg(kl->Vz_kpt[1]) : 0, sz);
            last = sh;
        }
        if (iscomplex) memcpy(a, (double _Complex *) cart + (size_t) l * Nd, sizeof(double _Complex) * Nd);
        else { const double *r = (double *) cart + (size_t) l * Nd; for (int i = 0; i < Nd; i++) a[i] = r[i]; }
        // rho_hat = (VzH x VyH x VxH) rho: the forward stages of Lap_Kron_complex
        for (int k = 0; k < Nz; k++)
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, Nx, Ny, Ny, &one, a + (size_t) k * NxNy, Nx,
                        kl->VyH_kpt, Ny, &zero, b + (size_t) k * NxNy, Nx);
        for (int k = 0; k < Nz; k++)
            cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, Nx, Ny, Nx, &one, kl->Vx_kpt, Nx,
                        b + (size_t) k * NxNy, Nx, &zero, a + (size_t) k * NxNy, Nx);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, NxNy, Nz, Nz, &one, a, NxNy, kl->VzH_kpt, Nz, &zero, b, NxNy);
        const size_t off = (size_t) sh * Nd;
        double e = 0, acc[7] = {0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < Nz; k++)
            for (int j = 0; j < Ny; j++)
                for (int i = 0; i < Nx; i++) {
                    const int id = i + j * Nx + k * NxNy;
                    const double r2 = creal(b[id]) * creal(b[id]) + cimag(b[id]) * cimag(b[id]);
                    if (Kene) e += Kene[off + id] * r2;
                    if (Kst) {
                        const double t = 4.0 * Kst[off + id] * r2;
                        acc[0] += t * sx[i] * sx[i]; acc[1] += t * sx[i] * sy[j]; acc[2] += t * sx[i] * sz[k];
                        acc[3] += t * sy[j] * sy[j]; acc[4] += t * sy[j] * sz[k]; acc[5] += t * sz[k] * sz[k];
                        if (Kst2) acc[6] += Kst2[off + id] * r2;
                    }
                }
        const double wl = w[c0 + l];
        if (ene) *ene += wl * e;
        if (st) for (int q = 0; q < 7; q++) st[q] += wl * acc[q];
    }
    free(a); free(b); free(sx); free(sy); free(sz);
    if (size > 1) free(cart);
}

/* ------------------------------------------------------------------------------------------------------------------ */
/* k-point ACE build with pair symmetry                                                                               */
/*   Term of the pair (i at IBZ k, j at q of the hybrid grid):  Xi_k(i) -= w occ_j(q) psi_jq V_{k-q}(conj(psi_jq) psi_ik)*/
/*   with w = kptWts_hf / dV. The kernel is even in the shift, V_{q-k}(conj rho) = conj(V_{k-q} rho), so the same solve  */
/*   gives the partner term:                                                                                          */
/*       q = +k' (pn = +1):  Xi_k'(j) -= w occ_i(k) psi_ik conj(phi)                                                    */
/*       q = -k' (pn = -1):  Xi_k'(j) -= w occ_i(k) conj(psi_ik) phi           (Xi_{-k'} = conj(Xi_k'))                 */
/*   Each pair of terms is solved once; a block (k, q) and its partner block (k', +-k) are computed by whichever owner  */
/*   process has the smaller load so far (greedy, identical on all processes). Xi of all k-points is accumulated       */
/*   locally and summed over kpt_bridge_comm at the end. Used only when exact: KRON, no spin polarization or spinors, */
/*   one band group, no q downsampling.                                                                               */
/* ------------------------------------------------------------------------------------------------------------------ */
static struct {
    int Nk, Nhf, nb;
    int *hfidx;        /* [2 Nk]: hybrid-grid index of +k (0) and -k (1), -1 if absent */
    int *owner;        /* [Nk]: kpt_bridge_comm rank that builds Xi of IBZ k-point kk */
    char *assign;      /* [Nk Nhf]: 1 = this block computes its paired terms */
    double _Complex *Xi_all;
    size_t nXi;
} PS;

typedef struct { int a, b; double c; } PSBLK;
static int cmp_blk(const void *x, const void *y)
{
    const PSBLK *p = x, *q = y;
    if (p->c != q->c) return p->c > q->c ? -1 : 1;
    return p->a - q->a;
}

int exx_pairsym_ok(const SPARC_OBJ *pSPARC)
{
    if (pSPARC->ExxMethod != 1) return 0;
    if (pSPARC->spin_typ != 0 || pSPARC->Nspinor_spincomm != 1 || pSPARC->npband != 1) return 0;
    if (pSPARC->EXXDownsampling[0] != 1 || pSPARC->EXXDownsampling[1] != 1 || pSPARC->EXXDownsampling[2] != 1) return 0;
    if (pSPARC->Nkpts_hf != pSPARC->Nkpts) return 0;
    return 1;
}

void exx_pairsym_begin(SPARC_OBJ *pSPARC, const double *occ_outer)
{
    const int Nk = pSPARC->Nkpts_sym, Nhf = pSPARC->Nkpts_hf, Ns = pSPARC->Nstates, Nocc = pSPARC->Nstates_occ;
    const int ncol = pSPARC->Nband_bandcomm_M;
    const size_t DMndsp = (size_t) pSPARC->Nd_d_dmcomm * pSPARC->Nspinor_spincomm;
    int nb_size; MPI_Comm_size(pSPARC->kpt_bridge_comm, &nb_size);
    const int nb = nb_size > 0 ? nb_size : 1;
    PS.Nk = Nk; PS.Nhf = Nhf; PS.nb = nb;
    free(PS.hfidx); free(PS.owner); free(PS.assign);
    PS.hfidx = malloc(sizeof(int) * 2 * Nk); PS.owner = malloc(sizeof(int) * Nk); PS.assign = calloc((size_t) Nk * Nhf, 1);
    assert(PS.hfidx && PS.owner && PS.assign);
    for (int t = 0; t < 2 * Nk; t++) PS.hfidx[t] = -1;
    for (int q = 0; q < Nhf; q++) PS.hfidx[2 * pSPARC->kpthf_ind[q] + (pSPARC->kpthf_pn[q] == 1 ? 0 : 1)] = q;
    int mine[2] = {pSPARC->kpt_start_indx, pSPARC->Nkpts_kptcomm}, *all = malloc(sizeof(int) * 2 * nb);
    MPI_Allgather(mine, 2, MPI_INT, all, 2, MPI_INT, pSPARC->kpt_bridge_comm);
    for (int kk = 0; kk < Nk; kk++) PS.owner[kk] = 0;
    for (int r = 0; r < nb; r++) for (int kk = all[2 * r]; kk < all[2 * r] + all[2 * r + 1] && kk < Nk; kk++) PS.owner[kk] = r;
    free(all);
    // cost of a block ~ number of its terms: ncol x (bands of q with occupation > 1e-6)
    double *load = calloc(nb, sizeof(double));
    int *nj = malloc(sizeof(int) * Nk);
    for (int kk = 0; kk < Nk; kk++) { nj[kk] = 0; for (int j = 0; j < Ns; j++) if (occ_outer[(size_t) kk * Ns + j] >= 1e-6) nj[kk]++; }
    PSBLK *list = malloc(sizeof(PSBLK) * ((size_t) Nk * Nhf / 2 + 1));
    size_t np = 0;
    for (int kk = 0; kk < Nk; kk++)
        for (int q = 0; q < Nhf; q++) {
            const size_t A = (size_t) kk * Nhf + q;
            const int k2 = pSPARC->kpthf_ind[q], p = PS.hfidx[2 * kk + (pSPARC->kpthf_pn[q] == 1 ? 0 : 1)];
            const double c = (double) ncol * nj[k2];
            if (k2 == kk) { PS.assign[A] = 1; load[PS.owner[kk]] += 0.5 * c; continue; }    // self-partner block
            if (p < 0)    { PS.assign[A] = 1; load[PS.owner[kk]] += c; continue; }          // no partner block
            const size_t B = (size_t) k2 * Nhf + p;
            if (A < B) { list[np].a = (int) A; list[np].b = (int) B; list[np].c = c; np++; }
        }
    qsort(list, np, sizeof(PSBLK), cmp_blk);
    for (size_t t = 0; t < np; t++) {
        const int oa = PS.owner[list[t].a / Nhf], ob = PS.owner[list[t].b / Nhf];
        if (load[oa] <= load[ob]) { PS.assign[list[t].a] = 1; load[oa] += list[t].c; }
        else                      { PS.assign[list[t].b] = 1; load[ob] += list[t].c; }
    }
    free(list); free(nj); free(load);
    const size_t need = (size_t) Nk * Nocc * DMndsp;
    if (need > PS.nXi) { free(PS.Xi_all); PS.Xi_all = malloc(sizeof(double _Complex) * need); assert(PS.Xi_all); PS.nXi = need; }
    memset(PS.Xi_all, 0, sizeof(double _Complex) * need);
}

void exx_pairsym_solve(SPARC_OBJ *pSPARC, int ncol, double _Complex *psi, int ldp, double _Complex *psi_storage, int ldps,
    const double *occ_q, const double *occ_outer, int kpt_k, int kpt_q)
{
    if (ncol == 0) return;
    const int DMnd = pSPARC->Nd_d_dmcomm, Ns = pSPARC->Nstates, Nocc = pSPARC->Nstates_occ, Nhf = PS.Nhf;
    const int kk = kpt_k + pSPARC->kpt_start_indx, k2 = pSPARC->kpthf_ind[kpt_q], pn = pSPARC->kpthf_pn[kpt_q];
    const int self = (k2 == kk), paired = self || PS.hfidx[2 * kk + (pn == 1 ? 0 : 1)] >= 0;
    const int doPaired = PS.assign[(size_t) kk * Nhf + kpt_q];
    const size_t size_k = (size_t) ldp * pSPARC->Nband_bandcomm, ldx = (size_t) DMnd * pSPARC->Nspinor_spincomm;
    const double *occ_k = occ_outer + (size_t) kk * Ns;
    const double w = pSPARC->kptWts_hf / pSPARC->dV;
    int *li = malloc(sizeof(int) * ncol * Ns), *lj = malloc(sizeof(int) * ncol * Ns);
    char *lb = malloc((size_t) ncol * Ns);
    assert(li && lj && lb);
    int n = 0;
    for (int i = 0; i < ncol; i++)
        for (int j = 0; j < Ns; j++) {
            if (occ_q[j] < 1e-6) continue;                                     // term (i at k, j at q) not needed
            const int part = paired && j < ncol && occ_k[i] >= 1e-6;           // partner term (j at k', i at +-k) needed
            char addB = 0;
            if (part) {
                if (self) { if (i > j) continue; addB = (i < j); }             // (j,i) is in the same block
                else { if (!doPaired) continue; addB = 1; }                     // else the partner block solves it
            }
            li[n] = i; lj[n] = j; lb[n] = addB; n++;
        }
    if (n == 0) { free(li); free(lj); free(lb); return; }
    const int batch = pSPARC->ExxMemBatch == 0 ? n : pSPARC->ExxMemBatch * pSPARC->npNd;
    double _Complex *rhs = malloc(sizeof(double _Complex) * (size_t) DMnd * batch);
    double _Complex *sol = malloc(sizeof(double _Complex) * (size_t) DMnd * batch);
    assert(rhs && sol);
    double _Complex *Xk = PS.Xi_all + (size_t) kk * Nocc * ldx, *Xk2 = PS.Xi_all + (size_t) k2 * Nocc * ldx;
    for (int base = 0; base < n; base += batch) {
        const int nc = (n - base < batch) ? n - base : batch;
        for (int c = 0; c < nc; c++) {
            const double _Complex *s = psi_storage + (size_t) lj[base + c] * ldps, *pk = psi + (size_t) li[base + c] * ldp + kpt_k * size_k;
            double _Complex *r = rhs + (size_t) c * DMnd;
            if (pn == 1) for (int t = 0; t < DMnd; t++) r[t] = conj(s[t]) * pk[t];
            else         for (int t = 0; t < DMnd; t++) r[t] = s[t] * pk[t];
        }
        poissonSolve_kpt(pSPARC, rhs, pSPARC->pois_const, nc, DMnd, sol, kk, kpt_q, pSPARC->dmcomm);
        for (int c = 0; c < nc; c++) {
            const int i = li[base + c], j = lj[base + c];
            const double _Complex *s = psi_storage + (size_t) j * ldps, *pk = psi + (size_t) i * ldp + kpt_k * size_k;
            const double _Complex *f = sol + (size_t) c * DMnd;
            double _Complex *xa = Xk + (size_t) i * ldx;
            const double wa = w * occ_q[j];
            if (pn == 1) for (int t = 0; t < DMnd; t++) xa[t] -= wa * s[t] * f[t];
            else         for (int t = 0; t < DMnd; t++) xa[t] -= wa * conj(s[t]) * f[t];
            if (lb[base + c]) {
                double _Complex *xb = Xk2 + (size_t) j * ldx;
                const double wb = w * occ_k[i];
                if (pn == 1) for (int t = 0; t < DMnd; t++) xb[t] -= wb * pk[t] * conj(f[t]);
                else         for (int t = 0; t < DMnd; t++) xb[t] -= wb * conj(pk[t]) * f[t];
            }
        }
    }
    free(rhs); free(sol); free(li); free(lj); free(lb);
}

void exx_pairsym_end(SPARC_OBJ *pSPARC, double _Complex *Xi_kpt)
{
    const int Nocc = pSPARC->Nstates_occ;
    const size_t ldx = (size_t) pSPARC->Nd_d_dmcomm * pSPARC->Nspinor_spincomm, sk = ldx * Nocc;
    if (PS.nb > 1) MPI_Allreduce(MPI_IN_PLACE, PS.Xi_all, (int) ((size_t) PS.Nk * sk), MPI_C_DOUBLE_COMPLEX, MPI_SUM, pSPARC->kpt_bridge_comm);
    for (int kpt_k = 0; kpt_k < pSPARC->Nkpts_kptcomm; kpt_k++) {
        const double _Complex *src = PS.Xi_all + (size_t) (kpt_k + pSPARC->kpt_start_indx) * sk;
        double _Complex *dst = Xi_kpt + (size_t) kpt_k * sk;
        for (size_t t = 0; t < sk; t++) dst[t] += src[t];
    }
}

/* ------------------------------------------------------------------------------------------------------------------ */
/* Block (domain) <-> Cartesian reorders of the exact-exchange Poisson solves: one memcpy per x-row of each process    */
/* block (same data movement as cart_to_block_dp / block_dp_to_cart in tools.c, without per-element index arithmetic) */
/* ------------------------------------------------------------------------------------------------------------------ */
void exx_cart_to_block_dp(void *vec_cart, int ncol, int (*DMVertices)[6], int size_comm,
    int Nx, int Ny, int Nd, void *vec_bdp, int unit_size)
{
    assert(unit_size == 8 || unit_size == 16);
    if (ncol == 0) return;
    const size_t us = (size_t) unit_size;
    char *cart = (char *) vec_cart, *bdp = (char *) vec_bdp;
    size_t p = 0;
    for (int t = 0; t < size_comm; t++) {
        const int *v = DMVertices[t];
        for (int l = 0; l < ncol; l++)
            for (int k = 0; k < v[5]; k++)
                for (int j = 0; j < v[3]; j++) {
                    const size_t src = (size_t) v[0] + (size_t) (v[2] + j) * Nx + (size_t) (v[4] + k) * Nx * Ny + (size_t) l * Nd;
                    memcpy(bdp + p * us, cart + src * us, us * v[1]);
                    p += v[1];
                }
    }
}

void exx_block_dp_to_cart(void *vec_bdp, int ncol, int (*DMVertices)[6], int *displs, int size_comm,
    int Nx, int Ny, int Nd, void *vec_cart, int unit_size)
{
    if (ncol == 0) return;
    const size_t us = (size_t) unit_size;
    char *cart = (char *) vec_cart, *bdp = (char *) vec_bdp;
    for (int t = 0; t < size_comm; t++) {
        const int *v = DMVertices[t];
        const size_t seg = (size_t) v[1] * v[3] * v[5];
        for (int l = 0; l < ncol; l++)
            for (int k = 0; k < v[5]; k++)
                for (int j = 0; j < v[3]; j++) {
                    const size_t src = (size_t) displs[t] + l * seg + ((size_t) k * v[3] + j) * v[1];
                    const size_t dst = (size_t) v[0] + (size_t) (v[2] + j) * Nx + (size_t) (v[4] + k) * Nx * Ny + (size_t) l * Nd;
                    memcpy(cart + dst * us, bdp + src * us, us * v[1]);
                }
    }
}
