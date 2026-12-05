/**
 * @file    exactExchangeKronKernels.h
 * @brief   Cache-blocked and folded Kronecker-product Poisson solves for the exact-exchange KRON method
 *          (no SPARC dependencies).
 *
 *          A solve applies V diag(K) V^H to one grid field, V = Vz (x) Vy (x) Vx (1D eigenvectors of the FD Laplacian).
 *          Blocked solves make 3 passes over the field instead of about 9:
 *            phase 1, per z-slab:        x stage, then y stage
 *            phase 2, per chunk of rows: z stage, kernel multiply, inverse z stage
 *            phase 3, per z-slab:        inverse y stage, then inverse x stage
 *          Blocking is used only when one field is larger than the cache budget (half of the L2 cache, read at run time).
 */
#ifndef EXACTEXCHANGEKRONKERNELS_H
#define EXACTEXCHANGEKRONKERNELS_H

#include <stddef.h>
#include <complex.h>

/** @brief   Cache budget (bytes) for one working field: half of the L2 cache size, detected at run time. */
size_t exx_cache_budget(void);

/** @brief   out = V diag V^H in for a complex basis (k-points, non-orthogonal Gamma), blocked.
 *           Input: real rin or complex cin (the other NULL); output: real part into rout, or complex cout. */
void kron_cplx_blocked(int Nx, int Ny, int Nz, const double _Complex *Vx, const double _Complex *Vy,
    const double _Complex *Vz, const double _Complex *VyH, const double _Complex *VzH,
    const double *rin, const double _Complex *cin, const double *diag, double *rout, double _Complex *cout, size_t budget);

/** @brief   out = V diag V^T in for a real basis (orthogonal Gamma, Dirichlet), blocked. */
void kron_real_blocked(int Nx, int Ny, int Nz, const double *Vx, const double *Vy, const double *Vz,
    const double *in, const double *diag, double *out, size_t budget);

/** @brief   Folded half-size cos/sin blocks of the Gamma plane-wave basis V[j,m] = exp(2 pi i m j / N) / sqrt(N). */
typedef struct { int N, h, ho; double *C, *S; } FOLD1D;
void fold1d_init(FOLD1D *f, int N);

/** @brief   s1 + i s2 = V diag V^H (r1 + i r2): two real right-hand sides in one solve with folded real transforms,
 *           blocked (Gamma plane-wave basis). r2/s2 may be NULL. */
void kron_fold_blocked(const FOLD1D F[3], const double *r1, const double *r2, const double *diag,
    double *s1, double *s2, size_t budget);

/** @brief   Unblocked folded solve over the whole grid for P split complex fields [re_1..re_P | im_1..im_P]. */
void kron_fold_whole(const FOLD1D F[3], int P, const double *in, const double *diag, double *out);

/** @brief   Dirichlet fold: even/odd halves of the centrosymmetric 1D eigenvectors V (N x N); perm = original index of
 *           each permuted (even first, odd second) mode. Returns 0 if V is not centrosymmetric. */
typedef struct { int N, H, odd, ne, no; double *Ve, *Vo; int *perm; } DFOLD1D;
int dfold1d_init(DFOLD1D *f, int N, const double *V);

/** @brief   out = V diag V^T in (real, Dirichlet) with folded transforms, Kp = kernel in permuted order; blocked when the
 *           field exceeds the budget. */
void dfold_solve(const DFOLD1D D[3], const double *in, const double *Kp, double *out, size_t budget);

#endif // EXACTEXCHANGEKRONKERNELS_H
