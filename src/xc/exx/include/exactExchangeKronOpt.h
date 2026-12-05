/**
 * @file    exactExchangeKronOpt.h
 * @brief   Faster paths of the exact-exchange KRON method (see exactExchangeKronOpt.c). Each path checks that it is exact
 *          for the case at hand; otherwise the caller keeps the original code.
 */
#ifndef EXACTEXCHANGEKRONOPT_H
#define EXACTEXCHANGEKRONOPT_H

#include <mpi.h>
#include <complex.h>
#include "isddft.h"

/** @brief   Gamma point, plane-wave basis (non-orthogonal cells): sol = V diag(pois_const) V^H rhs for ncol real
 *           right-hand sides, two per complex solve with folded real transforms, blocked when a field exceeds the cache
 *           budget. Returns 0 (nothing done) if the basis is not the Gamma plane-wave basis in index order. */
int pois_kron_gamma_fold(KRON_LAP *kl, double *rhs, double *pois_const, int ncol, double *sol);

/** @brief   Dirichlet (isolated) KRON solve: multipole boundary correction + V diag(1/lambda) V^T, with folded
 *           transforms when the eigenvectors are centrosymmetric and the fast multipole correction when its fit check
 *           passes (original routines otherwise). */
void pois_kron_dirichlet(SPARC_OBJ *pSPARC, KRON_LAP *kl, double *rhs, int ncol, double *sol);

/** @brief   1 if the exact-exchange KRON bases are complex (plane-wave or k-point bases, periodic BC). */
int exx_half_ok(const SPARC_OBJ *pSPARC);

/** @brief   1 if every exact-exchange KRON basis is the plane-wave basis in index order (needed by the stress sums). */
int exx_pw_basis_ok(const SPARC_OBJ *pSPARC);

/** @brief   Energy and stress sums from rho_hat = V^H rho only (no inverse transform, no gradients):
 *           ene += sum_c w_c sum_m Kene_m |rho_hat_m|^2, st[0..5] += sum_c w_c sum_m 4 s_a s_b Kst_m |rho_hat_m|^2,
 *           st[6] += sum_c w_c sum_m Kst2_m |rho_hat_m|^2; column c uses the k-shift sidx[c] (NULL: shift 0).
 *           rhs: ncol domain-distributed columns (real or complex). */
void exx_half_sums(SPARC_OBJ *pSPARC, int iscomplex, void *rhs, int ncol, int DMnd, const double *w, const int *sidx,
    const double *Kene, const double *Kst, const double *Kst2, double *ene, double *st, MPI_Comm comm);

/** @brief   k-point ACE build with pair symmetry: each pair solve also gives the partner pair's term, and the pair
 *           blocks are balanced over the k-point groups. exx_pairsym_ok: 1 if it applies (otherwise the original
 *           routine is used); begin / solve (per k, q block) / end around the loops of solving_for_Xi_kpt. */
int exx_pairsym_ok(const SPARC_OBJ *pSPARC);
void exx_pairsym_begin(SPARC_OBJ *pSPARC, const double *occ_outer);
void exx_pairsym_solve(SPARC_OBJ *pSPARC, int ncol, double _Complex *psi, int ldp, double _Complex *psi_storage, int ldps,
    const double *occ_q, const double *occ_outer, int kpt_k, int kpt_q);
void exx_pairsym_end(SPARC_OBJ *pSPARC, double _Complex *Xi_kpt);

/** @brief   Block (domain) <-> Cartesian reorders for the exact-exchange Poisson solves (one memcpy per x-row). */
void exx_cart_to_block_dp(void *vec_cart, int ncol, int (*DMVertices)[6], int size_comm,
    int Nx, int Ny, int Nd, void *vec_bdp, int unit_size);
void exx_block_dp_to_cart(void *vec_bdp, int ncol, int (*DMVertices)[6], int *displs, int size_comm,
    int Nx, int Ny, int Nd, void *vec_cart, int unit_size);

#endif // EXACTEXCHANGEKRONOPT_H
