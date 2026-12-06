/**
 * @file    d3correction.c
 * @brief   This file contains the functions for DFT-D3 correction.
 *
 * @authors Boqin Zhang <bzhang376@gatech.edu>
 *          Phanish Suryanarayana <phanish.suryanarayana@ce.gatech.edu>
 * Reference:
 * S.Grimme, J.Antony, S.Ehrlich, H.Krieg, A consistent and accurate ab
 * initio parametrization of density functional dispersion correction
 * (DFT-D) for the 96 elements H-Pu
 * Copyright (c) 2020 Material Physics & Mechanics Group, Georgia Tech.
 */
 
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "isddft.h"
#include "readfiles.h"
#include "atomdata.h"
#include "tools.h"
#include "initialization.h"
#include "d3findR0ab.h"
#include "d3correction.h"

#define max(x,y) ((x)>(y)?(x):(y))
#define min(x,y) ((x)<(y)?(x):(y))

void d3_set_criteria(int *nImage, double rLimit, int *periodicType, double *inputLatt) {
    double cos[3];
    double rCutoff = sqrt(rLimit);
    cos[0] = solve_cos(*(inputLatt+0), *(inputLatt+1), *(inputLatt+2), *(inputLatt+3), *(inputLatt+4), *(inputLatt+5), *(inputLatt+6), *(inputLatt+7), *(inputLatt+8));
    cos[1] = solve_cos(*(inputLatt+3), *(inputLatt+4), *(inputLatt+5), *(inputLatt+6), *(inputLatt+7), *(inputLatt+8), *(inputLatt+0), *(inputLatt+1), *(inputLatt+2));
    cos[2] = solve_cos(*(inputLatt+6), *(inputLatt+7), *(inputLatt+8), *(inputLatt+0), *(inputLatt+1), *(inputLatt+2), *(inputLatt+3), *(inputLatt+4), *(inputLatt+5));
    int row;
    for (row = 0; row < 3; row++) {
        if (*(periodicType + row) == 1) {
            *(nImage + row) = floor(rCutoff / cos[row]) + 1;
        }
        else
            *(nImage + row) = 0;
    }
}

double solve_cos(double latF1, double latF2, double latF3, double latS1, double latS2, double latS3, double latT1, double latT2, double latT3){
    double cross[3];
    cross[0] = latS2*latT3 - latT2*latS3;
    cross[1] = latS3*latT1 - latT3*latS1;
    cross[2] = latS1*latT2 - latT1*latS2;
    double normCross = sqrt(pow(cross[0], 2) + pow(cross[1], 2) + pow(cross[2], 2));
    double cos = (latF1*cross[0] + latF2*cross[1] + latF3*cross[2]) / normCross;
    return cos;
}

void d3_comp_dC6_dCNij(double *C6dC6pairIJ, int *atomMaxci, int *atomicNumbers, double *CN, int atomI, int atomJ, double *****c6ab, double k3) {
    double c6mem = -1e-20;
    double weightSum = 0.0;
    double c6termSum = 0.0;
    double r_save = 1e20;
    double dC6termSumI = 0.0;
    double dWeightSumI = 0.0;
    double dC6termSumJ = 0.0;
    double dWeightSumJ = 0.0;
    double c6, CNri, CNrj, r, weight, C6result, dC6I, dC6J;
    int sampleI, sampleJ;
    int atominNumI = atomicNumbers[atomI];    int atominNumJ = atomicNumbers[atomJ];
    int maxciI = atomMaxci[atomI];    int maxciJ = atomMaxci[atomJ];
    double dWeightI, dWeightJ;
    for (sampleI = 0; sampleI < maxciI; sampleI++) {
        for (sampleJ = 0; sampleJ < maxciJ; sampleJ++) {
            c6 = c6ab[atominNumI][atominNumJ][sampleI][sampleJ][0];
            if (c6 > 0.0) {
                CNri = c6ab[atominNumI][atominNumJ][sampleI][sampleJ][1];
                CNrj = c6ab[atominNumI][atominNumJ][sampleI][sampleJ][2];
                r = pow((CNri - CN[atomI]), 2.0) + pow((CNrj - CN[atomJ]), 2.0);
                // if ((atomI == 2) && (atomJ == 1)) { // !!!!why commenting it or not will influence the result???
                //  printf("sampleI %d, sampleJ %d, CNri %12.9E, CNrj %12.9E, r %12.9E, c6 %12.9E\n", sampleI, sampleJ, CNri, CNrj, r, c6);
                // }
                double compare = r - r_save;
                // if (r < r_save) {
                if (compare < 0.0) {
                    r_save = r;
                    c6mem = c6;
                }
                weight = exp(k3*r);
                weightSum += weight;
                c6termSum += weight * c6;
                dWeightI = weight * 2.0 * k3 * (CN[atomI] - CNri);
                dC6termSumI += dWeightI*c6;
                dWeightSumI += dWeightI;
                dWeightJ = weight * 2.0 * k3 * (CN[atomJ] - CNrj);
                dC6termSumJ += dWeightJ*c6;
                dWeightSumJ += dWeightJ;
            }
        }
    }
    if (weightSum > 1e-99) {
        C6result = c6termSum / weightSum;
        dC6I = (dC6termSumI*weightSum - dWeightSumI*c6termSum) / pow(weightSum, 2.0);
        dC6J = (dC6termSumJ*weightSum - dWeightSumJ*c6termSum) / pow(weightSum, 2.0);
    }
    else {
        C6result = c6mem;
        dC6I = 0;
        dC6J = 0;
    }
    
    C6dC6pairIJ[0] = C6result;
    C6dC6pairIJ[1] = dC6I;
    C6dC6pairIJ[2] = dC6J;
}


/**
 * @brief Force and stress of one pair term: c = dE/dr, r = vector from atom a to the image of atom b, d = |r|.
 */
static inline void d3_pair_force_stress(double c, const double *r, double d, int a, int b, double *grad, double *sigma) {
    double vx = c * r[0] / d, vy = c * r[1] / d, vz = c * r[2] / d;
    if (a != b) {
        grad[3*a] += vx; grad[3*a + 1] += vy; grad[3*a + 2] += vz;
        grad[3*b] -= vx; grad[3*b + 1] -= vy; grad[3*b + 2] -= vz;
    }
    sigma[0] += vx*r[0]; sigma[1] += vx*r[1]; sigma[2] += vx*r[2];
    sigma[3] += vy*r[0]; sigma[4] += vy*r[1]; sigma[5] += vy*r[2];
    sigma[6] += vz*r[0]; sigma[7] += vz*r[1]; sigma[8] += vz*r[2];
}

/**
 * @brief The main function of DFT-D3. D3 energy, force are computed here. Called by Calculate_electronicGroundState in electronicGroundState.c
 *
 *        The atoms are distributed round-robin over all processes (MPI_COMM_WORLD). Each process computes the
 *        coordination numbers, two-body and three-body terms of its atoms, using a neighbour list within D3_CN_THR;
 *        every pair term adds its force and stress directly. The parts are summed with MPI_Allreduce.
 */
void d3_energy_gradient(SPARC_OBJ *pSPARC) {
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, nproc;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nproc);

    static const int inputMaxci[95] = {0,
        2,1,2,3,5,5,4,3,2,1,
        2,3,4,5,4,3,2,1,2,3,
        3,3,3,3,3,3,4,4,2,2,
        4,5,4,3,2,1,2,3,3,3,
        3,3,3,3,3,3,2,2,4,5,
        4,3,2,1,2,3,3,1,2,2,
        2,2,2,2,2,2,2,2,2,2,
        2,3,3,3,3,3,3,3,2,2,
        4,5,4,3,2,1,2,3,2,2,
        2,2,2,2};

    const int natom = pSPARC->n_atom;
    const double s6 = 1.0, s8 = pSPARC->d3S18, rs6 = pSPARC->d3Rs6, rs8 = 1.0;
    const double alp6 = 14.0, alp8 = alp6 + 2; // the powers 14 and 16 below are computed by multiplication
    const double K1 = 16.0, K3 = -4.0;
    const double cn_thr = pSPARC->d3Cn_thr, rthr = pSPARC->d3Rthr;
    int i, j, a, b, d, row, img;

    // find the number of cells to be checked in periodic directions
    double cell[3] = {pSPARC->range_x, pSPARC->range_y, pSPARC->range_z};
    for (row = 0; row < 3; row++) {
        pSPARC->lattice[row*3] = pSPARC->LatUVec[row*3] * cell[row];
        pSPARC->lattice[row*3 + 1] = pSPARC->LatUVec[row*3 + 1] * cell[row];
        pSPARC->lattice[row*3 + 2] = pSPARC->LatUVec[row*3 + 2] * cell[row];
    }
    if (pSPARC->periodicBCFlag == 0) {
        for (row = 0; row < 3; row++) {
            pSPARC->nImageCN[row] = 0;
            pSPARC->nImageEG[row] = 0;
        }
    } else {
        d3_set_criteria(pSPARC->nImageCN, pSPARC->d3Cn_thr, pSPARC->BCtype, pSPARC->lattice);
        d3_set_criteria(pSPARC->nImageEG, pSPARC->d3Rthr, pSPARC->BCtype, pSPARC->lattice);
    }
    #ifdef DEBUG
    if (rank == 0) {
        printf("d3 nImageCN %d %d %d\n", pSPARC->nImageCN[0], pSPARC->nImageCN[1], pSPARC->nImageCN[2]);
        printf("d3 nImageEG %d %d %d\n", pSPARC->nImageEG[0], pSPARC->nImageEG[1], pSPARC->nImageEG[2]);
    }
    #endif
    // image cells within D3_RTHR (nImageEG >= nImageCN since D3_RTHR >= D3_CN_THR); inCN: cell within D3_CN_THR
    const int *nCN = pSPARC->nImageCN, *nEG = pSPARC->nImageEG;
    const double *L = pSPARC->lattice;
    const int nImg = (2*nEG[0] + 1) * (2*nEG[1] + 1) * (2*nEG[2] + 1);
    double *imgVec = (double*)malloc(sizeof(double) * 3 * nImg);
    int *imgIdx = (int*)malloc(sizeof(int) * 3 * nImg);
    char *inCN = (char*)malloc(nImg);
    img = 0;
    for (int x = -nEG[0]; x <= nEG[0]; x++) {
        for (int y = -nEG[1]; y <= nEG[1]; y++) {
            for (int z = -nEG[2]; z <= nEG[2]; z++) {
                imgVec[img*3 + 0] = x*L[0] + y*L[3] + z*L[6];
                imgVec[img*3 + 1] = x*L[1] + y*L[4] + z*L[7];
                imgVec[img*3 + 2] = x*L[2] + y*L[5] + z*L[8];
                imgIdx[img*3 + 0] = x; imgIdx[img*3 + 1] = y; imgIdx[img*3 + 2] = z;
                inCN[img] = (abs(x) <= nCN[0] && abs(y) <= nCN[1] && abs(z) <= nCN[2]);
                img++;
            }
        }
    }

    // Cartesian coordinates (local copy)
    double *pos = (double*)malloc(sizeof(double) * 3 * natom);
    memcpy(pos, pSPARC->atom_pos, sizeof(double) * 3 * natom);
    for (i = 0; i < natom; i++) nonCart2Cart_coord(pSPARC, &pos[3*i], &pos[3*i + 1], &pos[3*i + 2]);

    // R0ab of the elements in the system
    int spOfZ[95], Zsp[95], ns = 0;
    for (i = 0; i < 95; i++) spOfZ[i] = -1;
    int *sp = (int*)malloc(sizeof(int) * natom);
    for (i = 0; i < natom; i++) {
        int Z = pSPARC->atomicNumbers[i];
        if (spOfZ[Z] < 0) { spOfZ[Z] = ns; Zsp[ns] = Z; ns++; }
        sp[i] = spOfZ[Z];
        pSPARC->atomMaxci[i] = inputMaxci[Z];
    }
    double *r0 = (double*)malloc(sizeof(double) * ns * ns);
    for (a = 0; a < ns; a++) for (b = 0; b < ns; b++) r0[a*ns + b] = find_r0ab(Zsp[a], Zsp[b]);

    // atoms of this process: i = rank + io*nproc. Neighbour list within D3_CN_THR (all cells within D3_RTHR), in
    // increasing (atom, cell) order, and coordination numbers
    const int nOwn = (natom > rank) ? (natom - rank + nproc - 1) / nproc : 0;
    int *nbStart = (int*)malloc(sizeof(int) * (nOwn + 1));
    int cap = 1024, cnt = 0;
    int *nbJ = (int*)malloc(sizeof(int) * cap), *nbImg = (int*)malloc(sizeof(int) * cap);
    double *nbD2 = (double*)malloc(sizeof(double) * cap), *nbR = (double*)malloc(sizeof(double) * 3 * cap);
    const double CNrCutoff = sqrt(cn_thr);
    for (i = 0; i < natom; i++) pSPARC->atomCN[i] = 0.0;
    for (int io = 0; io < nOwn; io++) {
        i = rank + io * nproc;
        nbStart[io] = cnt;
        double cn = 0.0;
        for (j = 0; j < natom; j++) {
            double rij[3] = {pos[3*j] - pos[3*i], pos[3*j + 1] - pos[3*i + 1], pos[3*j + 2] - pos[3*i + 2]};
            for (img = 0; img < nImg; img++) {
                double r[3] = {rij[0] + imgVec[img*3], rij[1] + imgVec[img*3 + 1], rij[2] + imgVec[img*3 + 2]};
                double d2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
                if (d2 > cn_thr || d2 <= 1e-20) continue;
                if (cnt == cap) {
                    cap *= 2;
                    nbJ = (int*)realloc(nbJ, sizeof(int) * cap);
                    nbImg = (int*)realloc(nbImg, sizeof(int) * cap);
                    nbD2 = (double*)realloc(nbD2, sizeof(double) * cap);
                    nbR = (double*)realloc(nbR, sizeof(double) * 3 * cap);
                }
                nbJ[cnt] = j; nbImg[cnt] = img; nbD2[cnt] = d2;
                nbR[3*cnt] = r[0]; nbR[3*cnt + 1] = r[1]; nbR[3*cnt + 2] = r[2];
                cnt++;
                if (inCN[img]) {
                    double dist = sqrt(d2);
                    if ((dist < CNrCutoff) && (dist > 1e-10)) {
                        double rr = (pSPARC->atomScaledRcov[i] + pSPARC->atomScaledRcov[j]) / dist;
                        cn += 1.0 / (1.0 + exp(-K1 * (rr - 1.0)));
                    }
                }
            }
        }
        pSPARC->atomCN[i] = cn;
    }
    nbStart[nOwn] = cnt;
    if (nproc > 1) MPI_Allreduce(MPI_IN_PLACE, pSPARC->atomCN, natom, MPI_DOUBLE, MPI_SUM, comm);

    // D3 energy and its analytical gradient in 2-atom pairs (all cells within D3_RTHR); C6 of these pairs
    double *sqrtC6 = (double*)calloc((size_t)natom * natom, sizeof(double)); // sqrt(C6), symmetric
    double *dlnC6 = (double*)calloc((size_t)natom * natom, sizeof(double));  // [a][b]: (dC6(a,b)/dCN_a) / C6(a,b)
    double *FdivR6mulDC6 = (double*)calloc(natom, sizeof(double));
    double *res = (double*)calloc(3 + 3 * natom + 9, sizeof(double));       // e6, e8, e63 | gradients | sigma
    double *grad = res + 3, *sigma = res + 3 + 3 * natom;
    double e6 = 0.0, e8 = 0.0, e63 = 0.0;
    double C6dC6pairIJ[3];
    for (int io = 0; io < nOwn; io++) {
        i = rank + io * nproc;
        for (j = 0; j <= i; j++) {
            int haveC6 = 0;
            double c6 = 0.0, r0ab = r0[sp[i]*ns + sp[j]];
            double mulR2R4 = pSPARC->atomScaledR2R4[i] * pSPARC->atomScaledR2R4[j];
            double rji[3] = {pos[3*i] - pos[3*j], pos[3*i + 1] - pos[3*j + 1], pos[3*i + 2] - pos[3*j + 2]};
            for (img = 0; img < nImg; img++) {
                double v[3] = {rji[0] - imgVec[img*3], rji[1] - imgVec[img*3 + 1], rji[2] - imgVec[img*3 + 2]};
                double d2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
                if ((d2 > rthr) || (d2 < 1e-15)) continue;
                if (!haveC6) {
                    d3_comp_dC6_dCNij(C6dC6pairIJ, pSPARC->atomMaxci, pSPARC->atomicNumbers, pSPARC->atomCN, i, j, pSPARC->c6ab, K3);
                    c6 = C6dC6pairIJ[0];
                    sqrtC6[i*natom + j] = sqrtC6[j*natom + i] = sqrt(c6);
                    dlnC6[i*natom + j] = C6dC6pairIJ[1] / c6;
                    if (i != j) dlnC6[j*natom + i] = C6dC6pairIJ[2] / c6;
                    haveC6 = 1;
                }
                double dist = sqrt(d2);
                double d6 = d2 * d2 * d2, d7 = d6 * dist, d8 = d6 * d2, d9 = d8 * dist;
                double rr = r0ab / dist;
                double x = rs6*rr, x2 = x*x, x4 = x2*x2, x8 = x4*x4, t6 = x8*x4*x2; // (rs6*rr)^alp6
                double y = rs8*rr, y2 = y*y, y4 = y2*y2, y8 = y4*y4, t8 = y8*y8;    // (rs8*rr)^alp8
                double damp6 = 1.0 / (1.0 + 6 * t6), damp8 = 1.0 / (1.0 + 6 * t8);
                double de6dr = s6 * 6 * damp6 * c6 / d7;
                double de8dr = s8 * 6 * c6 * mulR2R4 * damp8 / d9;
                double dEdr = -(de6dr + 4 * de8dr) + (de6dr*alp6*t6*damp6 + 3*de8dr*alp8*t8*damp8);
                double FdivR6 = (s6 / d6 * damp6 + 3 * s8 * mulR2R4 / d8 * damp8);
                if (i == j) {
                    dEdr *= 0.5; FdivR6 *= 0.5;
                    e6 -= s6 / d6 * damp6 * c6 / 2.0;
                    e8 -= 3 * s8 * mulR2R4 / d8 * damp8 * c6 / 2.0;
                    FdivR6mulDC6[i] += FdivR6 * (C6dC6pairIJ[1] + C6dC6pairIJ[2]);
                } else {
                    e6 -= s6 / d6 * damp6 * c6;
                    e8 -= 3 * s8 * mulR2R4 / d8 * damp8 * c6;
                    FdivR6mulDC6[i] += FdivR6 * C6dC6pairIJ[1];
                    FdivR6mulDC6[j] += FdivR6 * C6dC6pairIJ[2];
                    if (d2 < 0.5) continue; // no force from pairs closer than sqrt(0.5) Bohr
                }
                double r[3] = {-v[0], -v[1], -v[2]}; // image of j minus i
                d3_pair_force_stress(dEdr, r, dist, i, j, grad, sigma);
            }
        }
    }
    if (nproc > 1) {
        MPI_Allreduce(MPI_IN_PLACE, sqrtC6, natom * natom, MPI_DOUBLE, MPI_SUM, comm);
        MPI_Allreduce(MPI_IN_PLACE, dlnC6, natom * natom, MPI_DOUBLE, MPI_SUM, comm);
    }

    // D3 energy and its analytical gradient in 3-atom pairs: pairs (i,j) and (i,k) from the neighbour list of i, in the
    // cells within D3_CN_THR, k <= j <= i, cell of k within D3_CN_THR of the cell of j, all three distances within D3_CN_THR
    for (int io = 0; io < nOwn; io++) {
        i = rank + io * nproc;
        for (a = nbStart[io]; a < nbStart[io + 1]; a++) {
            j = nbJ[a];
            if (j > i) break;
            const int ia = nbImg[a];
            if (!inCN[ia]) continue;
            const double d2ij = nbD2[a];
            if (d2ij < 1e-15) continue;
            const double *rij = &nbR[3*a];
            const double dij = sqrt(d2ij);
            const double rr0ij = dij / r0[sp[i]*ns + sp[j]];
            const double sqrtC6ij = sqrtC6[i*natom + j], dlnC6ij = dlnC6[i*natom + j], dlnC6ji = dlnC6[j*natom + i];
            int lo[3], hi[3];
            for (d = 0; d < 3; d++) {
                lo[d] = max(-nCN[d], imgIdx[ia*3 + d] - nCN[d]);
                hi[d] = min( nCN[d], imgIdx[ia*3 + d] + nCN[d]);
            }
            for (b = nbStart[io]; b < nbStart[io + 1]; b++) {
                const int k = nbJ[b];
                if (k > j) break;
                const int ib = nbImg[b];
                if (!inCN[ib]) continue;
                const int *ik = &imgIdx[ib*3];
                if (ik[0] < lo[0] || ik[0] > hi[0] || ik[1] < lo[1] || ik[1] > hi[1] || ik[2] < lo[2] || ik[2] > hi[2]) continue;
                const double d2ik = nbD2[b];
                if (d2ik < 1e-15) continue;
                const double *rik = &nbR[3*b];
                double rjk[3] = {rik[0] - rij[0], rik[1] - rij[1], rik[2] - rij[2]};
                const double d2jk = rjk[0]*rjk[0] + rjk[1]*rjk[1] + rjk[2]*rjk[2];
                if ((d2jk > cn_thr) || (d2jk < 1e-15)) continue;
                const double dik = sqrt(d2ik), djk = sqrt(d2jk);
                const double c9 = sqrtC6ij * sqrtC6[i*natom + k] * sqrtC6[j*natom + k];
                const double geoMean = cbrt(rr0ij * (dik / r0[sp[i]*ns + sp[k]]) * (djk / r0[sp[j]*ns + sp[k]]));
                const double q = (4.0/3.0) / geoMean, q2 = q*q, q4 = q2*q2, q8 = q4*q4, q16 = q8*q8; // q^alp8
                const double damp3 = 1.0 / (1.0 + 6 * q16);
                const double t1 = d2ij + d2jk - d2ik, t2 = d2ij + d2ik - d2jk, t3 = d2ik + d2jk - d2ij;
                const double tDenomin = d2ij * d2jk * d2ik, dprod = dij * djk * dik; // dprod = sqrt(tDenomin)
                const double ang = (0.375*t1*t2*t3/tDenomin + 1.0) / (tDenomin * dprod);
                // weight of image atoms coinciding with the same atom in the cell
                const double w = (i == j && i == k) ? (1.0/6.0) : ((i == j || j == k) ? 0.5 : 1.0);
                e63 -= damp3 * c9 * ang * w;
                const double dFdamp = -2.0 * alp8 * q16 * damp3 * damp3; // d(f_dmp)/d(r_ij)
                const double tDenomin25 = tDenomin * tDenomin * dprod;
                const double dEij = w * (dFdamp / dij * c9 * ang - d3_dAng(d2ij, d2jk, d2ik, dij, tDenomin25) * c9 * damp3);
                const double dEjk = w * (dFdamp / djk * c9 * ang - d3_dAng(d2jk, d2ik, d2ij, djk, tDenomin25) * c9 * damp3);
                const double dEik = w * (dFdamp / dik * c9 * ang - d3_dAng(d2ik, d2jk, d2ij, dik, tDenomin25) * c9 * damp3);
                if (!(i != j && d2ij < 0.5)) d3_pair_force_stress(dEij, rij, dij, i, j, grad, sigma);
                if (!(j != k && d2jk < 0.5)) d3_pair_force_stress(dEjk, rjk, djk, j, k, grad, sigma);
                if (!(i != k && d2ik < 0.5)) d3_pair_force_stress(dEik, rik, dik, i, k, grad, sigma);
                // dC9/dCN
                const double f = -0.5 * c9 * ang * damp3 * w;
                FdivR6mulDC6[i] += f * (dlnC6ij + dlnC6[i*natom + k]);
                FdivR6mulDC6[j] += f * (dlnC6ji + dlnC6[j*natom + k]);
                FdivR6mulDC6[k] += f * (dlnC6[k*natom + i] + dlnC6[k*natom + j]);
            }
        }
    }

    // gradient from the dependence of C6 on the coordination numbers
    if (nproc > 1) MPI_Allreduce(MPI_IN_PLACE, FdivR6mulDC6, natom, MPI_DOUBLE, MPI_SUM, comm);
    for (int io = 0; io < nOwn; io++) {
        i = rank + io * nproc;
        for (a = nbStart[io]; a < nbStart[io + 1]; a++) {
            j = nbJ[a];
            if (j > i) break;
            const double d2 = nbD2[a];
            if (i != j) {
                if ((d2 > rthr) || (d2 < 0.5)) continue;
            } else {
                if (d2 < 1e-15) continue;
            }
            if (!((d2 < cn_thr) && (d2 > 1e-15))) continue;
            const double dist = sqrt(d2), rcovij = pSPARC->atomScaledRcov[i] + pSPARC->atomScaledRcov[j];
            const double expterm = exp(-K1*(rcovij/dist - 1));
            const double dCN = -K1*rcovij*expterm / ((dist*(expterm + 1)) * (dist*(expterm + 1)));
            const double Fsum = (i != j) ? FdivR6mulDC6[i] + FdivR6mulDC6[j] : FdivR6mulDC6[i];
            d3_pair_force_stress(dCN * Fsum, &nbR[3*a], dist, i, j, grad, sigma);
        }
    }

    res[0] = e6; res[1] = e8; res[2] = e63;
    if (nproc > 1) MPI_Allreduce(MPI_IN_PLACE, res, 3 + 3 * natom + 9, MPI_DOUBLE, MPI_SUM, comm);
    memcpy(pSPARC->d3Grads, grad, sizeof(double) * 3 * natom);
    memcpy(pSPARC->d3Sigma, sigma, sizeof(double) * 9);
    e6 = res[0]; e8 = res[1]; e63 = res[2];
    double e = e6 + e8 - e63;
    pSPARC->d3Energy[0] = e; // totalD3energy
    pSPARC->d3Energy[1] = e6; // e6
    pSPARC->d3Energy[2] = e8; // e8
    pSPARC->d3Energy[3] = -e63; // e63
    #ifdef DEBUG
    if (rank == 0) printf("d3 energy %12.9f, inside e6 %12.9f, e8 %12.9f, e63 %12.9f\n", pSPARC->d3Energy[0], pSPARC->d3Energy[1], pSPARC->d3Energy[2], pSPARC->d3Energy[3]);
    #endif
    pSPARC->Etot += e; // add total d3 energy onto total energy
    #ifdef DEBUG
    if (rank == 0) {
        printf("D3 force =\n");
        for (i = 0; i < natom; i++) {
            printf("%18.14f %18.14f %18.14f\n", -pSPARC->d3Grads[3*i + 0], -pSPARC->d3Grads[3*i + 1], -pSPARC->d3Grads[3*i + 2]);
        }
    }
    #endif

    free(imgVec); free(imgIdx); free(inCN); free(pos); free(sp); free(r0);
    free(nbStart); free(nbJ); free(nbImg); free(nbD2); free(nbR);
    free(sqrtC6); free(dlnC6); free(FdivR6mulDC6); free(res);
}

double d3_dAng(double abDist2, double bcDist2, double acDist2, double abDist, double tDenomin25) {
    double dAng = -0.375*(abDist2*abDist2*abDist2 + abDist2*abDist2*(bcDist2 + acDist2)
        + abDist2*(3.0*bcDist2*bcDist2 + 2.0*bcDist2*acDist2 + 3.0*acDist2*acDist2)
        - 5.0*(bcDist2 - acDist2)*(bcDist2 - acDist2)*(bcDist2 + acDist2))
        / (abDist*tDenomin25);
    return dAng;
}
