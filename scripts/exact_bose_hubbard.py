"""Exact ground energies of the open Bose-Hubbard chain, one boson number at a time.

Independent check of dmrg_models: sparse diagonalisation in the occupation basis.
Usage: python scripts/exact_bose_hubbard.py U [N_min N_max]
"""
import sys

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh

SITES, N_MAX = 12, 3


def ground_energy(bosons, u, t=1.0):
    base = N_MAX + 1
    codes = np.zeros(1, dtype=np.int64)
    totals = np.zeros(1, dtype=np.int64)
    for site in range(SITES):  # grow the basis site by site, discarding hopeless branches
        codes = (codes[:, None] * base + np.arange(base)).ravel()
        totals = (totals[:, None] + np.arange(base)).ravel()
        keep = (totals <= bosons) & (totals + N_MAX * (SITES - site - 1) >= bosons)
        codes, totals = codes[keep], totals[keep]

    dim = len(codes)
    place = base ** np.arange(SITES)
    occ = (codes[:, None] // place) % base
    h = diags(0.5 * u * (occ * (occ - 1)).sum(axis=1)).tocsr()
    for i in range(SITES - 1):
        ok = (occ[:, i] > 0) & (occ[:, i + 1] < N_MAX)
        amplitude = -t * np.sqrt(occ[ok, i] * (occ[ok, i + 1] + 1))
        rows = np.searchsorted(codes, codes[ok] - place[i] + place[i + 1])
        hop = coo_matrix((amplitude, (rows, np.nonzero(ok)[0])), shape=(dim, dim)).tocsr()
        h = h + hop + hop.T
    if dim < 50:
        return np.linalg.eigvalsh(h.toarray())[0]
    return eigsh(h, k=1, which="SA", tol=1e-9, return_eigenvectors=False)[0]


if __name__ == "__main__":
    u = float(sys.argv[1])
    lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 18)
    for n in range(lo, hi + 1):
        print(n, f"{ground_energy(n, u):.8f}", flush=True)
