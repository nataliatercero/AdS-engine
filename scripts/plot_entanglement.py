"""Plot the critical entanglement scaling printed by dmrg_entanglement_scaling.

Usage:
    dmrg_entanglement_scaling > scaling.txt
    python scripts/plot_entanglement.py scaling.txt docs/entanglement_scaling.png

The DMRG points are compared with the exact result for the same open chains,
obtained from the free-fermion (Majorana) solution of the transverse-field
Ising model.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np


def read_dmrg(path):
    """Return (N, S) from the three-column table in the app's output."""
    rows = []
    with open(path) as f:
        for line in f:
            fields = line.split()
            if len(fields) == 3 and fields[0].isdigit():
                rows.append((int(fields[0]), float(fields[2])))
    n, s = zip(*rows)
    return np.array(n), np.array(s)


def exact_half_chain_entropy(n, j=1.0, h=1.0):
    """Exact ground-state S(N/2) of the open TFIM from its Majorana correlations."""
    m = np.diag([h] * n) + np.diag([j] * (n - 1), 1)
    u, _, vt = np.linalg.svd(m)
    block = (u @ vt)[: n // 2, : n // 2]
    nu = np.clip(np.linalg.svd(block, compute_uv=False), 0.0, 1.0 - 1e-15)
    p, q = (1 + nu) / 2, (1 - nu) / 2
    return -(p * np.log(p) + q * np.log(q)).sum()


def main():
    source, target = sys.argv[1:3]
    n, s = read_dmrg(source)
    slope, intercept = np.polyfit(np.log(n), s, 1)

    grid = np.arange(10, 101, 2)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(grid, [exact_half_chain_entropy(k) for k in grid], color="0.6", label="Exact (free fermions)")
    ax.plot(grid, slope * np.log(grid) + intercept, "--", color="#00468c",
            label=f"Fit to DMRG: c = {6 * slope:.3f}")
    ax.plot(n, s, "o", color="#00468c", label="DMRG")
    ax.set_xscale("log")
    ax.set_xticks(n, [str(k) for k in n])
    ax.minorticks_off()
    ax.set_xlabel("Chain length N")
    ax.set_ylabel("Half-chain entropy S(N/2)")
    ax.set_title("Critical transverse-field Ising chain (h = J)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(target, dpi=160)


if __name__ == "__main__":
    main()
