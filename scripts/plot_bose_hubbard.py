"""Plot the filling of the Bose-Hubbard chain against the chemical potential.

Usage: python scripts/plot_bose_hubbard.py docs/bose_hubbard_filling.png

Reads data/bose_hubbard_{dmrg,exact}_u{10,2}.csv. The DMRG points come from
dmrg_models; the exact energies come from exact_bose_hubbard.py.
"""

import csv
import sys

import matplotlib.pyplot as plt
import numpy as np

SITES = 12


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def main():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
    for ax, u, title in zip(axes, (10, 2), ("U/t = 10: Mott plateau", "U/t = 2: superfluid regime")):
        dmrg = read(f"data/bose_hubbard_dmrg_u{u}.csv")
        exact = read(f"data/bose_hubbard_exact_u{u}.csv")
        grid = np.linspace(dmrg["mu"].min(), dmrg["mu"].max(), 2000)
        grand = exact["energy"][None, :] - grid[:, None] * exact["bosons"][None, :]
        ax.plot(grid, exact["bosons"][grand.argmin(axis=1)] / SITES, color="0.6", label="Exact diagonalisation")
        ax.plot(dmrg["mu"], dmrg["bosons"] / SITES, "o", color="#00468c", label="DMRG")
        ax.set_title(title)
        ax.set_xlabel("Chemical potential μ/t")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Bosons per site")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=160)


if __name__ == "__main__":
    main()
