"""Plot the scrambling light cones and the entanglement growth after a quench.

Usage: python scripts/plot_dynamics.py docs

Reads the output of dmrg_dynamics stored in data/ and compares it with the exact
free-fermion solution.
"""

import csv
import sys

import matplotlib.pyplot as plt
import numpy as np

from exact_ising_dynamics import IsingDynamics

BLUES = ("#9dbbe0", "#6d9acf", "#3f78b8", "#0b335f")


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))[1:]
    data = np.array(rows, dtype=float)
    return data[:, 0], data[:, 2], data[:, 3:]  # time, discarded weight, one column per site or cut


def edges(values):
    step = values[1] - values[0]
    return np.append(values, values[-1] + step) - step / 2


def plot_scrambling(target):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharey=True, layout="constrained")
    for ax, name, title in zip(axes, ("integrable", "chaotic"), ("Integrable (g = 0)", "Non-integrable (g = 0.5 J)")):
        t, _, f = read(f"data/otoc_{name}.csv")
        x = np.arange(f.shape[1]) - f.shape[1] // 2
        image = ax.pcolormesh(edges(x), edges(t), 1 - f, cmap="Blues", vmin=0, vmax=1.2, rasterized=True)
        for sign in (-1, 1):
            ax.plot(sign * 2 * t, t, "--", color="0.35", lw=1)
        ax.set_xlim(-15.5, 15.5)
        ax.set_ylim(0, t[-1])
        ax.set_title(title)
        ax.set_xlabel("Distance from the perturbed spin")
    axes[0].set_ylabel("Time (1/J)")
    fig.colorbar(image, ax=axes, label="1 - F (0: not reached by the perturbation)", extend="max")
    fig.savefig(target, dpi=160)
    plt.close(fig)

    t, lost, f = read("data/otoc_integrable.csv")
    exact = IsingDynamics(f.shape[1], 1.0)
    error = [abs(row - exact.otoc(time, f.shape[1] // 2)).max() for time, row in zip(t, f)]
    for time, e, w in zip(t, error, lost):
        print(f"OTOC t={time:.2f}  max error {e:.1e}  discarded weight {w:.1e}")


def plot_quench(target):
    fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
    n = 60
    exact = IsingDynamics(n, 1.0)
    grid = np.arange(0, 8.01, 0.1)
    ax.plot(grid, [exact.entropy(t, n // 2) for t in grid], color="0.55", lw=4, alpha=0.6, label="Exact (free fermions)")
    for chi, color in zip((16, 32, 64, 128), BLUES):
        t, _, s = read(f"data/quench_chi{chi}.csv")
        half = s[:, n // 2 - 1]
        reference = np.array([exact.entropy(time, n // 2) for time in t])
        ax.plot(t, half, color=color, lw=2)
        ax.annotate(f"χ = {chi}", (t[-1], half[-1]), xytext=(6, 0), textcoords="offset points", va="center")
        early = [k for k in range(1, len(t)) if abs(half[k] - reference[k]) > 0.01 * reference[k]]
        print(f"quench chi={chi:3d}: 1% error reached at t = {t[early[0]] if early else None}")
    ax.set_xlabel("Time (1/J)")
    ax.set_ylabel("Half-chain entropy (nats)")
    ax.set_title("60 spins after a quench to the critical point")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(target, dpi=160)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "docs"
    plot_scrambling(f"{folder}/scrambling.png")
    plot_quench(f"{folder}/entanglement_quench.png")
