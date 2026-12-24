"""Exact dynamics of the transverse-field Ising chain through free fermions.

H = -J sum Z Z - h sum X maps to free Majorana fermions, so states reached from
|+...+> are described by a 2N x 2N covariance matrix. This gives entropies and
out-of-time-order correlators at any length and time, to check dmrg_dynamics.

Running this file compares the formulas with the full state vector of 8 spins.
"""

import numpy as np


class IsingDynamics:
    def __init__(self, n, h, j=1.0):
        # Majorana operators a_i, b_i sit at 2i, 2i + 1 and H = (i/4) sum A_mn c_m c_n.
        a = np.zeros((2 * n, 2 * n))
        for i in range(n):
            a[2 * i, 2 * i + 1] = -2 * h
            if i + 1 < n:
                a[2 * i + 1, 2 * i + 2] = -2 * j
        a -= a.T
        self.n = n
        self.energies, self.modes = np.linalg.eigh(1j * a)
        self.initial = np.kron(np.eye(n), [[0.0, 1.0], [-1.0, 0.0]])  # covariance of |+...+>

    def rotation(self, t):
        return ((self.modes * np.exp(-1j * self.energies * t)) @ self.modes.conj().T).real

    def entropy(self, t, cut):
        """Entropy (nats) of the first `cut` sites at time t."""
        r = self.rotation(t)
        gamma = (r @ self.initial @ r.T)[: 2 * cut, : 2 * cut]
        p = (1 + np.clip(np.linalg.eigvalsh(1j * gamma), -1 + 1e-15, 1 - 1e-15)) / 2
        return float(-(p * np.log(p)).sum())

    def otoc(self, t, centre):
        """<W(t) X_j W(t) X_j> for every j, with W = X on site `centre`.

        X_c flips the sign of every Majorana operator except a_c and b_c, so W(t)
        keeps the state Gaussian.
        """
        signs = -np.ones(2 * self.n)
        signs[2 * centre : 2 * centre + 2] = 1.0
        r = self.rotation(t)
        total = r.T @ (signs[:, None] * r)
        gamma = total @ self.initial @ total.T
        return np.array([gamma[2 * i, 2 * i + 1] for i in range(self.n)])


def _check():
    n, h, t, centre = 8, 1.0, 1.7, 3
    x, z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])

    def on(ops):
        full = np.eye(1)
        for i in range(n):
            full = np.kron(full, ops.get(i, np.eye(2)))
        return full

    ham = -sum(on({i: z, i + 1: z}) for i in range(n - 1)) - h * sum(on({i: x}) for i in range(n))
    e, v = np.linalg.eigh(ham)
    u = (v * np.exp(-1j * e * t)) @ v.T
    start = np.full(2**n, 2 ** (-n / 2))
    exact = IsingDynamics(n, h)

    for cut in range(1, n):
        p = np.linalg.svd((u @ start).reshape(2**cut, -1), compute_uv=False) ** 2
        p = p[p > 1e-300]
        assert abs(exact.entropy(t, cut) + (p * np.log(p)).sum()) < 1e-9
    w = u.conj().T @ on({centre: x}) @ u
    reference = [np.vdot(start, w @ on({i: x}) @ w @ on({i: x}) @ start).real for i in range(n)]
    assert np.allclose(exact.otoc(t, centre), reference, atol=1e-9)
    print("Free-fermion entropies and OTOCs match the full state vector.")


if __name__ == "__main__":
    _check()
