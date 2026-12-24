# AdS-engine

[![CI](https://github.com/nataliatercero/AdS-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nataliatercero/AdS-engine/actions/workflows/ci.yml)

A C++20 implementation of the two-site density matrix renormalization group (DMRG) on
matrix product states (MPS). It finds ground states of the transverse-field Ising,
Heisenberg and Bose-Hubbard chains, and measures their entanglement entropy. Every model is
checked against exact results.

The long-term goal is to study entanglement and scrambling dynamics in quantum many-body
systems. The current version covers ground states only.

| Model | Physics reproduced | Checked against |
|---|---|---|
| Ising | Central charge of the critical point, area law | Free-fermion solution |
| Bose-Hubbard | Mott plateau in the filling | Exact diagonalisation, 12 sites |
| Heisenberg | Ground-state energy per site | Bethe ansatz |

## Central charge of the critical Ising chain

![Half-chain entropy versus chain length](docs/entanglement_scaling.png)

For a critical open chain cut in half, conformal field theory (Calabrese and Cardy)
predicts

$$S(N/2) = \frac{c}{6}\log\frac{2N}{\pi} + \text{const},$$

so the slope of $S(N/2)$ against $\log N$ gives the central charge $c$, which is $1/2$ for
the Ising model.

| N | S(N/2), DMRG | S(N/2), exact |
|---|---|---|
| 12 | 0.396516 | 0.396516 |
| 20 | 0.443799 | 0.443799 |
| 30 | 0.480031 | 0.480031 |
| 44 | 0.513530 | 0.513530 |
| 60 | 0.540293 | 0.540291 |
| 80 | 0.564897 | 0.564897 |

The fit gives **c = 0.532**. The 6% offset from 1/2 is a finite-size effect, not a DMRG
error: fitting the exact free-fermion entropies at the same sizes gives the same 0.532,
and the exact fit moves to 0.503 for N = 200 to 800 and to 0.501 for N = 1000 to 2000.

Ground-state energies for N = 50, compared with the exact free-fermion solution:

| Phase | DMRG | Exact |
|---|---|---|
| Gapped, h/J = 0.5 | -52.3065494510 | -52.3065494510 |
| Critical, h/J = 1 | -63.3011891553 | -63.3011891554 |

In the gapped phase the entropy is flat in the bulk of the chain (area law). At the
critical point it grows towards the centre.

## Mott plateau in the Bose-Hubbard chain

![Filling of the Bose-Hubbard chain against chemical potential](docs/bose_hubbard_filling.png)

Each point is the ground state of 12 sites with at most 3 bosons per site. With strong
repulsion (U/t = 10) the filling locks at one boson per site over a wide range of chemical
potential: adding a boson costs a finite energy, and the system is a Mott insulator. With weak
repulsion (U/t = 2) the filling rises in small steps, set only by the finite length.

All 29 DMRG points give the exact boson number. The width of the plateau, from the exact
energies $E(N+1) + E(N-1) - 2E(N)$ at one boson per site, is 4.88 t for U/t = 10 and 0.18 t for
U/t = 2.

The solver does not impose the number of bosons. Rounding errors are enough to move it
between sectors, so the filling is controlled with the chemical potential. The number still
changes slowly during the sweeps, so several starting fillings are tried and the lowest energy
is kept.

## Heisenberg chain

For the antiferromagnet, the energy difference between open chains of N and N - 10 sites
removes the contribution of the ends and approaches the infinite chain, solved by Bethe ansatz:

| N | Energy | [E(N) - E(N-10)] / 10 |
|---|---|---|
| 10 | -4.258035 | |
| 20 | -8.682473 | -0.442444 |
| 30 | -13.111356 | -0.442888 |
| 40 | -17.541473 | -0.443012 |
| Infinite, exact | | 1/4 - log 2 = -0.443147 |

## Models

All chains have open boundaries.

| Model | Hamiltonian | MPO bond dimension |
|---|---|---|
| Ising | $-J\sum Z_i Z_{i+1} - h\sum X_i$ | 3 |
| Heisenberg | $\sum (J_x S^x_i S^x_{i+1} + J_y S^y_i S^y_{i+1} + J_z S^z_i S^z_{i+1})$ | 5 |
| Bose-Hubbard | $-t\sum (b^\dagger_i b_{i+1} + \mathrm{h.c.}) + \frac{U}{2}\sum n_i(n_i-1) - \mu\sum n_i$ | 4 |

The three matrix product operators (MPO) share one builder for nearest-neighbour Hamiltonians.
The Heisenberg MPO stays real because $S^y S^y = -(iS^y)(iS^y)$ and $iS^y$ is a real matrix.

## How it works

1. The state is stored as an MPS of rank-3 tensors and brought to canonical form with SVDs.
2. At each bond, the two neighbouring tensors are merged and optimised together. The local
   ground state is found with a Lanczos-type solver ([Spectra](https://spectralib.org)).
3. The effective Hamiltonian is never built as a matrix. Only its action on a vector is
   computed, as four tensor contractions run on a thread pool.
4. The optimised tensor is split with an SVD and truncated by maximum bond dimension and a
   relative singular-value cutoff.
5. Left and right environments are updated during the sweep, and sweeps repeat until the
   energy change falls below the tolerance.

## Build

Requires CMake 3.24+, Git and a C++20 compiler (tested with GCC, on Windows through MinGW-w64
and on Linux in CI). Eigen 3.4.0 and Spectra 1.0.1 are downloaded by CMake.

```
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

## Programs

| Program | Purpose |
|---|---|
| `dmrg_ising` | Energy convergence and entropy profile for N = 50, gapped and critical |
| `dmrg_entanglement_scaling` | Entropy scaling and central-charge fit (takes a couple of minutes) |
| `dmrg_models heisenberg` | Heisenberg energies in the table above |
| `dmrg_models bose-hubbard <U/t> <mu/t> ...` | Filling and entropy for each chemical potential |
| `dmrg_benchmark` | Time per sweep for several chain lengths and bond dimensions |

To reproduce the figures (requires NumPy, SciPy and Matplotlib):

```
./build/dmrg_entanglement_scaling > scaling.txt
python scripts/plot_entanglement.py scaling.txt docs/entanglement_scaling.png
python scripts/plot_bose_hubbard.py docs/bose_hubbard_filling.png
```

The second figure reads the files in `data/`, which hold the output of `dmrg_models` and of the
independent `scripts/exact_bose_hubbard.py`.

## Tests

- **MPO:** the three Hamiltonians match dense matrices built independently, for up to 4 or 5 sites.
- **DMRG:** energies match exact diagonalisation to within 1e-8, for Ising (6 sites),
  Heisenberg (8 sites) and Bose-Hubbard (5 sites, two chemical potentials).
- **Entanglement:** product states have zero entropy and a Bell pair has log 2.
- **MPS, environments and effective Hamiltonian:** unit tests for each component.

## Layout

```
include/dmrg/   Public headers (mps, mpo, environment, solver)
src/            Implementation
apps/           Programs listed above
tests/          Unit tests
scripts/        Plotting and exact diagonalisation
data/           Data behind the Bose-Hubbard figure
```

## References

- S. R. White, *Density matrix formulation for quantum renormalization groups*,
  Phys. Rev. Lett. 69, 2863 (1992).
- U. Schollwöck, *The density-matrix renormalization group in the age of matrix product
  states*, Ann. Phys. 326, 96 (2011).
- M. P. A. Fisher et al., *Boson localization and the superfluid-insulator transition*,
  Phys. Rev. B 40, 546 (1989).
- P. Calabrese and J. Cardy, *Entanglement entropy and quantum field theory*,
  J. Stat. Mech. P06002 (2004).
