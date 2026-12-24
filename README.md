# AdS-engine

[![CI](https://github.com/nataliatercero/AdS-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nataliatercero/AdS-engine/actions/workflows/ci.yml)

A C++20 implementation of the two-site density matrix renormalization group (DMRG) on
matrix product states (MPS). It finds the ground state of the open transverse-field Ising
chain and measures its entanglement entropy, including the logarithmic scaling at the
critical point that reveals the central charge of the underlying conformal field theory.

The long-term goal is to study entanglement and scrambling dynamics in quantum many-body
systems. The current version covers ground states only.

## Result: central charge of the critical Ising chain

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

## Model

$$H = -J\sum_i Z_i Z_{i+1} - h\sum_i X_i$$

with open boundaries, written as a matrix product operator (MPO) of bond dimension 3. The
critical point is at $h = J$.

The interface also declares Heisenberg and Bose-Hubbard MPOs. They are **not implemented
yet** and throw `std::logic_error`.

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
| `dmrg_benchmark` | Time per sweep for several chain lengths and bond dimensions |

To reproduce the figure (requires NumPy and Matplotlib):

```
./build/dmrg_entanglement_scaling > scaling.txt
python scripts/plot_entanglement.py scaling.txt docs/entanglement_scaling.png
```

## Tests

- **MPO:** matches the Ising Hamiltonian built directly as a dense matrix, for up to 4 sites.
- **DMRG:** the energy matches exact diagonalisation for 6 sites, to within 1e-8.
- **Entanglement:** product states have zero entropy and a Bell pair has log 2.
- **MPS, environments and effective Hamiltonian:** unit tests for each component.

## Layout

```
include/dmrg/   Public headers (mps, mpo, environment, solver)
src/            Implementation
apps/           Programs listed above
tests/          Unit tests
scripts/        Plotting
```

## References

- S. R. White, *Density matrix formulation for quantum renormalization groups*,
  Phys. Rev. Lett. 69, 2863 (1992).
- U. Schollwöck, *The density-matrix renormalization group in the age of matrix product
  states*, Ann. Phys. 326, 96 (2011).
- P. Calabrese and J. Cardy, *Entanglement entropy and quantum field theory*,
  J. Stat. Mech. P06002 (2004).
