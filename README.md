# AdS-engine

[![CI](https://github.com/nataliatercero/AdS-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nataliatercero/AdS-engine/actions/workflows/ci.yml)

Tensor networks for quantum many-body physics, written from scratch in C++20: ground states
with DMRG, real-time dynamics with TEBD, and the spreading of quantum information measured with
out-of-time-order correlators. Every result is checked against an exact solution.

![Scrambling light cones in an integrable and a non-integrable chain of 41 spins](docs/scrambling.png)

*One spin of a 41-spin chain is perturbed. The colour shows where the perturbation is felt later.
It spreads inside a light cone (dashed: the maximum speed 2J of the integrable chain). In the
integrable chain it passes and leaves the centre almost as it was. In the non-integrable chain
the information stays scrambled inside the cone. Storing the full state of 41 spins would take
35 TB; this simulation runs on a personal computer.*

| Result | Checked against |
|---|---|
| Scrambling light cones (OTOC), 41 spins | Free-fermion solution |
| Entanglement growth after a quench, 60 spins | Free-fermion solution |
| Central charge of the critical Ising chain | Free-fermion solution |
| Mott plateau of the Bose-Hubbard chain | Exact diagonalisation, 12 sites |
| Heisenberg ground-state energy per site | Bethe ansatz |

## Where classical simulation breaks down

![Entanglement entropy after a quench for several bond dimensions](docs/entanglement_quench.png)

Sixty spins start in a product state and evolve with the critical Ising Hamiltonian. The
entanglement between the two halves grows linearly in time. A matrix product state of bond
dimension χ can hold an entropy of at most log χ, so every simulation follows the exact curve and
then falls away from it:

| χ | Time at which the error in the entropy reaches 1% (1/J) |
|---|---|
| 16 | 3.2 |
| 32 | 4.0 |
| 64 | 4.8 |
| 128 | 5.8 |

Doubling the memory buys only a constant amount of extra time. This exponential cost is the reason
why quantum dynamics is hard for classical computers, and a natural task for quantum simulators.

## Scrambling

The out-of-time-order correlator

$$F_j(t) = \langle W(t)\, X_j\, W(t)\, X_j \rangle, \qquad W(t) = e^{iHt}\, X_c\, e^{-iHt}$$

is 1 while the perturbation $X_c$ has not reached site $j$, and drops when the two operators stop
commuting. The initial state has every spin along $x$, so $X_j = 1$ and

$$F_j(t) = \langle\varphi| X_j |\varphi\rangle, \qquad |\varphi\rangle = e^{iHt}\, X_c\, e^{-iHt}|\psi\rangle.$$

One evolution forward and one backward therefore give the correlator for all sites at once.
The Hamiltonian is

$$H = -J\sum_i Z_i Z_{i+1} - h\sum_i X_i - g\sum_i Z_i, \qquad h = J,$$

which is solvable with free fermions for $g = 0$ and is not integrable for $g = 0.5J$.

For $g = 0$ the 41-spin result differs from the exact correlator by at most 0.003, at any site and
time. For $g = 0.5J$ there is no exact solution to compare with; halving χ from 128 to 64 changes
the correlator by less than 0.02.

This is the same protocol as in [QSimCore-Chaos](https://github.com/nataliatercero/QSimCore-Chaos),
which stores the full state vector and is limited to small registers.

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

### Ground states: two-site DMRG

1. The state is stored as an MPS of rank-3 tensors and brought to canonical form with SVDs.
2. At each bond, the two neighbouring tensors are merged and optimised together. The local
   ground state is found with a Lanczos-type solver ([Spectra](https://spectralib.org)).
3. The effective Hamiltonian is never built as a matrix. Only its action on a vector is
   computed, as four tensor contractions run on a thread pool.
4. The optimised tensor is split with an SVD and truncated by maximum bond dimension and a
   relative singular-value cutoff.
5. Left and right environments are updated during the sweep, and sweeps repeat until the
   energy change falls below the tolerance.

### Real-time evolution: TEBD

1. The Hamiltonian is split into terms on even and odd bonds, and $e^{-iH\,dt}$ becomes a sequence
   of two-site gates (second-order Trotter decomposition, with error proportional to $dt^2$).
2. After each gate the state is split with an SVD and truncated. The orthogonality centre is
   always at the gate, which makes the truncation optimal.
3. The weight discarded in every truncation is accumulated and reported, as a measure of how far
   the result can be trusted.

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
| `dmrg_dynamics quench <N> <h> <g> <dt> <t_max> <chi>` | Entropy of every cut after a quench |
| `dmrg_dynamics otoc <N> <h> <g> <dt> <t_max> <samples> <chi>` | Out-of-time-order correlator for every site |
| `dmrg_benchmark` | Time per sweep for several chain lengths and bond dimensions |

To reproduce the figures (requires NumPy, SciPy and Matplotlib):

```
./build/dmrg_entanglement_scaling > scaling.txt
python scripts/plot_entanglement.py scaling.txt docs/entanglement_scaling.png
python scripts/plot_bose_hubbard.py docs/bose_hubbard_filling.png
python scripts/plot_dynamics.py docs
```

The last two scripts read the files in `data/`, which hold the output of `dmrg_models`,
`dmrg_dynamics` and the independent `scripts/exact_bose_hubbard.py`. The dynamics data come from:

```
dmrg_dynamics otoc 41 1 0 0.05 5 25 128      # integrable
dmrg_dynamics otoc 41 1 0.5 0.05 5 25 128    # non-integrable
dmrg_dynamics quench 60 1 0 0.05 8 <chi>     # chi = 16, 32, 64, 128
```

The runs with χ = 128 take about 10 minutes each.

## Tests

- **MPO:** the three Hamiltonians match dense matrices built independently, for up to 4 or 5 sites.
- **DMRG:** energies match exact diagonalisation to within 1e-8, for Ising (6 sites),
  Heisenberg (8 sites) and Bose-Hubbard (5 sites, two chemical potentials).
- **Dynamics:** state, entropies and OTOC match the exact evolution of 8 spins, and the Trotter error
  falls by a factor of 4 when the time step is halved.
- **Entanglement:** product states have zero entropy and a Bell pair has log 2.
- **MPS, environments and effective Hamiltonian:** unit tests for each component.

## Layout

```
include/dmrg/   Public headers (mps, mpo, environment, solver, dynamics)
src/            Implementation
apps/           Programs listed above
tests/          Unit tests
scripts/        Plotting and exact reference solutions
data/           Data behind the figures
```

## References

- S. R. White, *Density matrix formulation for quantum renormalization groups*,
  Phys. Rev. Lett. 69, 2863 (1992).
- G. Vidal, *Efficient simulation of one-dimensional quantum many-body systems*,
  Phys. Rev. Lett. 93, 040502 (2004).
- U. Schollwöck, *The density-matrix renormalization group in the age of matrix product
  states*, Ann. Phys. 326, 96 (2011).
- M. P. A. Fisher et al., *Boson localization and the superfluid-insulator transition*,
  Phys. Rev. B 40, 546 (1989).
- P. Calabrese and J. Cardy, *Evolution of entanglement entropy in one-dimensional systems*,
  J. Stat. Mech. P04010 (2005).
- C.-J. Lin and O. I. Motrunich, *Out-of-time-ordered correlators in a quantum Ising chain*,
  Phys. Rev. B 97, 144304 (2018).
- P. Calabrese and J. Cardy, *Entanglement entropy and quantum field theory*,
  J. Stat. Mech. P06002 (2004).
