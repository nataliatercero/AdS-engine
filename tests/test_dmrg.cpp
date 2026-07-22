#include "dmrg/solver/dmrg.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using dmrg::DmrgConfig;
using dmrg::DmrgSolver;
using dmrg::Index;
using dmrg::Matrix;
using dmrg::Mpo;
using dmrg::Mps;
using dmrg::Scalar;
using dmrg::Tensor3;

// Contract the MPO chain into a dense (2^n x 2^n) matrix (same construction used
// and validated in test_mpo.cpp), then diagonalize it exactly to get a ground
// truth energy independent of the DMRG machinery under test.
Matrix dense_hamiltonian(const Mpo& h) {
    const Index n = h.length();
    Index dim = 1;
    for (Index i = 0; i < n; ++i) dim *= h.site(i).dimension(1);

    Matrix result = Matrix::Zero(dim, dim);
    std::vector<Index> ket(static_cast<std::size_t>(n)), bra(static_cast<std::size_t>(n));

    for (Index row = 0; row < dim; ++row) {
        Index rem = row;
        for (Index i = n - 1; i >= 0; --i) {
            bra[static_cast<std::size_t>(i)] = rem % h.site(i).dimension(1);
            rem /= h.site(i).dimension(1);
        }
        for (Index col = 0; col < dim; ++col) {
            Index remc = col;
            for (Index i = n - 1; i >= 0; --i) {
                ket[static_cast<std::size_t>(i)] = remc % h.site(i).dimension(2);
                remc /= h.site(i).dimension(2);
            }

            std::vector<Scalar> acc = { 1.0 };
            for (Index i = 0; i < n; ++i) {
                const auto& w = h.site(i);
                const Index bond_r = w.dimension(3);
                std::vector<Scalar> next(static_cast<std::size_t>(bond_r), 0.0);
                for (Index r = 0; r < bond_r; ++r) {
                    Scalar s = 0.0;
                    for (Index l = 0; l < w.dimension(0); ++l)
                        s += acc[static_cast<std::size_t>(l)] * w(l, bra[static_cast<std::size_t>(i)], ket[static_cast<std::size_t>(i)], r);
                    next[static_cast<std::size_t>(r)] = s;
                }
                acc = std::move(next);
            }
            result(row, col) = acc[0];
        }
    }
    return result;
}

Mps alternating_product_state(Index n) {
    std::vector<Tensor3> sites;
    sites.reserve(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
        Tensor3 t(1, 2, 1);
        t.setZero();
        t(0, i % 2, 0) = 1.0;
        sites.push_back(std::move(t));
    }
    return Mps(std::move(sites));
}

bool close(Scalar a, Scalar b, Scalar tol) { return std::abs(a - b) < tol; }

}  // namespace

int main() {
    const Index n = 6;
    const Scalar j = 1.3, h = 0.7;

    const Mpo model = Mpo::transverse_field_ising(n, j, h);

    const Matrix dense = dense_hamiltonian(model);
    Eigen::SelfAdjointEigenSolver<Matrix> exact(dense);
    const Scalar exact_ground_energy = exact.eigenvalues()(0);

    Mps psi = alternating_product_state(n);

    DmrgConfig config;
    config.max_bond_dim = 32;  // >= 2^(n/2), exact for n=6
    config.svd_cutoff = 1e-13;
    config.max_sweeps = 20;
    config.energy_tol = 1e-11;

    DmrgSolver solver(psi, model, config);
    const Scalar dmrg_energy = solver.run();

    std::cout << "exact ground energy: " << exact_ground_energy << '\n';
    std::cout << "dmrg  ground energy: " << dmrg_energy << '\n';

    if (!close(dmrg_energy, exact_ground_energy, 1e-8)) {
        std::cerr << "DmrgSolver::run: energy mismatch, |diff| = " << std::abs(dmrg_energy - exact_ground_energy) << '\n';
        return EXIT_FAILURE;
    }

    std::cout << "All dmrg tests passed.\n";
    return EXIT_SUCCESS;
}
