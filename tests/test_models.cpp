// Checks the Heisenberg and Bose-Hubbard models against Hamiltonians built directly
// in the occupation basis, without using any MPO or tensor-network code.
#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "dmrg/mpo/mpo.hpp"
#include "dmrg/mps/mps.hpp"
#include "dmrg/solver/dmrg.hpp"

namespace {

using namespace dmrg;
using State = std::vector<Index>;

State decode(Index code, Index n, Index d) {
    State s(static_cast<std::size_t>(n));
    for (Index i = n - 1; i >= 0; --i, code /= d) s[static_cast<std::size_t>(i)] = code % d;
    return s;
}

Index encode(const State& s, Index d) {
    Index code = 0;
    for (const Index v : s) code = code * d + v;
    return code;
}

Index power(Index base, Index exponent) {
    Index r = 1;
    while (exponent-- > 0) r *= base;
    return r;
}

// Dense matrix represented by the MPO, contracted element by element.
Matrix dense_from_mpo(const Mpo& h, Index d) {
    const Index n = h.length();
    const Index dim = power(d, n);
    Matrix result(dim, dim);
    for (Index row = 0; row < dim; ++row) {
        const State bra = decode(row, n, d);
        for (Index col = 0; col < dim; ++col) {
            const State ket = decode(col, n, d);
            std::vector<Scalar> acc = { 1.0 };
            for (Index i = 0; i < n; ++i) {
                const Tensor4& w = h.site(i);
                std::vector<Scalar> next(static_cast<std::size_t>(w.dimension(MpoRight)), 0.0);
                for (Index l = 0; l < w.dimension(MpoLeft); ++l)
                    for (Index r = 0; r < w.dimension(MpoRight); ++r)
                        next[static_cast<std::size_t>(r)] += acc[static_cast<std::size_t>(l)] *
                            w(l, bra[static_cast<std::size_t>(i)], ket[static_cast<std::size_t>(i)], r);
                acc = std::move(next);
            }
            result(row, col) = acc[0];
        }
    }
    return result;
}

// Spin 1/2 with 0 = up, 1 = down. Flipping both spins of a bond has amplitude
// (Jx + Jy)/4 when they are antiparallel and (Jx - Jy)/4 when they are parallel.
Matrix reference_heisenberg(Index n, Scalar jx, Scalar jy, Scalar jz) {
    const Index dim = power(2, n);
    Matrix h = Matrix::Zero(dim, dim);
    for (Index col = 0; col < dim; ++col) {
        const State s = decode(col, n, 2);
        for (std::size_t i = 0; i + 1 < s.size(); ++i) {
            const bool parallel = s[i] == s[i + 1];
            h(col, col) += parallel ? 0.25 * jz : -0.25 * jz;
            State flipped = s;
            flipped[i] = 1 - s[i];
            flipped[i + 1] = 1 - s[i + 1];
            h(encode(flipped, 2), col) += 0.25 * (parallel ? jx - jy : jx + jy);
        }
    }
    return h;
}

Matrix reference_bose_hubbard(Index n, Index n_max, Scalar t, Scalar u, Scalar mu) {
    const Index d = n_max + 1;
    const Index dim = power(d, n);
    Matrix h = Matrix::Zero(dim, dim);
    for (Index col = 0; col < dim; ++col) {
        const State s = decode(col, n, d);
        for (const Index k : s) h(col, col) += 0.5 * u * static_cast<Scalar>(k * (k - 1)) - mu * static_cast<Scalar>(k);
        for (std::size_t i = 0; i + 1 < s.size(); ++i) {
            for (const auto& [from, to] : { std::pair{ i, i + 1 }, std::pair{ i + 1, i } }) {
                if (s[from] == 0 || s[to] == n_max) continue;
                State hopped = s;
                --hopped[from];
                ++hopped[to];
                h(encode(hopped, d), col) -= t * std::sqrt(static_cast<Scalar>(s[from] * (s[to] + 1)));
            }
        }
    }
    return h;
}

Scalar exact_ground_energy(const Matrix& h) {
    return Eigen::SelfAdjointEigenSolver<Matrix>(h, Eigen::EigenvaluesOnly).eigenvalues()(0);
}

Scalar dmrg_energy(const Mpo& h, Index d, const std::function<Index(Index)>& initial) {
    std::vector<Tensor3> sites;
    for (Index i = 0; i < h.length(); ++i) {
        Tensor3 a(1, d, 1);
        a.setZero();
        a(0, initial(i), 0) = 1.0;
        sites.push_back(std::move(a));
    }
    Mps psi(std::move(sites));
    DmrgConfig config;
    config.max_bond_dim = 64;
    config.svd_cutoff = 1e-13;
    config.max_sweeps = 30;
    config.energy_tol = 1e-12;
    return DmrgSolver(psi, h, config).run();
}

bool check(const std::string& name, Scalar error, Scalar tolerance) {
    std::cout << name << ": error " << error << '\n';
    if (error < tolerance) return true;
    std::cerr << name << ": FAILED (tolerance " << tolerance << ")\n";
    return false;
}

}  // namespace

int main() {
    bool ok = true;

    // MPO against the directly built matrix, with unequal couplings so that a mix-up
    // between terms cannot cancel out.
    for (const Index n : { Index(1), Index(2), Index(3), Index(5) }) {
        const Matrix diff = dense_from_mpo(Mpo::heisenberg(n, 0.9, 0.4, 1.3), 2) - reference_heisenberg(n, 0.9, 0.4, 1.3);
        ok &= check("Heisenberg MPO, n=" + std::to_string(n), diff.cwiseAbs().maxCoeff(), 1e-12);
    }
    for (const Index n : { Index(1), Index(2), Index(3), Index(4) }) {
        const Matrix diff = dense_from_mpo(Mpo::bose_hubbard(n, 3, 0.7, 2.1, 0.3), 4) - reference_bose_hubbard(n, 3, 0.7, 2.1, 0.3);
        ok &= check("Bose-Hubbard MPO, n=" + std::to_string(n), diff.cwiseAbs().maxCoeff(), 1e-12);
    }

    // DMRG against exact diagonalisation. Quantum numbers are not imposed by the
    // solver, so the reference is the ground state of the full Hilbert space.
    {
        const Index n = 8;
        const Scalar exact = exact_ground_energy(reference_heisenberg(n, 1.0, 1.0, 1.0));
        const Scalar found = dmrg_energy(Mpo::heisenberg(n, 1.0, 1.0, 1.0), 2, [](Index i) { return i % 2; });
        ok &= check("Heisenberg DMRG energy, n=8", std::abs(found - exact), 1e-8);
    }
    for (const Scalar mu : { 0.0, 1.0 }) {  // ground states with 4 and 5 bosons
        const Index n = 5, n_max = 3;
        const Scalar exact = exact_ground_energy(reference_bose_hubbard(n, n_max, 1.0, 4.0, mu));
        const Scalar found = dmrg_energy(Mpo::bose_hubbard(n, n_max, 1.0, 4.0, mu), n_max + 1, [](Index) { return Index(1); });
        ok &= check("Bose-Hubbard DMRG energy, n=5, mu=" + std::to_string(mu), std::abs(found - exact), 1e-8);
    }

    if (!ok) return EXIT_FAILURE;
    std::cout << "All model tests passed.\n";
    return EXIT_SUCCESS;
}
