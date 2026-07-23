#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

#include "dmrg/mpo/mpo.hpp"
#include "dmrg/mps/mps.hpp"
#include "dmrg/solver/dmrg.hpp"

namespace {

using dmrg::DmrgConfig;
using dmrg::DmrgSolver;
using dmrg::Index;
using dmrg::Mpo;
using dmrg::Mps;
using dmrg::Scalar;

Mps alternating_product_state(Index n) {
    std::vector<dmrg::Tensor3> sites;
    sites.reserve(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
        dmrg::Tensor3 t(1, 2, 1);
        t.setZero();
        t(0, i % 2, 0) = 1.0;
        sites.push_back(std::move(t));
    }
    return Mps(std::move(sites));
}

// Ground-state entanglement entropy at the central cut of a critical (h=J)
// transverse-field Ising chain of length n (n even, so the cut sits exactly
// at the symmetric midpoint).
Scalar central_cut_entropy(Index n, Index max_bond_dim, Index max_sweeps) {
    const Mpo model = Mpo::transverse_field_ising(n, 1.0, 1.0);
    Mps psi = alternating_product_state(n);

    DmrgConfig config;
    config.max_bond_dim = max_bond_dim;
    config.svd_cutoff = 1e-10;
    config.max_sweeps = max_sweeps;
    config.energy_tol = 1e-11;

    DmrgSolver solver(psi, model, config);
    solver.run();

    return dmrg::von_neumann_entropy(psi.schmidt_values(n / 2));
}

}  // namespace

// Calabrese-Cardy for a critical open chain, interval touching one boundary:
//   S(N/2) = (c/6) * log(2N/pi) + const
// so S(N/2) vs log(N) is linear with slope c/6. The Ising CFT has c = 1/2;
// this recovers that central charge purely from the MPS entanglement
// spectrum, with no CFT input beyond the fitting ansatz -- the numerical
// bridge from the lattice model to the continuum field theory that AdS/CFT
// (Ryu-Takayanagi) then relates to bulk geometry.
int main() {
    const std::vector<Index> sizes = { 12, 20, 30, 44, 60, 80 };
    const Index max_bond_dim = 64;
    const Index max_sweeps = 20;

    std::vector<Scalar> log_n, entropy;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "   N     log(N)     S(N/2)\n";
    for (const Index n : sizes) {
        const Scalar s = central_cut_entropy(n, max_bond_dim, max_sweeps);
        const Scalar ln = std::log(static_cast<Scalar>(n));
        log_n.push_back(ln);
        entropy.push_back(s);
        std::cout << std::setw(4) << n << "  " << ln << "  " << s << '\n';
    }

    // Ordinary least squares fit: S = slope * log(N) + intercept.
    const std::size_t m = log_n.size();
    Scalar mean_x = 0.0, mean_y = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
        mean_x += log_n[i];
        mean_y += entropy[i];
    }
    mean_x /= static_cast<Scalar>(m);
    mean_y /= static_cast<Scalar>(m);

    Scalar num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
        num += (log_n[i] - mean_x) * (entropy[i] - mean_y);
        den += (log_n[i] - mean_x) * (log_n[i] - mean_x);
    }
    const Scalar slope = num / den;
    const Scalar intercept = mean_y - slope * mean_x;
    const Scalar c_estimate = 6.0 * slope;

    std::cout << "\nFit: S(N/2) = " << slope << " * log(N) + " << intercept << '\n';
    std::cout << "Estimated central charge c = 6 * slope = " << c_estimate << '\n';
    std::cout << "Ising CFT exact value:       c = 0.5\n";

    return 0;
}
