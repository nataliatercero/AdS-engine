#include <chrono>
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

}  // namespace

// Fixed sweep-count timing at the critical point (h=J, the hardest case: largest
// entanglement growth for a given N). energy_tol is set unreachable so every run
// does exactly `fixed_sweeps` sweeps regardless of convergence, keeping timings
// comparable across configurations and across compiler-flag experiments.
int main() {
    using Clock = std::chrono::steady_clock;

    const std::vector<Index> sizes = { 20, 40, 60 };
    const std::vector<Index> bonds = { 20, 40, 80 };
    const Index fixed_sweeps = 6;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "   N   chi  sweeps  wall_time_s  time_per_sweep_s\n";
    for (const Index n : sizes) {
        for (const Index chi : bonds) {
            const Mpo model = Mpo::transverse_field_ising(n, 1.0, 1.0);
            Mps psi = alternating_product_state(n);

            DmrgConfig config;
            config.max_bond_dim = chi;
            config.svd_cutoff = 1e-12;
            config.max_sweeps = fixed_sweeps;
            config.energy_tol = -1.0;  // unreachable: always run all fixed_sweeps

            DmrgSolver solver(psi, model, config);

            const auto t0 = Clock::now();
            solver.run();
            const auto t1 = Clock::now();
            const double seconds = std::chrono::duration<double>(t1 - t0).count();

            std::cout << std::setw(4) << n << "  " << std::setw(4) << chi << "  " << std::setw(6) << fixed_sweeps << "  "
                      << std::setw(11) << seconds << "  " << std::setw(16) << seconds / static_cast<double>(fixed_sweeps)
                      << '\n';
        }
    }
    return 0;
}
