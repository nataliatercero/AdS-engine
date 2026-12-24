#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dmrg/environment/environment.hpp"
#include "dmrg/mpo/mpo.hpp"
#include "dmrg/mps/mps.hpp"
#include "dmrg/solver/dmrg.hpp"

namespace {

using namespace dmrg;

struct Result {
    Scalar energy;
    Mps psi;
};

// <psi| h |psi> for a normalised state.
Scalar expectation(const Mps& psi, const Mpo& h) {
    Tensor3 env = Environment::boundary(1);
    for (Index i = 0; i < psi.length(); ++i) env = Environment::update_left(env, psi.site(i), h.site(i));
    return env(0, 0, 0);
}

// DMRG from the product state whose site i is in level initial(i).
Result ground_state(const Mpo& h, Index d, Index max_bond_dim, const std::function<Index(Index)>& initial) {
    std::vector<Tensor3> sites;
    for (Index i = 0; i < h.length(); ++i) {
        Tensor3 a(1, d, 1);
        a.setZero();
        a(0, initial(i), 0) = 1.0;
        sites.push_back(std::move(a));
    }
    Result result{ 0.0, Mps(std::move(sites)) };

    DmrgConfig config;
    config.max_bond_dim = max_bond_dim;
    config.svd_cutoff = 1e-9;
    config.max_sweeps = 20;
    config.energy_tol = 1e-8;
    result.energy = DmrgSolver(result.psi, h, config).run();
    return result;
}

void heisenberg_energy_per_site() {
    // Boundary energies cancel in the difference between two open chains, which leaves
    // an estimate of the energy per site of the infinite chain.
    std::cout << "Heisenberg antiferromagnet (J = 1)\n   N        energy   (E(N) - E(N-10)) / 10\n";
    Scalar previous = 0.0;
    for (const Index n : { Index(10), Index(20), Index(30), Index(40) }) {
        const Scalar energy = ground_state(Mpo::heisenberg(n, 1.0, 1.0, 1.0), 2, 60, [](Index i) { return i % 2; }).energy;
        std::cout << std::setw(4) << n << "  " << std::setw(12) << energy;
        if (n > 10) std::cout << "  " << std::setw(12) << (energy - previous) / 10.0;
        std::cout << '\n' << std::flush;
        previous = energy;
    }
    std::cout << "Bethe ansatz, infinite chain: 1/4 - log(2) = " << 0.25 - std::log(2.0) << "\n\n";
}

void bose_hubbard_density(Scalar u, const std::vector<Scalar>& mus) {
    const Index n = 12, n_max = 3;
    const Mpo number = Mpo::bose_hubbard(n, n_max, 0.0, 0.0, -1.0);

    std::cout << "Bose-Hubbard, " << n << " sites, U/t = " << u << "\n  mu/t   bosons   S(N/2)\n";
    for (const Scalar mu : mus) {
        // The boson number changes slowly from a product state of fixed filling, so
        // several fillings are tried and the lowest energy is kept.
        const Mpo h = Mpo::bose_hubbard(n, n_max, 1.0, u, mu);
        Result best = ground_state(h, n_max + 1, 40, [](Index) { return Index(1); });
        for (Index bosons = n / 2; bosons <= 3 * n / 2; ++bosons) {
            if (bosons == n) continue;
            Result r = ground_state(h, n_max + 1, 40, [&](Index i) { return (i + 1) * bosons / n - i * bosons / n; });
            if (r.energy < best.energy - 1e-7) best = std::move(r);
        }
        std::cout << std::setw(6) << mu << "  " << std::setw(7) << expectation(best.psi, number) << "  "
                  << von_neumann_entropy(best.psi.schmidt_values(n / 2)) << '\n' << std::flush;
    }
    std::cout << '\n';
}

}  // namespace

// Usage: dmrg_models heisenberg
//        dmrg_models bose-hubbard <U/t> <mu/t> [<mu/t> ...]
int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    try {
        if (args.size() == 1 && args[0] == "heisenberg") {
            std::cout << std::fixed << std::setprecision(6);
            heisenberg_energy_per_site();
            return 0;
        }
        if (args.size() >= 3 && args[0] == "bose-hubbard") {
            std::vector<Scalar> mus;
            for (std::size_t i = 2; i < args.size(); ++i) mus.push_back(std::stod(args[i]));
            std::cout << std::fixed << std::setprecision(3);
            bose_hubbard_density(std::stod(args[1]), mus);
            return 0;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    std::cerr << "usage: dmrg_models heisenberg\n       dmrg_models bose-hubbard <U/t> <mu/t> [<mu/t> ...]\n";
    return 1;
}
