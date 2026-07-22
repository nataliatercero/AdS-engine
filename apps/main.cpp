#include <iomanip>
#include <iostream>
#include <vector>

#include "dmrg/mpo/mpo.hpp"
#include "dmrg/mps/mps.hpp"
#include "dmrg/solver/dmrg.hpp"

namespace {

// Alternating product state |0,1,0,1,...>: a generic starting point with no
// special symmetry relative to the Ising chain's Z-coupling ground state.
dmrg::Mps alternating_product_state(dmrg::Index n) {
    std::vector<dmrg::Tensor3> sites;
    sites.reserve(static_cast<std::size_t>(n));
    for (dmrg::Index i = 0; i < n; ++i) {
        dmrg::Tensor3 t(1, 2, 1);
        t.setZero();
        t(0, i % 2, 0) = 1.0;
        sites.push_back(std::move(t));
    }
    return dmrg::Mps(std::move(sites));
}

}  // namespace

int main() {
    using dmrg::DmrgConfig;
    using dmrg::DmrgSolver;
    using dmrg::Index;
    using dmrg::Mpo;
    using dmrg::Mps;
    using dmrg::Scalar;

    const Index n = 50;
    const Scalar j = 1.0;
    const Scalar h = 0.5;

    std::cout << "Transverse-field Ising chain: N=" << n << ", J=" << j << ", h=" << h << '\n';
    std::cout << "H = -J sum Z_i Z_{i+1} - h sum X_i\n\n";

    const Mpo model = Mpo::transverse_field_ising(n, j, h);
    Mps psi = alternating_product_state(n);

    DmrgConfig config;
    config.max_bond_dim = 64;
    config.svd_cutoff = 1e-10;
    config.max_sweeps = 15;
    config.energy_tol = 1e-10;

    DmrgSolver solver(psi, model, config);

    std::cout << std::fixed << std::setprecision(10);
    const Scalar energy = solver.run([](Index sweep, Scalar sweep_energy) {
        std::cout << "sweep " << std::setw(2) << sweep << ": E = " << sweep_energy << '\n';
    });

    std::cout << "\nGround state energy:   " << energy << '\n';
    std::cout << "Energy per site:       " << energy / static_cast<Scalar>(n) << '\n';
    std::cout << "MPS norm (should be 1): " << psi.norm() << '\n';

    return 0;
}
