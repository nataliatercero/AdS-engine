#include <algorithm>
#include <cmath>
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

// Alternating product state |0,1,0,1,...>: a generic starting point with no
// special symmetry relative to the Ising chain's Z-coupling ground state.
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

void run_case(Index n, Scalar j, Scalar h, Index max_bond_dim, Index max_sweeps) {
    std::cout << "=== N=" << n << ", J=" << j << ", h=" << h << " (" << (std::abs(h - j) < 1e-12 ? "critical" : "gapped")
              << ") ===\n";

    const Mpo model = Mpo::transverse_field_ising(n, j, h);
    Mps psi = alternating_product_state(n);

    DmrgConfig config;
    config.max_bond_dim = max_bond_dim;
    config.svd_cutoff = 1e-10;
    config.max_sweeps = max_sweeps;
    config.energy_tol = 1e-10;

    DmrgSolver solver(psi, model, config);

    std::cout << std::fixed << std::setprecision(10);
    const Scalar energy = solver.run([](Index sweep, Scalar sweep_energy) {
        std::cout << "  sweep " << std::setw(2) << sweep << ": E = " << sweep_energy << '\n';
    });

    std::cout << "  Ground state energy: " << energy << " (E/N = " << energy / static_cast<Scalar>(n) << ")\n";
    std::cout << "  MPS norm (should be 1): " << psi.norm() << "\n\n";

    std::cout << "  Entanglement entropy S(l) across the cut {0..l-1} | {l..N-1}:\n";
    std::cout << std::setprecision(4);
    Scalar max_entropy = 0.0;
    for (Index l = 1; l < n; ++l) {
        const Scalar s = dmrg::von_neumann_entropy(psi.schmidt_values(l));
        max_entropy = std::max(max_entropy, s);
        std::cout << "  S(" << std::setw(2) << l << ") = " << std::setw(7) << s;
        if (l % 5 == 0) std::cout << '\n';
    }
    if ((n - 1) % 5 != 0) std::cout << '\n';
    std::cout << "  max S(l) = " << max_entropy << "\n\n";
}

}  // namespace

int main() {
    // Gapped ferromagnetic phase (h < J): entanglement should saturate with
    // distance from the boundary -- the area law.
    run_case(50, 1.0, 0.5, 64, 15);

    // Critical point (h == J): entanglement is expected to grow with subsystem
    // size (no true 1/r decay of correlations), the finite-N precursor of the
    // logarithmic CFT scaling S(l) ~ (c/6) log(l).
    run_case(50, 1.0, 1.0, 80, 25);

    return 0;
}
