#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dmrg/dynamics/complex_mps.hpp"
#include "dmrg/dynamics/tebd.hpp"

// Both programs start from the product state |+...+>, with every spin along the field.
// Output is CSV on stdout.
//
//   dmrg_dynamics quench <N> <h> <g> <dt> <t_max> <chi>
//     Entanglement entropy of every cut against time.
//
//   dmrg_dynamics otoc <N> <h> <g> <dt> <t_max> <samples> <chi>
//     F_j(t) = <W(t) X_j W(t) X_j>, with W = X on the central site. The initial state
//     has X_j = 1 for all j, so F_j(t) = <phi| X_j |phi> with |phi> = U^dagger W U |psi>.
//     One forward and one backward evolution give F_j for every site at once.

namespace {

using namespace dmrg;

void quench(Index n, Scalar h, Scalar g, Scalar dt, Scalar t_max, Index chi) {
    ComplexMps psi(n, ComplexVector::Ones(2));
    const Index steps_per_sample = std::max<Index>(1, std::lround(0.2 / dt));
    const Index samples = std::lround(t_max / (static_cast<Scalar>(steps_per_sample) * dt));
    const Tebd tebd(mixed_field_ising_bonds(n, 1.0, h, g), dt, TruncationConfig{ chi, 1e-12 });

    std::cout << "t,max_bond_dim,discarded_weight";
    for (Index cut = 1; cut < n; ++cut) std::cout << ",S" << cut;
    std::cout << '\n';
    for (Index k = 0; k <= samples; ++k) {
        if (k > 0) tebd.evolve(psi, steps_per_sample);
        std::cout << static_cast<Scalar>(k * steps_per_sample) * dt << ',' << psi.max_bond_dim() << ',' << psi.discarded_weight();
        for (const Scalar s : psi.entropies()) std::cout << ',' << s;
        std::cout << '\n' << std::flush;
    }
}

void otoc(Index n, Scalar h, Scalar g, Scalar dt, Scalar t_max, Index samples, Index chi) {
    ComplexMatrix x(2, 2);
    x << 0, 1, 1, 0;
    const BondHamiltonian bonds = mixed_field_ising_bonds(n, 1.0, h, g);
    const TruncationConfig config{ chi, 1e-10 };
    const Tebd forward(bonds, dt, config);
    const Tebd backward(bonds, -dt, config);
    const Index stride = std::max<Index>(1, std::lround(t_max / dt / static_cast<Scalar>(samples)));

    std::cout << "t,max_bond_dim,discarded_weight";
    for (Index site = 0; site < n; ++site) std::cout << ",F" << site;
    std::cout << '\n';
    ComplexMps psi(n, ComplexVector::Ones(2));
    for (Index k = 0; k <= samples; ++k) {
        if (k > 0) forward.evolve(psi, stride);
        ComplexMps phi = psi;
        phi.apply_one_site(n / 2, x);
        backward.evolve(phi, k * stride);
        std::cout << static_cast<Scalar>(k * stride) * dt << ',' << phi.max_bond_dim() << ',' << phi.discarded_weight();
        for (const Complex f : phi.expectations(x)) std::cout << ',' << f.real();
        std::cout << '\n' << std::flush;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> a(argv + 1, argv + argc);
    try {
        std::cout << std::setprecision(10);
        if (a.size() == 7 && a[0] == "quench") {
            quench(std::stol(a[1]), std::stod(a[2]), std::stod(a[3]), std::stod(a[4]), std::stod(a[5]), std::stol(a[6]));
            return 0;
        }
        if (a.size() == 8 && a[0] == "otoc") {
            otoc(std::stol(a[1]), std::stod(a[2]), std::stod(a[3]), std::stod(a[4]), std::stod(a[5]), std::stol(a[6]), std::stol(a[7]));
            return 0;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    std::cerr << "usage: dmrg_dynamics quench <N> <h> <g> <dt> <t_max> <chi>\n"
                 "       dmrg_dynamics otoc <N> <h> <g> <dt> <t_max> <samples> <chi>\n";
    return 1;
}
