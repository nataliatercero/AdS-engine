#include "dmrg/mps/mps.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using dmrg::Index;
using dmrg::Mps;
using dmrg::Scalar;
using dmrg::Tensor3;
using dmrg::Vector;

bool close(Scalar a, Scalar b, Scalar tol = 1e-9) { return std::abs(a - b) < tol; }

Mps product_state(Index n) {
    std::vector<Tensor3> sites;
    sites.reserve(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
        Tensor3 t(1, 2, 1);
        t.setZero();
        t(0, 0, 0) = 1.0;
        sites.push_back(std::move(t));
    }
    return Mps(std::move(sites));
}

// (|00> + |11>) / sqrt(2), written as an explicit 2-site MPS with bond dim 2.
Mps bell_pair() {
    Tensor3 a(1, 2, 2);
    a.setZero();
    a(0, 0, 0) = 1.0;
    a(0, 1, 1) = 1.0;

    Tensor3 b(2, 2, 1);
    b.setZero();
    const Scalar v = 1.0 / std::sqrt(2.0);
    b(0, 0, 0) = v;
    b(1, 1, 0) = v;

    std::vector<Tensor3> sites;
    sites.push_back(std::move(a));
    sites.push_back(std::move(b));
    return Mps(std::move(sites));
}

}  // namespace

int main() {
    // Product state: every cut has Schmidt rank 1 and zero entropy.
    {
        Mps psi = product_state(4);
        for (Index cut = 1; cut < psi.length(); ++cut) {
            const Vector s = psi.schmidt_values(cut);
            if (s.size() != 1 || !close(s(0), 1.0)) {
                std::cerr << "product_state: expected a single unit Schmidt value at cut " << cut << '\n';
                return EXIT_FAILURE;
            }
            const Scalar entropy = dmrg::von_neumann_entropy(s);
            if (!close(entropy, 0.0)) {
                std::cerr << "product_state: expected zero entropy at cut " << cut << ", got " << entropy << '\n';
                return EXIT_FAILURE;
            }
        }
    }

    // Bell pair: maximally entangled 2-qubit state, S = log(2).
    {
        Mps psi = bell_pair();
        const Vector s = psi.schmidt_values(1);
        if (s.size() != 2 || !close(s(0), 1.0 / std::sqrt(2.0)) || !close(s(1), 1.0 / std::sqrt(2.0))) {
            std::cerr << "bell_pair: unexpected Schmidt values\n";
            return EXIT_FAILURE;
        }
        const Scalar entropy = dmrg::von_neumann_entropy(s);
        if (!close(entropy, std::log(2.0), 1e-8)) {
            std::cerr << "bell_pair: expected S = log(2) = " << std::log(2.0) << ", got " << entropy << '\n';
            return EXIT_FAILURE;
        }
    }

    std::cout << "All entanglement tests passed.\n";
    return EXIT_SUCCESS;
}
