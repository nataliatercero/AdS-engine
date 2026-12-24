// Checks real-time evolution, entropies and out-of-time-order correlators against
// exact evolution of the full state vector.
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include "dmrg/dynamics/complex_mps.hpp"
#include "dmrg/dynamics/tebd.hpp"

namespace {

using namespace dmrg;

constexpr Scalar J = 1.0, H = 0.9, G = 0.4;

// The mixed-field Ising Hamiltonian from its action on bitstrings (site 0 = top bit).
ComplexMatrix dense_hamiltonian(Index n) {
    const Index dim = Index(1) << n;
    ComplexMatrix h = ComplexMatrix::Zero(dim, dim);
    for (Index state = 0; state < dim; ++state) {
        auto z = [&](Index i) { return ((state >> (n - 1 - i)) & 1) ? -1.0 : 1.0; };
        for (Index i = 0; i < n; ++i) {
            h(state, state) -= G * z(i);
            if (i + 1 < n) h(state, state) -= J * z(i) * z(i + 1);
            h(state ^ (Index(1) << (n - 1 - i)), state) -= H;
        }
    }
    return h;
}

ComplexVector flip(const ComplexVector& psi, Index site, Index n) {
    ComplexVector out(psi.size());
    for (Index s = 0; s < psi.size(); ++s) out(s ^ (Index(1) << (n - 1 - site))) = psi(s);
    return out;
}

ComplexMatrix pauli_x() {
    ComplexMatrix x(2, 2);
    x << 0, 1, 1, 0;
    return x;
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
    const Index n = 8;
    const Scalar t = 1.5;
    const TruncationConfig exact_mps{ 1000, 0.0 };
    const ComplexVector plus = ComplexVector::Ones(2);

    const Eigen::SelfAdjointEigenSolver<ComplexMatrix> eigen(dense_hamiltonian(n));
    auto evolve_exactly = [&](const ComplexVector& psi, Scalar time) -> ComplexVector {
        const ComplexVector phases = (Complex(0.0, -time) * eigen.eigenvalues().cast<Complex>()).array().exp();
        return eigen.eigenvectors() * (phases.asDiagonal() * (eigen.eigenvectors().adjoint() * psi));
    };
    const ComplexVector start = ComplexMps(n, plus).to_vector();
    const ComplexVector evolved = evolve_exactly(start, t);

    // State vector, and the dt^2 scaling of the Trotter error.
    const BondHamiltonian h = mixed_field_ising_bonds(n, J, H, G);
    Scalar errors[2];
    for (int k = 0; k < 2; ++k) {
        const Index steps = 60 * (k + 1);
        ComplexMps psi(n, plus);
        Tebd(h, t / static_cast<Scalar>(steps), exact_mps).evolve(psi, steps);
        errors[k] = (psi.to_vector() - evolved).norm();
    }
    ok &= check("State after t = 1.5", errors[1], 1e-3);
    ok &= check("Trotter error ratio - 4 (halving dt)", std::abs(errors[0] / errors[1] - 4.0), 0.05);

    // Entropy of every cut.
    {
        ComplexMps psi(n, plus);
        Tebd(h, t / 300, exact_mps).evolve(psi, 300);
        const std::vector<Scalar> entropies = psi.entropies();
        Scalar worst = 0.0;
        for (Index cut = 1; cut < n; ++cut) {
            const Index right = Index(1) << (n - cut);
            const Eigen::Map<const ComplexMatrix> m(evolved.data(), right, evolved.size() / right);
            const Vector s = Eigen::BDCSVD<ComplexMatrix>(m).singularValues();
            Scalar entropy = 0.0;
            for (Index k = 0; k < s.size(); ++k)
                if (s(k) > 1e-150) entropy -= s(k) * s(k) * std::log(s(k) * s(k));
            worst = std::max(worst, std::abs(entropy - entropies[static_cast<std::size_t>(cut - 1)]));
        }
        ok &= check("Entropies", worst, 1e-4);
    }

    // Forward and backward evolution cancel, even with a finite dt. The remaining error
    // comes from Eigen's divide-and-conquer SVD: with JacobiSVD, which is much slower, it
    // is 2e-14.
    {
        ComplexMps psi(n, plus);
        Tebd(h, 0.1, exact_mps).evolve(psi, 15);
        Tebd(h, -0.1, exact_mps).evolve(psi, 15);
        ok &= check("Forward and backward evolution", (psi.to_vector() - start).norm(), 1e-8);
    }

    // OTOC F_j = <W(t) X_j W(t) X_j> with W = X on site 3, on a state with X_j = 1:
    // it equals <phi| X_j |phi> for |phi> = W(t)|psi>.
    {
        const Index w = 3;
        ComplexMps psi(n, plus);
        Tebd(h, t / 300, exact_mps).evolve(psi, 300);
        psi.apply_one_site(w, pauli_x());
        Tebd(h, -t / 300, exact_mps).evolve(psi, 300);
        const std::vector<Complex> otoc = psi.expectations(pauli_x());

        auto w_of_t = [&](const ComplexVector& v) { return evolve_exactly(flip(evolve_exactly(v, t), w, n), -t); };
        Scalar worst = 0.0;
        for (Index site = 0; site < n; ++site) {
            const Complex reference = start.dot(w_of_t(flip(w_of_t(flip(start, site, n)), site, n)));
            worst = std::max(worst, std::abs(reference - otoc[static_cast<std::size_t>(site)]));
        }
        ok &= check("OTOC", worst, 1e-4);
    }

    // The bond dimension limit is respected and the lost weight is reported.
    {
        ComplexMps psi(n, plus);
        Tebd(h, 0.05, TruncationConfig{ 4, 0.0 }).evolve(psi, 40);
        ok &= check("Bond dimension above the limit", static_cast<Scalar>(psi.max_bond_dim() > 4), 0.5);
        ok &= check("Discarded weight not reported", static_cast<Scalar>(psi.discarded_weight() <= 0.0), 0.5);
    }

    if (!ok) return EXIT_FAILURE;
    std::cout << "All dynamics tests passed.\n";
    return EXIT_SUCCESS;
}
