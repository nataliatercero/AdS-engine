#include "dmrg/dynamics/tebd.hpp"

#include <Eigen/Eigenvalues>
#include <stdexcept>

namespace dmrg {

namespace {

ComplexMatrix kron(const ComplexMatrix& a, const ComplexMatrix& b) {
    ComplexMatrix result(a.rows() * b.rows(), a.cols() * b.cols());
    for (Index i = 0; i < a.rows(); ++i)
        for (Index j = 0; j < a.cols(); ++j) result.block(i * b.rows(), j * b.cols(), b.rows(), b.cols()) = a(i, j) * b;
    return result;
}

// exp(-i h dt) for Hermitian h.
ComplexMatrix evolution_gate(const ComplexMatrix& h, Scalar dt) {
    const Eigen::SelfAdjointEigenSolver<ComplexMatrix> eigen(h);
    const ComplexVector phases = (Complex(0.0, -dt) * eigen.eigenvalues().cast<Complex>()).array().exp();
    return eigen.eigenvectors() * phases.asDiagonal() * eigen.eigenvectors().adjoint();
}

}  // namespace

BondHamiltonian mixed_field_ising_bonds(Index length, Scalar j, Scalar h, Scalar g) {
    if (length < 2) throw std::invalid_argument("mixed_field_ising_bonds: length must be >= 2");
    ComplexMatrix x(2, 2), z(2, 2);
    x << 0, 1, 1, 0;
    z << 1, 0, 0, -1;
    const ComplexMatrix id = ComplexMatrix::Identity(2, 2);
    const ComplexMatrix onsite = -h * x - g * z;

    // Each on-site term is shared equally by the bonds that touch the site.
    BondHamiltonian bonds;
    for (Index i = 0; i + 1 < length; ++i) {
        const Scalar left = (i == 0) ? 1.0 : 0.5;
        const Scalar right = (i + 2 == length) ? 1.0 : 0.5;
        bonds.push_back(-j * kron(z, z) + left * kron(onsite, id) + right * kron(id, onsite));
    }
    return bonds;
}

Tebd::Tebd(const BondHamiltonian& h, Scalar dt, TruncationConfig config) : config_(config) {
    for (const ComplexMatrix& bond : h) {
        half_step_.push_back(evolution_gate(bond, 0.5 * dt));
        full_step_.push_back(evolution_gate(bond, dt));
    }
}

void Tebd::apply_layer(ComplexMps& psi, const std::vector<ComplexMatrix>& gates, Index parity) const {
    // Even layers sweep to the right and odd layers back to the left, so that the
    // orthogonality centre is always next to the gate being applied.
    const Index bonds = static_cast<Index>(gates.size());
    if (parity == 0) {
        for (Index b = 0; b < bonds; b += 2) psi.apply_two_site(b, gates[static_cast<std::size_t>(b)], config_);
    } else {
        for (Index b = (bonds % 2 == 0) ? bonds - 1 : bonds - 2; b >= 1; b -= 2) {
            psi.apply_two_site(b, gates[static_cast<std::size_t>(b)], config_);
        }
    }
}

void Tebd::evolve(ComplexMps& psi, Index steps) const {
    if (static_cast<Index>(half_step_.size()) != psi.length() - 1) throw std::invalid_argument("Tebd: chain length mismatch");
    if (steps < 1) return;
    // Consecutive half steps on the even bonds are merged into one full step.
    apply_layer(psi, half_step_, 0);
    for (Index step = 0; step < steps; ++step) {
        apply_layer(psi, full_step_, 1);
        apply_layer(psi, step + 1 < steps ? full_step_ : half_step_, 0);
    }
}

}  // namespace dmrg
