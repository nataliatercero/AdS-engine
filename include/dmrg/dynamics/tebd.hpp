#pragma once

#include <vector>

#include "dmrg/dynamics/complex_mps.hpp"

namespace dmrg {

// Nearest-neighbour Hamiltonian as one d^2 x d^2 matrix per bond.
using BondHamiltonian = std::vector<ComplexMatrix>;

// H = -J sum Z_i Z_{i+1} - h sum X_i - g sum Z_i (Pauli matrices, open chain). With g = 0
// it maps to free fermions. With g and h both non-zero it is not integrable.
BondHamiltonian mixed_field_ising_bonds(Index length, Scalar j, Scalar h, Scalar g);

// Real-time evolution exp(-iHt) by time-evolving block decimation: a second-order
// Trotter decomposition into gates on even and odd bonds. The error per unit time
// scales as dt^2. A negative dt evolves backwards and exactly inverts the Trotter step.
class Tebd {
public:
    Tebd(const BondHamiltonian& h, Scalar dt, TruncationConfig config);

    void evolve(ComplexMps& psi, Index steps) const;

private:
    void apply_layer(ComplexMps& psi, const std::vector<ComplexMatrix>& gates, Index parity) const;

    std::vector<ComplexMatrix> half_step_;
    std::vector<ComplexMatrix> full_step_;
    TruncationConfig config_;
};

}  // namespace dmrg
