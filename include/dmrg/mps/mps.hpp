#pragma once

#include <vector>

#include "dmrg/core/tensor_types.hpp"

namespace dmrg {

class Mps {
public:
    explicit Mps(std::vector<Tensor3> sites);

    Index length() const noexcept;
    Tensor3& site(Index i);
    const Tensor3& site(Index i) const;

    void canonicalize_left(Index upto);
    void canonicalize_right(Index downto);

    Scalar norm() const;

    // Schmidt coefficients of the bipartition {0..cut-1} | {cut..length()-1},
    // i.e. the singular values across the bond to the left of site `cut`.
    // Valid for 0 <= cut <= length() - 1. Mutates the MPS gauge in place
    // (canonicalizes around `cut`); the represented physical state is
    // unchanged, only its internal representation.
    Vector schmidt_values(Index cut);

    Index orthogonality_center = 0;

private:
    std::vector<Tensor3> sites_;
};

// Von Neumann entanglement entropy S = -sum_i p_i log(p_i), p_i = s_i^2,
// given the Schmidt coefficients from Mps::schmidt_values.
Scalar von_neumann_entropy(const Vector& schmidt_values);

}  // namespace dmrg
