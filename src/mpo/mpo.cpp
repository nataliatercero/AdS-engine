#include "dmrg/mpo/mpo.hpp"

#include <stdexcept>
#include <utility>

namespace dmrg {

Mpo::Mpo(std::vector<Tensor4> sites) : sites_(std::move(sites)) {}

Index Mpo::length() const noexcept { return static_cast<Index>(sites_.size()); }

Tensor4& Mpo::site(Index i) { return sites_[static_cast<std::size_t>(i)]; }
const Tensor4& Mpo::site(Index i) const { return sites_[static_cast<std::size_t>(i)]; }

Mpo Mpo::transverse_field_ising(Index, Scalar, Scalar) {
    throw std::logic_error("Mpo::transverse_field_ising not implemented");
}

Mpo Mpo::heisenberg(Index, Scalar, Scalar, Scalar) {
    throw std::logic_error("Mpo::heisenberg not implemented");
}

Mpo Mpo::bose_hubbard(Index, Index, Scalar, Scalar, Scalar) {
    throw std::logic_error("Mpo::bose_hubbard not implemented");
}

}  // namespace dmrg
