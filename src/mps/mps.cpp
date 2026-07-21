#include "dmrg/mps/mps.hpp"

#include <stdexcept>
#include <utility>

namespace dmrg {

Mps::Mps(std::vector<Tensor3> sites) : sites_(std::move(sites)) {}

Index Mps::length() const noexcept { return static_cast<Index>(sites_.size()); }

Tensor3& Mps::site(Index i) { return sites_[static_cast<std::size_t>(i)]; }
const Tensor3& Mps::site(Index i) const { return sites_[static_cast<std::size_t>(i)]; }

void Mps::canonicalize_left(Index) { throw std::logic_error("Mps::canonicalize_left not implemented"); }
void Mps::canonicalize_right(Index) { throw std::logic_error("Mps::canonicalize_right not implemented"); }

Scalar Mps::norm() const { throw std::logic_error("Mps::norm not implemented"); }

}  // namespace dmrg
