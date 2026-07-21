#include "dmrg/environment/environment.hpp"

#include <cstddef>

namespace dmrg {

Tensor3 Environment::update_left(const Tensor3& l_prev, const Tensor3& ket, const Tensor4& mpo) {
    Tensor4 t1 = ket.contract(l_prev, Pairs<1>{ Pair(MpsLeft, EnvKet) });
    Tensor4 t2 = t1.contract(mpo, Pairs<2>{ Pair(0, MpoPhysIn), Pair(2, MpoLeft) });
    return t2.contract(ket, Pairs<2>{ Pair(1, MpsLeft), Pair(2, MpsPhys) });
}

Tensor3 Environment::update_right(const Tensor3& r_next, const Tensor3& ket, const Tensor4& mpo) {
    Tensor4 t1 = ket.contract(r_next, Pairs<1>{ Pair(MpsRight, EnvKet) });
    Tensor4 t2 = t1.contract(mpo, Pairs<2>{ Pair(1, MpoPhysIn), Pair(2, MpoRight) });
    return t2.contract(ket, Pairs<2>{ Pair(1, MpsRight), Pair(3, MpsPhys) });
}

Tensor3 Environment::boundary(Index bond_dim) {
    Tensor3 b(bond_dim, bond_dim, bond_dim);
    b.setZero();
    for (Index i = 0; i < bond_dim; ++i) {
        b(i, 0, i) = Scalar{1};
    }
    return b;
}

void Environment::reset(Index n_sites) {
    left_blocks_.assign(static_cast<std::size_t>(n_sites) + 1, Tensor3());
    right_blocks_.assign(static_cast<std::size_t>(n_sites) + 1, Tensor3());
}

Tensor3& Environment::left(Index site) { return left_blocks_[static_cast<std::size_t>(site)]; }
Tensor3& Environment::right(Index site) { return right_blocks_[static_cast<std::size_t>(site)]; }
const Tensor3& Environment::left(Index site) const { return left_blocks_[static_cast<std::size_t>(site)]; }
const Tensor3& Environment::right(Index site) const { return right_blocks_[static_cast<std::size_t>(site)]; }

}  // namespace dmrg
