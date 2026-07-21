#pragma once

#include <vector>

#include "dmrg/core/tensor_types.hpp"

namespace dmrg {

class Environment {
public:
    Environment() = default;

    static Tensor3 update_left(const Tensor3& l_prev, const Tensor3& ket, const Tensor4& mpo);
    static Tensor3 update_right(const Tensor3& r_next, const Tensor3& ket, const Tensor4& mpo);
    static Tensor3 boundary(Index bond_dim);

    void reset(Index n_sites);

    Tensor3& left(Index site);
    Tensor3& right(Index site);
    const Tensor3& left(Index site) const;
    const Tensor3& right(Index site) const;

private:
    std::vector<Tensor3> left_blocks_;
    std::vector<Tensor3> right_blocks_;
};

}  // namespace dmrg
