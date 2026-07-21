#pragma once

#include <vector>

#include "dmrg/core/tensor_types.hpp"

namespace dmrg {

class Mpo {
public:
    explicit Mpo(std::vector<Tensor4> sites);

    Index length() const noexcept;
    Tensor4& site(Index i);
    const Tensor4& site(Index i) const;

    static Mpo transverse_field_ising(Index length, Scalar j, Scalar h);
    static Mpo heisenberg(Index length, Scalar jx, Scalar jy, Scalar jz);
    static Mpo bose_hubbard(Index length, Index n_max, Scalar t, Scalar u, Scalar mu);

private:
    std::vector<Tensor4> sites_;
};

}  // namespace dmrg
