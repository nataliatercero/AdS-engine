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

    Index orthogonality_center = 0;

private:
    std::vector<Tensor3> sites_;
};

}  // namespace dmrg
