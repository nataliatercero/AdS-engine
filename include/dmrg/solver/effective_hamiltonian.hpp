#pragma once

#include "dmrg/core/tensor_types.hpp"

namespace dmrg {

// Matrix-free two-site effective Hamiltonian L -- Wl -- Wr -- R, exposing the
// operation interface required by Spectra::SymEigsSolver (Scalar typedef,
// rows()/cols(), perform_op). The operand/result vectors are flattened
// (Dl, d_l, d_r, Dr) two-site tensors in the same RowMajor order as the rest
// of the codebase.
class EffectiveHamiltonian {
public:
    using Scalar = dmrg::Scalar;

    EffectiveHamiltonian(const Tensor3& l_env, const Tensor4& w_left, const Tensor4& w_right, const Tensor3& r_env);

    Index rows() const noexcept;
    Index cols() const noexcept;

    void perform_op(const Scalar* x_in, Scalar* y_out) const;

    Index left_bond() const noexcept { return dl_; }
    Index phys_left() const noexcept { return d_left_; }
    Index phys_right() const noexcept { return d_right_; }
    Index right_bond() const noexcept { return dr_; }

private:
    const Tensor3& l_;
    const Tensor4& wl_;
    const Tensor4& wr_;
    const Tensor3& r_;

    Index dl_;
    Index d_left_;
    Index d_right_;
    Index dr_;
};

}  // namespace dmrg
