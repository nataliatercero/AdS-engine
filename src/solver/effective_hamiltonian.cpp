#include "dmrg/solver/effective_hamiltonian.hpp"

namespace dmrg {

EffectiveHamiltonian::EffectiveHamiltonian(const Tensor3& l_env, const Tensor4& w_left, const Tensor4& w_right,
                                            const Tensor3& r_env)
    : l_(l_env),
      wl_(w_left),
      wr_(w_right),
      r_(r_env),
      dl_(l_env.dimension(EnvKet)),
      d_left_(w_left.dimension(MpoPhysOut)),
      d_right_(w_right.dimension(MpoPhysOut)),
      dr_(r_env.dimension(EnvKet)) {}

Index EffectiveHamiltonian::rows() const noexcept { return dl_ * d_left_ * d_right_ * dr_; }
Index EffectiveHamiltonian::cols() const noexcept { return rows(); }

// Contracts the two-site tensor x = (Dl, d_left, d_right, Dr) against
// L -- Wl -- Wr -- R without ever forming the dense operator:
//   y[l',sL',sR',r'] = sum L[l,w0,l'] x[l,sL,sR,r] Wl[w0,sL',sL,w1] Wr[w1,sR',sR,w2] R[r,w2,r']
void EffectiveHamiltonian::perform_op(const Scalar* x_in, Scalar* y_out) const {
    Eigen::TensorMap<const Tensor4> x(x_in, dl_, d_left_, d_right_, dr_);

    const Tensor5 t1 = x.contract(l_, Pairs<1>{ Pair(0, EnvKet) });
    const Tensor5 t2 = t1.contract(wl_, Pairs<2>{ Pair(0, MpoPhysIn), Pair(3, MpoLeft) });
    const Tensor5 t3 = t2.contract(wr_, Pairs<2>{ Pair(0, MpoPhysIn), Pair(4, MpoLeft) });
    const Tensor4 t4 = t3.contract(r_, Pairs<2>{ Pair(0, EnvKet), Pair(4, EnvOp) });

    Eigen::TensorMap<Tensor4> y(y_out, dl_, d_left_, d_right_, dr_);
    y = t4;
}

}  // namespace dmrg
