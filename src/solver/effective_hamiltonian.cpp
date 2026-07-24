#include "dmrg/solver/effective_hamiltonian.hpp"

#include <algorithm>
#include <thread>

namespace dmrg {

namespace {

// Lazily-constructed, process-wide thread pool: spawning threads per
// perform_op call (invoked many times per Lanczos iteration) would dwarf any
// contraction speedup, so the pool and device are built once and reused.
Eigen::ThreadPoolDevice& thread_pool_device() {
    static const int n = std::max(1u, std::thread::hardware_concurrency());
    static Eigen::ThreadPool pool(n);
    static Eigen::ThreadPoolDevice device(&pool, n);
    return device;
}

}  // namespace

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

    const Index wL = l_.dimension(EnvOp);
    const Index dl_bar = l_.dimension(EnvBra);
    const Index d_left_out = wl_.dimension(MpoPhysOut);
    const Index w_mid = wl_.dimension(MpoRight);
    const Index d_right_out = wr_.dimension(MpoPhysOut);
    const Index wR = wr_.dimension(MpoRight);
    const Index dr_bar = r_.dimension(EnvBra);

    Eigen::ThreadPoolDevice& dev = thread_pool_device();

    Tensor5 t1(d_left_, d_right_, dr_, wL, dl_bar);
    t1.device(dev) = x.contract(l_, Pairs<1>{ Pair(0, EnvKet) });

    Tensor5 t2(d_right_, dr_, dl_bar, d_left_out, w_mid);
    t2.device(dev) = t1.contract(wl_, Pairs<2>{ Pair(0, MpoPhysIn), Pair(3, MpoLeft) });

    Tensor5 t3(dr_, dl_bar, d_left_out, d_right_out, wR);
    t3.device(dev) = t2.contract(wr_, Pairs<2>{ Pair(0, MpoPhysIn), Pair(4, MpoLeft) });

    Tensor4 t4(dl_bar, d_left_out, d_right_out, dr_bar);
    t4.device(dev) = t3.contract(r_, Pairs<2>{ Pair(0, EnvKet), Pair(4, EnvOp) });

    Eigen::TensorMap<Tensor4> y(y_out, dl_, d_left_, d_right_, dr_);
    y = t4;
}

}  // namespace dmrg
