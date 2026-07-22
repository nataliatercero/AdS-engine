#include "dmrg/solver/effective_hamiltonian.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using dmrg::EffectiveHamiltonian;
using dmrg::Index;
using dmrg::Scalar;
using dmrg::Tensor3;
using dmrg::Tensor4;

bool close(Scalar a, Scalar b, Scalar tol = 1e-9) { return std::abs(a - b) < tol; }

class Rng {
public:
    explicit Rng(Scalar seed) : v_(seed) {}
    Scalar next() {
        v_ = std::fmod(v_ * 1.6180339887 + 0.31415926, 1.0);
        return v_ - 0.5;
    }

private:
    Scalar v_;
};

Tensor3 random_env(Index a, Index b, Index c, Scalar seed) {
    Tensor3 t(a, b, c);
    Rng rng(seed);
    for (Index i = 0; i < a; ++i)
        for (Index j = 0; j < b; ++j)
            for (Index k = 0; k < c; ++k) t(i, j, k) = rng.next();
    return t;
}

Tensor4 random_mpo(Index a, Index b, Index c, Index e, Scalar seed) {
    Tensor4 t(a, b, c, e);
    Rng rng(seed);
    for (Index i = 0; i < a; ++i)
        for (Index j = 0; j < b; ++j)
            for (Index k = 0; k < c; ++k)
                for (Index l = 0; l < e; ++l) t(i, j, k, l) = rng.next();
    return t;
}

// Brute-force reference: H[(l2,sL2,sR2,r2), (l,sL,sR,r)]
//   = sum_{w0,w1,w2} L(l,w0,l2) Wl(w0,sL2,sL,w1) Wr(w1,sR2,sR,w2) R(r,w2,r2)
std::vector<std::vector<Scalar>> dense_reference(const Tensor3& l, const Tensor4& wl, const Tensor4& wr, const Tensor3& r) {
    const Index dl = l.dimension(0), w0n = l.dimension(1), dl2 = l.dimension(2);
    const Index sL = wl.dimension(1), w1n = wl.dimension(3);
    const Index sR = wr.dimension(1), w2n = wr.dimension(3);
    const Index dr = r.dimension(0), dr2 = r.dimension(2);

    const Index n = dl2 * sL * sR * dr2;  // output/row size
    const Index m = dl * sL * sR * dr;    // input/col size
    std::vector<std::vector<Scalar>> h(static_cast<std::size_t>(n), std::vector<Scalar>(static_cast<std::size_t>(m), 0.0));

    for (Index l2 = 0; l2 < dl2; ++l2)
        for (Index sL2 = 0; sL2 < sL; ++sL2)
            for (Index sR2 = 0; sR2 < sR; ++sR2)
                for (Index r2 = 0; r2 < dr2; ++r2) {
                    const Index row = ((l2 * sL + sL2) * sR + sR2) * dr2 + r2;
                    for (Index lidx = 0; lidx < dl; ++lidx)
                        for (Index sLidx = 0; sLidx < sL; ++sLidx)
                            for (Index sRidx = 0; sRidx < sR; ++sRidx)
                                for (Index ridx = 0; ridx < dr; ++ridx) {
                                    const Index col = ((lidx * sL + sLidx) * sR + sRidx) * dr + ridx;
                                    Scalar acc = 0.0;
                                    for (Index w0 = 0; w0 < w0n; ++w0)
                                        for (Index w1 = 0; w1 < w1n; ++w1)
                                            for (Index w2 = 0; w2 < w2n; ++w2) {
                                                acc += l(lidx, w0, l2) * wl(w0, sL2, sLidx, w1) * wr(w1, sR2, sRidx, w2) * r(ridx, w2, r2);
                                            }
                                    h[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] = acc;
                                }
                }
    return h;
}

}  // namespace

int main() {
    const Tensor3 l = random_env(2, 3, 2, 0.11);
    const Tensor3 r = random_env(2, 3, 2, 0.53);
    const Tensor4 wl = random_mpo(3, 2, 2, 4, 0.27);
    const Tensor4 wr = random_mpo(4, 2, 2, 3, 0.71);

    EffectiveHamiltonian op(l, wl, wr, r);
    const Index n = op.rows();

    const auto want = dense_reference(l, wl, wr, r);
    if (static_cast<std::size_t>(n) != want.size()) {
        std::cerr << "EffectiveHamiltonian: unexpected size " << n << " vs " << want.size() << '\n';
        return EXIT_FAILURE;
    }

    std::vector<Scalar> x(static_cast<std::size_t>(n), 0.0);
    std::vector<Scalar> y(static_cast<std::size_t>(n), 0.0);
    for (Index col = 0; col < n; ++col) {
        std::fill(x.begin(), x.end(), 0.0);
        x[static_cast<std::size_t>(col)] = 1.0;
        op.perform_op(x.data(), y.data());
        for (Index row = 0; row < n; ++row) {
            if (!close(y[static_cast<std::size_t>(row)], want[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)])) {
                std::cerr << "EffectiveHamiltonian: mismatch at (" << row << ',' << col << "): got "
                          << y[static_cast<std::size_t>(row)] << " want " << want[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] << '\n';
                return EXIT_FAILURE;
            }
        }
    }

    std::cout << "All effective_hamiltonian tests passed.\n";
    return EXIT_SUCCESS;
}
