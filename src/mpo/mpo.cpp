#include "dmrg/mpo/mpo.hpp"

#include <stdexcept>
#include <utility>

namespace dmrg {

namespace {

void set_block(Tensor4& w, Index left, Index right, const Matrix& op) {
    for (Index a = 0; a < op.rows(); ++a)
        for (Index b = 0; b < op.cols(); ++b) w(left, a, b, right) = op(a, b);
}

}  // namespace

Mpo::Mpo(std::vector<Tensor4> sites) : sites_(std::move(sites)) {}

Index Mpo::length() const noexcept { return static_cast<Index>(sites_.size()); }

Tensor4& Mpo::site(Index i) { return sites_[static_cast<std::size_t>(i)]; }
const Tensor4& Mpo::site(Index i) const { return sites_[static_cast<std::size_t>(i)]; }

// H = -J * sum_i Z_i Z_{i+1} - h * sum_i X_i (Ising coupling along Z, field along X;
// critical point at h == J). Built as the standard bond-3 finite-state automaton:
//   W = [[ I,     0,    0 ],
//        [ Z,     0,    0 ],
//        [ -h*X, -J*Z,  I ]]
// with the chain read off between the "not started" state (row 2, left boundary)
// and the "done" state (column 0, right boundary).
Mpo Mpo::transverse_field_ising(Index length, Scalar j, Scalar h) {
    if (length < 1) throw std::invalid_argument("transverse_field_ising: length must be >= 1");

    constexpr Index d = 2;
    Matrix id = Matrix::Identity(d, d);
    Matrix x(d, d);
    x << 0, 1, 1, 0;
    Matrix z(d, d);
    z << 1, 0, 0, -1;

    if (length == 1) {
        Tensor4 w(1, d, d, 1);
        w.setZero();
        set_block(w, 0, 0, -h * x);
        return Mpo({ std::move(w) });
    }

    std::vector<Tensor4> sites;
    sites.reserve(static_cast<std::size_t>(length));

    Tensor4 first(1, d, d, 3);
    first.setZero();
    set_block(first, 0, 0, -h * x);
    set_block(first, 0, 1, -j * z);
    set_block(first, 0, 2, id);
    sites.push_back(std::move(first));

    for (Index i = 1; i < length - 1; ++i) {
        Tensor4 w(3, d, d, 3);
        w.setZero();
        set_block(w, 0, 0, id);
        set_block(w, 1, 0, z);
        set_block(w, 2, 0, -h * x);
        set_block(w, 2, 1, -j * z);
        set_block(w, 2, 2, id);
        sites.push_back(std::move(w));
    }

    Tensor4 last(3, d, d, 1);
    last.setZero();
    set_block(last, 0, 0, id);
    set_block(last, 1, 0, z);
    set_block(last, 2, 0, -h * x);
    sites.push_back(std::move(last));

    return Mpo(std::move(sites));
}

Mpo Mpo::heisenberg(Index, Scalar, Scalar, Scalar) {
    throw std::logic_error("Mpo::heisenberg not implemented");
}

Mpo Mpo::bose_hubbard(Index, Index, Scalar, Scalar, Scalar) {
    throw std::logic_error("Mpo::bose_hubbard not implemented");
}

}  // namespace dmrg
