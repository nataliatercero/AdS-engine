#include "dmrg/mpo/mpo.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace dmrg {

namespace {

void set_block(Tensor4& w, Index left, Index right, const Matrix& op) {
    for (Index a = 0; a < op.rows(); ++a)
        for (Index b = 0; b < op.cols(); ++b) w(left, a, b, right) = op(a, b);
}

// One nearest-neighbour term: coupling * left_i * right_{i+1}.
struct BondTerm {
    Scalar coupling;
    Matrix left;
    Matrix right;
};

// Builds H = sum_i onsite_i + sum_i sum_k c_k A_k(i) B_k(i+1) for an open chain as
// a finite-state automaton of bond dimension K + 2 (K = number of bond terms):
//   W = [[ I,       0,        ...,  0 ],
//        [ B_1,     0,        ...,  0 ],
//        [ ...                        ],
//        [ onsite,  c_1 A_1,  ...,  I ]]
// The chain is read from the "not started" state (last row, left boundary) to
// the "done" state (column 0, right boundary).
std::vector<Tensor4> nearest_neighbour_sites(Index length, const Matrix& onsite, const std::vector<BondTerm>& terms) {
    const Index d = onsite.rows();
    const Index last = static_cast<Index>(terms.size()) + 1;
    const Matrix id = Matrix::Identity(d, d);

    std::vector<Tensor4> sites;
    sites.reserve(static_cast<std::size_t>(length));
    for (Index i = 0; i < length; ++i) {
        const bool is_first = (i == 0);
        const bool is_last = (i == length - 1);

        // The boundary sites keep only the last row / the first column of W.
        const Index start_row = is_first ? 0 : last;
        Tensor4 w(is_first ? 1 : last + 1, d, d, is_last ? 1 : last + 1);
        w.setZero();

        set_block(w, start_row, 0, onsite);
        if (!is_first) set_block(w, 0, 0, id);
        if (!is_last) set_block(w, start_row, last, id);
        for (Index k = 0; k < last - 1; ++k) {
            const BondTerm& term = terms[static_cast<std::size_t>(k)];
            if (!is_first) set_block(w, k + 1, 0, term.right);
            if (!is_last) set_block(w, start_row, k + 1, term.coupling * term.left);
        }
        sites.push_back(std::move(w));
    }
    return sites;
}

}  // namespace

Mpo::Mpo(std::vector<Tensor4> sites) : sites_(std::move(sites)) {}

Index Mpo::length() const noexcept { return static_cast<Index>(sites_.size()); }

Tensor4& Mpo::site(Index i) { return sites_[static_cast<std::size_t>(i)]; }
const Tensor4& Mpo::site(Index i) const { return sites_[static_cast<std::size_t>(i)]; }

// H = -J * sum_i Z_i Z_{i+1} - h * sum_i X_i, with Pauli matrices. Ising coupling
// along Z, field along X; the critical point is at h == J. Bond dimension 3.
Mpo Mpo::transverse_field_ising(Index length, Scalar j, Scalar h) {
    if (length < 1) throw std::invalid_argument("transverse_field_ising: length must be >= 1");

    Matrix x(2, 2), z(2, 2);
    x << 0, 1, 1, 0;
    z << 1, 0, 0, -1;
    return Mpo(nearest_neighbour_sites(length, -h * x, { { -j, z, z } }));
}

// H = sum_i (Jx Sx_i Sx_{i+1} + Jy Sy_i Sy_{i+1} + Jz Sz_i Sz_{i+1}) for spin 1/2
// (S = sigma / 2), so positive couplings are antiferromagnetic. Bond dimension 5.
// Sy is imaginary, but Sy Sy = -(i Sy)(i Sy) with i Sy real, which keeps the whole
// MPO real.
Mpo Mpo::heisenberg(Index length, Scalar jx, Scalar jy, Scalar jz) {
    if (length < 1) throw std::invalid_argument("heisenberg: length must be >= 1");

    Matrix sx(2, 2), i_sy(2, 2), sz(2, 2);
    sx << 0, 0.5, 0.5, 0;
    i_sy << 0, 0.5, -0.5, 0;
    sz << 0.5, 0, 0, -0.5;
    return Mpo(nearest_neighbour_sites(length, Matrix::Zero(2, 2), { { jx, sx, sx }, { -jy, i_sy, i_sy }, { jz, sz, sz } }));
}

// H = -t sum_i (b+_i b_{i+1} + h.c.) + U/2 sum_i n_i (n_i - 1) - mu sum_i n_i, with at
// most n_max bosons per site (local dimension n_max + 1). Bond dimension 4.
Mpo Mpo::bose_hubbard(Index length, Index n_max, Scalar t, Scalar u, Scalar mu) {
    if (length < 1) throw std::invalid_argument("bose_hubbard: length must be >= 1");
    if (n_max < 1) throw std::invalid_argument("bose_hubbard: n_max must be >= 1");

    const Index d = n_max + 1;
    Matrix b = Matrix::Zero(d, d);
    Matrix onsite = Matrix::Zero(d, d);
    for (Index n = 0; n < d; ++n) {
        const Scalar occupation = static_cast<Scalar>(n);
        if (n > 0) b(n - 1, n) = std::sqrt(occupation);
        onsite(n, n) = 0.5 * u * occupation * (occupation - 1.0) - mu * occupation;
    }
    const Matrix b_dagger = b.transpose();
    return Mpo(nearest_neighbour_sites(length, onsite, { { -t, b_dagger, b }, { -t, b, b_dagger } }));
}

}  // namespace dmrg
