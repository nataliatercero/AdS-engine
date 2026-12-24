#include "dmrg/dynamics/complex_mps.hpp"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dmrg {

namespace {

// (left bond * d) x right bond
ComplexMatrix stack_vertically(const std::vector<ComplexMatrix>& site) {
    const Index rows = site[0].rows();
    ComplexMatrix m(rows * static_cast<Index>(site.size()), site[0].cols());
    for (std::size_t s = 0; s < site.size(); ++s) m.middleRows(static_cast<Index>(s) * rows, rows) = site[s];
    return m;
}

// left bond x (d * right bond)
ComplexMatrix stack_horizontally(const std::vector<ComplexMatrix>& site) {
    const Index cols = site[0].cols();
    ComplexMatrix m(site[0].rows(), cols * static_cast<Index>(site.size()));
    for (std::size_t s = 0; s < site.size(); ++s) m.middleCols(static_cast<Index>(s) * cols, cols) = site[s];
    return m;
}

ComplexMatrix thin_q(const Eigen::HouseholderQR<ComplexMatrix>& qr, Index rows, Index rank) {
    return qr.householderQ() * ComplexMatrix::Identity(rows, rank);
}

Scalar entropy_of(const Vector& singular_values) {
    Scalar entropy = 0.0;
    for (Index k = 0; k < singular_values.size(); ++k) {
        const Scalar p = singular_values(k) * singular_values(k);
        if (p > 1e-300) entropy -= p * std::log(p);
    }
    return entropy;
}

}  // namespace

ComplexMps::ComplexMps(Index length, const ComplexVector& local_state) {
    if (length < 2) throw std::invalid_argument("ComplexMps: length must be >= 2");
    if (local_state.size() < 1 || local_state.norm() == 0.0) throw std::invalid_argument("ComplexMps: invalid local state");
    const ComplexVector v = local_state.normalized();
    Site site;
    for (Index s = 0; s < v.size(); ++s) site.push_back(ComplexMatrix::Constant(1, 1, v(s)));
    sites_.assign(static_cast<std::size_t>(length), site);
}

Index ComplexMps::max_bond_dim() const {
    Index chi = 1;
    for (const Site& site : sites_) chi = std::max(chi, site[0].cols());
    return chi;
}

void ComplexMps::move_centre(Index target) {
    const Index d = local_dim();
    while (centre_ < target) {
        Site& a = sites_[static_cast<std::size_t>(centre_)];
        const ComplexMatrix m = stack_vertically(a);
        const Index rank = std::min(m.rows(), m.cols());
        const Eigen::HouseholderQR<ComplexMatrix> qr(m);
        const ComplexMatrix q = thin_q(qr, m.rows(), rank);
        const ComplexMatrix r = qr.matrixQR().topRows(rank).triangularView<Eigen::Upper>();
        const Index rows = a[0].rows();
        for (Index s = 0; s < d; ++s) a[static_cast<std::size_t>(s)] = q.middleRows(s * rows, rows);
        ++centre_;
        for (ComplexMatrix& b : sites_[static_cast<std::size_t>(centre_)]) b = (r * b).eval();
    }
    while (centre_ > target) {
        Site& a = sites_[static_cast<std::size_t>(centre_)];
        const ComplexMatrix m = stack_horizontally(a).adjoint();
        const Index rank = std::min(m.rows(), m.cols());
        const Eigen::HouseholderQR<ComplexMatrix> qr(m);
        const ComplexMatrix q = thin_q(qr, m.rows(), rank).adjoint();
        const ComplexMatrix r = qr.matrixQR().topRows(rank).triangularView<Eigen::Upper>();
        const Index cols = a[0].cols();
        for (Index s = 0; s < d; ++s) a[static_cast<std::size_t>(s)] = q.middleCols(s * cols, cols);
        --centre_;
        for (ComplexMatrix& b : sites_[static_cast<std::size_t>(centre_)]) b = (b * r.adjoint()).eval();
    }
}

void ComplexMps::apply_one_site(Index site, const ComplexMatrix& op) {
    // Moving the centre here keeps the canonical form valid for non-unitary operators.
    move_centre(site);
    Site& a = sites_[static_cast<std::size_t>(site)];
    const Index d = local_dim();
    Site result;
    for (Index s = 0; s < d; ++s) {
        ComplexMatrix m = ComplexMatrix::Zero(a[0].rows(), a[0].cols());
        for (Index t = 0; t < d; ++t) m += op(s, t) * a[static_cast<std::size_t>(t)];
        result.push_back(std::move(m));
    }
    a = std::move(result);
}

void ComplexMps::apply_two_site(Index bond, const ComplexMatrix& gate, const TruncationConfig& config) {
    const Index d = local_dim();
    const bool moving_right = centre_ <= bond;
    move_centre(moving_right ? bond : bond + 1);

    Site& left = sites_[static_cast<std::size_t>(bond)];
    Site& right = sites_[static_cast<std::size_t>(bond + 1)];
    const Index rows = left[0].rows();
    const Index cols = right[0].cols();

    const ComplexMatrix merged = stack_vertically(left) * stack_horizontally(right);
    ComplexMatrix theta = ComplexMatrix::Zero(d * rows, d * cols);
    for (Index a = 0; a < d; ++a)
        for (Index b = 0; b < d; ++b)
            for (Index s = 0; s < d; ++s)
                for (Index t = 0; t < d; ++t) {
                    const Complex g = gate(d * a + b, d * s + t);
                    if (g != Complex(0.0)) theta.block(a * rows, b * cols, rows, cols) += g * merged.block(s * rows, t * cols, rows, cols);
                }

    const Eigen::BDCSVD<ComplexMatrix> svd(theta, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Vector& values = svd.singularValues();
    const Scalar total = values.squaredNorm();

    Index chi = values.size();
    Scalar discarded = 0.0;
    while (chi > 1) {
        const Scalar next = discarded + values(chi - 1) * values(chi - 1) / total;
        if (chi <= config.max_bond_dim && next > config.max_discarded_weight) break;
        discarded = next;
        --chi;
    }
    discarded_weight_ += discarded;

    const Vector kept = values.head(chi) / values.head(chi).norm();
    ComplexMatrix u = svd.matrixU().leftCols(chi);
    ComplexMatrix v = svd.matrixV().leftCols(chi).adjoint();
    if (moving_right) {
        v = (kept.asDiagonal() * v).eval();
        centre_ = bond + 1;
    } else {
        u = (u * kept.asDiagonal()).eval();
        centre_ = bond;
    }
    for (Index s = 0; s < d; ++s) {
        left[static_cast<std::size_t>(s)] = u.middleRows(s * rows, rows);
        right[static_cast<std::size_t>(s)] = v.middleCols(s * cols, cols);
    }
}

std::vector<Complex> ComplexMps::expectations(const ComplexMatrix& op) {
    const Index d = local_dim();
    std::vector<Complex> result;
    for (Index i = 0; i < length(); ++i) {
        move_centre(i);
        const Site& a = sites_[static_cast<std::size_t>(i)];
        Complex value = 0.0;
        for (Index s = 0; s < d; ++s)
            for (Index t = 0; t < d; ++t)
                if (op(s, t) != Complex(0.0)) {
                    value += op(s, t) * a[static_cast<std::size_t>(s)].conjugate().cwiseProduct(a[static_cast<std::size_t>(t)]).sum();
                }
        result.push_back(value);
    }
    return result;
}

std::vector<Scalar> ComplexMps::entropies() {
    std::vector<Scalar> result;
    for (Index i = 0; i + 1 < length(); ++i) {
        move_centre(i);
        const Eigen::BDCSVD<ComplexMatrix> svd(stack_vertically(sites_[static_cast<std::size_t>(i)]));
        result.push_back(entropy_of(svd.singularValues()));
    }
    return result;
}

ComplexVector ComplexMps::to_vector() const {
    ComplexMatrix acc = ComplexMatrix::Identity(1, 1);  // (basis states so far) x (right bond)
    for (const Site& site : sites_) {
        const Index d = static_cast<Index>(site.size());
        ComplexMatrix next(acc.rows() * d, site[0].cols());
        for (Index row = 0; row < acc.rows(); ++row)
            for (Index s = 0; s < d; ++s) next.row(row * d + s) = acc.row(row) * site[static_cast<std::size_t>(s)];
        acc = std::move(next);
    }
    return acc.col(0);
}

}  // namespace dmrg
