#include "dmrg/mps/mps.hpp"

#include <Eigen/SVD>
#include <cmath>
#include <utility>

namespace dmrg {

namespace {

// RowMajor Tensor3 storage is a single contiguous buffer in (axis0, axis1, axis2)
// order, so grouping either the leading two axes or the trailing two axes into rows/
// cols of a matrix is a pure reinterpretation of the same bytes -- no permutation.
Eigen::Map<const Matrix> as_matrix(const Tensor3& t, Index rows, Index cols) {
    return Eigen::Map<const Matrix>(t.data(), rows, cols);
}

Tensor3 unflatten(const Matrix& m, Index d0, Index d1, Index d2) {
    Tensor3 t(d0, d1, d2);
    Eigen::Map<Matrix>(t.data(), m.rows(), m.cols()) = m;
    return t;
}

}  // namespace

Mps::Mps(std::vector<Tensor3> sites) : sites_(std::move(sites)) {}

Index Mps::length() const noexcept { return static_cast<Index>(sites_.size()); }

Tensor3& Mps::site(Index i) { return sites_[static_cast<std::size_t>(i)]; }
const Tensor3& Mps::site(Index i) const { return sites_[static_cast<std::size_t>(i)]; }

void Mps::canonicalize_left(Index upto) {
    for (Index i = 0; i < upto; ++i) {
        const auto si = static_cast<std::size_t>(i);
        const Tensor3& A = sites_[si];
        const Index Dl = A.dimension(0);
        const Index d = A.dimension(1);
        const Index Dr = A.dimension(2);

        Eigen::BDCSVD<Matrix> svd(as_matrix(A, Dl * d, Dr), Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Index k = svd.matrixU().cols();
        const Matrix remainder = svd.singularValues().asDiagonal() * svd.matrixV().transpose();

        Tensor3& B = sites_[si + 1];
        const Index d2 = B.dimension(1);
        const Index Dr2 = B.dimension(2);
        const Matrix absorbed = remainder * as_matrix(B, Dr, d2 * Dr2);

        sites_[si] = unflatten(svd.matrixU(), Dl, d, k);
        sites_[si + 1] = unflatten(absorbed, k, d2, Dr2);
    }
    orthogonality_center = upto;
}

void Mps::canonicalize_right(Index downto) {
    for (Index i = length() - 1; i > downto; --i) {
        const auto si = static_cast<std::size_t>(i);
        const Tensor3& A = sites_[si];
        const Index Dl = A.dimension(0);
        const Index d = A.dimension(1);
        const Index Dr = A.dimension(2);

        Eigen::BDCSVD<Matrix> svd(as_matrix(A, Dl, d * Dr), Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Index k = svd.matrixV().cols();
        const Matrix remainder = svd.matrixU() * svd.singularValues().asDiagonal();

        Tensor3& C = sites_[si - 1];
        const Index Dl0 = C.dimension(0);
        const Index d0 = C.dimension(1);
        const Matrix absorbed = as_matrix(C, Dl0 * d0, Dl) * remainder;

        sites_[si] = unflatten(svd.matrixV().transpose(), k, d, Dr);
        sites_[si - 1] = unflatten(absorbed, Dl0, d0, k);
    }
    orthogonality_center = downto;
}

Scalar Mps::norm() const {
    const Tensor3& c = sites_[static_cast<std::size_t>(orthogonality_center)];
    return as_matrix(c, c.dimension(0) * c.dimension(1), c.dimension(2)).norm();
}

Vector Mps::schmidt_values(Index cut) {
    canonicalize_left(cut);
    canonicalize_right(cut);

    const Tensor3& c = sites_[static_cast<std::size_t>(cut)];
    const Index dl = c.dimension(0);
    const Index d = c.dimension(1);
    const Index dr = c.dimension(2);

    Eigen::BDCSVD<Matrix> svd(as_matrix(c, dl, d * dr), Eigen::ComputeThinU | Eigen::ComputeThinV);
    return svd.singularValues();
}

Scalar von_neumann_entropy(const Vector& schmidt_values) {
    Scalar s = 0.0;
    for (Index i = 0; i < schmidt_values.size(); ++i) {
        const Scalar p = schmidt_values(i) * schmidt_values(i);
        if (p > Scalar(1e-300)) s -= p * std::log(p);
    }
    return s;
}

}  // namespace dmrg
