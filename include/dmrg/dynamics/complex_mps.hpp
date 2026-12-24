#pragma once

#include <Eigen/Dense>
#include <complex>
#include <vector>

#include "dmrg/core/tensor_types.hpp"

namespace dmrg {

using Complex = std::complex<double>;
using ComplexMatrix = Eigen::MatrixXcd;
using ComplexVector = Eigen::VectorXcd;

struct TruncationConfig {
    Index max_bond_dim = 100;
    Scalar max_discarded_weight = 1e-10;  // per SVD, sum of squared singular values
};

// Matrix product state with complex tensors, for real-time evolution. The tensor of
// site i is stored as one matrix (left bond x right bond) per local basis state. Sites
// to the left (right) of the orthogonality centre are always left (right) isometries,
// so truncating at the centre is optimal and expectation values there are local.
class ComplexMps {
public:
    // Product state with the same normalised local vector on every site.
    ComplexMps(Index length, const ComplexVector& local_state);

    Index length() const { return static_cast<Index>(sites_.size()); }
    Index local_dim() const { return static_cast<Index>(sites_.front().size()); }
    Index max_bond_dim() const;

    // Total weight discarded by truncations so far (0 for exact evolution).
    Scalar discarded_weight() const { return discarded_weight_; }

    void apply_one_site(Index site, const ComplexMatrix& op);

    // Applies a d^2 x d^2 matrix on sites (bond, bond + 1), splits the result with an
    // SVD and truncates it. The row index is d * s_left + s_right.
    void apply_two_site(Index bond, const ComplexMatrix& gate, const TruncationConfig& config);

    // <op_i> for every site i.
    std::vector<Complex> expectations(const ComplexMatrix& op);

    // Von Neumann entropy, in nats, of the cut between sites i and i + 1 for every i.
    std::vector<Scalar> entropies();

    // All d^N amplitudes, with site 0 as the most significant digit. For small chains only.
    ComplexVector to_vector() const;

private:
    using Site = std::vector<ComplexMatrix>;

    void move_centre(Index site);

    std::vector<Site> sites_;
    Index centre_ = 0;
    Scalar discarded_weight_ = 0.0;
};

}  // namespace dmrg
