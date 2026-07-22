#pragma once

#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

namespace dmrg {

using Scalar = double;
using Index = Eigen::Index;

using Tensor3 = Eigen::Tensor<Scalar, 3, Eigen::RowMajor>;
using Tensor4 = Eigen::Tensor<Scalar, 4, Eigen::RowMajor>;
using Tensor5 = Eigen::Tensor<Scalar, 5, Eigen::RowMajor>;

using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

using Pair = Eigen::IndexPair<int>;

template <int N>
using Pairs = Eigen::array<Pair, N>;

enum MpsAxis : int { MpsLeft = 0, MpsPhys = 1, MpsRight = 2 };
enum MpoAxis : int { MpoLeft = 0, MpoPhysOut = 1, MpoPhysIn = 2, MpoRight = 3 };
enum EnvAxis : int { EnvKet = 0, EnvOp = 1, EnvBra = 2 };

}  // namespace dmrg
