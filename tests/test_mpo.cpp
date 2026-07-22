#include "dmrg/mpo/mpo.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using dmrg::Index;
using dmrg::Mpo;
using dmrg::Scalar;
using dmrg::Tensor4;

bool close(Scalar a, Scalar b, Scalar tol = 1e-10) { return std::abs(a - b) < tol; }

// Contract the MPO chain into a dense (2^n x 2^n) matrix, indexed by the
// standard bra/ket multi-index in most-significant-site-first order.
std::vector<std::vector<Scalar>> dense_hamiltonian(const Mpo& h) {
    const Index n = h.length();
    Index dim = 1;
    for (Index i = 0; i < n; ++i) dim *= h.site(i).dimension(1);

    std::vector<std::vector<Scalar>> result(static_cast<std::size_t>(dim), std::vector<Scalar>(static_cast<std::size_t>(dim), 0.0));

    std::vector<Index> ket(static_cast<std::size_t>(n)), bra(static_cast<std::size_t>(n));
    for (Index row = 0; row < dim; ++row) {
        Index rem = row;
        for (Index i = n - 1; i >= 0; --i) {
            bra[static_cast<std::size_t>(i)] = rem % h.site(i).dimension(1);
            rem /= h.site(i).dimension(1);
        }
        for (Index col = 0; col < dim; ++col) {
            Index remc = col;
            for (Index i = n - 1; i >= 0; --i) {
                ket[static_cast<std::size_t>(i)] = remc % h.site(i).dimension(2);
                remc /= h.site(i).dimension(2);
            }

            // Running vector over the MPO bond, starting from the size-1 left boundary.
            std::vector<Scalar> acc = { 1.0 };
            for (Index i = 0; i < n; ++i) {
                const Tensor4& w = h.site(i);
                const Index bond_r = w.dimension(3);
                std::vector<Scalar> next(static_cast<std::size_t>(bond_r), 0.0);
                for (Index r = 0; r < bond_r; ++r) {
                    Scalar s = 0.0;
                    for (Index l = 0; l < w.dimension(0); ++l) {
                        s += acc[static_cast<std::size_t>(l)] * w(l, bra[static_cast<std::size_t>(i)], ket[static_cast<std::size_t>(i)], r);
                    }
                    next[static_cast<std::size_t>(r)] = s;
                }
                acc = std::move(next);
            }
            result[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] = acc[0];
        }
    }
    return result;
}

// Reference dense TFIM Hamiltonian: H = -J sum Z_i Z_{i+1} - h sum X_i, built directly
// via Kronecker structure over n qubits (most-significant-site-first, matching dense_hamiltonian).
std::vector<std::vector<Scalar>> reference_ising(Index n, Scalar j, Scalar h) {
    const Index dim = Index(1) << n;
    std::vector<std::vector<Scalar>> hmat(static_cast<std::size_t>(dim), std::vector<Scalar>(static_cast<std::size_t>(dim), 0.0));

    auto bit = [n](Index idx, Index site) { return (idx >> (n - 1 - site)) & 1; };

    for (Index row = 0; row < dim; ++row) {
        for (Index site = 0; site < n; ++site) {
            const Index col = row ^ (Index(1) << (n - 1 - site));
            hmat[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] += -h;
        }
        for (Index site = 0; site < n - 1; ++site) {
            const Scalar zz = (bit(row, site) == 0 ? 1.0 : -1.0) * (bit(row, site + 1) == 0 ? 1.0 : -1.0);
            hmat[static_cast<std::size_t>(row)][static_cast<std::size_t>(row)] += -j * zz;
        }
    }
    return hmat;
}

bool matrices_match(const std::vector<std::vector<Scalar>>& a, const std::vector<std::vector<Scalar>>& b) {
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t k = 0; k < a[i].size(); ++k)
            if (!close(a[i][k], b[i][k])) return false;
    return true;
}

}  // namespace

int main() {
    using namespace dmrg;

    for (const Index n : { Index(1), Index(2), Index(3), Index(4) }) {
        const Scalar j = 1.3, h = 0.7;
        const Mpo model = Mpo::transverse_field_ising(n, j, h);
        const auto got = dense_hamiltonian(model);
        const auto want = reference_ising(n, j, h);
        if (!matrices_match(got, want)) {
            std::cerr << "transverse_field_ising: mismatch for n=" << n << '\n';
            return EXIT_FAILURE;
        }
    }

    std::cout << "All mpo tests passed.\n";
    return EXIT_SUCCESS;
}
