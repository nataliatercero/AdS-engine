#include "dmrg/mps/mps.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using dmrg::Index;
using dmrg::Mps;
using dmrg::Scalar;
using dmrg::Tensor3;

bool close(Scalar a, Scalar b, Scalar tol = 1e-10) { return std::abs(a - b) < tol; }

Tensor3 make_site(Index dl, Index d, Index dr, Scalar seed) {
    Tensor3 t(dl, d, dr);
    Scalar v = seed;
    for (Index l = 0; l < dl; ++l) {
        for (Index s = 0; s < d; ++s) {
            for (Index r = 0; r < dr; ++r) {
                v = std::fmod(v * 1.6180339887 + 0.31415926, 1.0);
                t(l, s, r) = v - 0.5;
            }
        }
    }
    return t;
}

// Full amplitude psi[s0][s1][s2] = sum_{a,b} A0(0,s0,a) A1(a,s1,b) A2(b,s2,0)
// for a 3-site chain with open (dim-1) boundaries.
std::vector<std::vector<std::vector<Scalar>>> full_amplitudes(const Mps& psi) {
    const Tensor3& a0 = psi.site(0);
    const Tensor3& a1 = psi.site(1);
    const Tensor3& a2 = psi.site(2);
    const Index d0 = a0.dimension(1), d1 = a1.dimension(1), d2 = a2.dimension(1);
    const Index bond01 = a0.dimension(2), bond12 = a1.dimension(2);

    std::vector<std::vector<std::vector<Scalar>>> psi_full(
        static_cast<std::size_t>(d0),
        std::vector<std::vector<Scalar>>(static_cast<std::size_t>(d1), std::vector<Scalar>(static_cast<std::size_t>(d2), 0.0)));

    for (Index s0 = 0; s0 < d0; ++s0) {
        for (Index s1 = 0; s1 < d1; ++s1) {
            for (Index s2 = 0; s2 < d2; ++s2) {
                Scalar acc = 0.0;
                for (Index a = 0; a < bond01; ++a) {
                    for (Index b = 0; b < bond12; ++b) {
                        acc += a0(0, s0, a) * a1(a, s1, b) * a2(b, s2, 0);
                    }
                }
                psi_full[static_cast<std::size_t>(s0)][static_cast<std::size_t>(s1)][static_cast<std::size_t>(s2)] = acc;
            }
        }
    }
    return psi_full;
}

bool amplitudes_match(const std::vector<std::vector<std::vector<Scalar>>>& p, const std::vector<std::vector<std::vector<Scalar>>>& q) {
    for (std::size_t i = 0; i < p.size(); ++i) {
        for (std::size_t j = 0; j < p[i].size(); ++j) {
            for (std::size_t k = 0; k < p[i][j].size(); ++k) {
                if (!close(p[i][j][k], q[i][j][k])) return false;
            }
        }
    }
    return true;
}

bool is_left_isometry(const Tensor3& a) {
    const Index dl = a.dimension(0), d = a.dimension(1), dr = a.dimension(2);
    for (Index r1 = 0; r1 < dr; ++r1) {
        for (Index r2 = 0; r2 < dr; ++r2) {
            Scalar acc = 0.0;
            for (Index l = 0; l < dl; ++l)
                for (Index s = 0; s < d; ++s) acc += a(l, s, r1) * a(l, s, r2);
            if (!close(acc, (r1 == r2) ? 1.0 : 0.0)) return false;
        }
    }
    return true;
}

bool is_right_isometry(const Tensor3& a) {
    const Index dl = a.dimension(0), d = a.dimension(1), dr = a.dimension(2);
    for (Index l1 = 0; l1 < dl; ++l1) {
        for (Index l2 = 0; l2 < dl; ++l2) {
            Scalar acc = 0.0;
            for (Index s = 0; s < d; ++s)
                for (Index r = 0; r < dr; ++r) acc += a(l1, s, r) * a(l2, s, r);
            if (!close(acc, (l1 == l2) ? 1.0 : 0.0)) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::vector<Tensor3> sites;
    sites.push_back(make_site(1, 2, 3, 0.123));
    sites.push_back(make_site(3, 2, 4, 0.456));
    sites.push_back(make_site(4, 2, 1, 0.789));

    Mps psi(std::move(sites));
    const auto psi_before = full_amplitudes(psi);

    psi.canonicalize_left(psi.length() - 1);

    if (!is_left_isometry(psi.site(0))) {
        std::cerr << "canonicalize_left: site 0 is not a left isometry\n";
        return EXIT_FAILURE;
    }
    if (!is_left_isometry(psi.site(1))) {
        std::cerr << "canonicalize_left: site 1 is not a left isometry\n";
        return EXIT_FAILURE;
    }
    if (psi.orthogonality_center != psi.length() - 1) {
        std::cerr << "canonicalize_left: orthogonality_center not updated correctly\n";
        return EXIT_FAILURE;
    }
    if (!amplitudes_match(psi_before, full_amplitudes(psi))) {
        std::cerr << "canonicalize_left: physical state changed under gauge transform\n";
        return EXIT_FAILURE;
    }

    psi.canonicalize_right(0);

    if (!is_right_isometry(psi.site(1))) {
        std::cerr << "canonicalize_right: site 1 is not a right isometry\n";
        return EXIT_FAILURE;
    }
    if (!is_right_isometry(psi.site(2))) {
        std::cerr << "canonicalize_right: site 2 is not a right isometry\n";
        return EXIT_FAILURE;
    }
    if (psi.orthogonality_center != 0) {
        std::cerr << "canonicalize_right: orthogonality_center not updated correctly\n";
        return EXIT_FAILURE;
    }
    if (!amplitudes_match(psi_before, full_amplitudes(psi))) {
        std::cerr << "canonicalize_right: physical state changed under gauge transform\n";
        return EXIT_FAILURE;
    }

    std::cout << "All mps tests passed.\n";
    return EXIT_SUCCESS;
}
