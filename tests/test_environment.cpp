#include "dmrg/environment/environment.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {

dmrg::Tensor3 make_normalized_site() {
    dmrg::Tensor3 a(1, 2, 1);
    const dmrg::Scalar v = 1.0 / std::sqrt(2.0);
    a(0, 0, 0) = v;
    a(0, 1, 0) = v;
    return a;
}

dmrg::Tensor4 make_identity_mpo() {
    dmrg::Tensor4 w(1, 2, 2, 1);
    w.setZero();
    w(0, 0, 0, 0) = 1.0;
    w(0, 1, 1, 0) = 1.0;
    return w;
}

bool close(dmrg::Scalar a, dmrg::Scalar b, dmrg::Scalar tol = 1e-12) {
    return std::abs(a - b) < tol;
}

}  // namespace

int main() {
    using namespace dmrg;

    const Tensor3 boundary = Environment::boundary(1);
    const Tensor3 ket = make_normalized_site();
    const Tensor4 identity = make_identity_mpo();

    const Tensor3 l = Environment::update_left(boundary, ket, identity);
    if (l.dimension(0) != 1 || l.dimension(1) != 1 || l.dimension(2) != 1) {
        std::cerr << "update_left: unexpected shape\n";
        return EXIT_FAILURE;
    }
    if (!close(l(0, 0, 0), 1.0)) {
        std::cerr << "update_left: expected 1.0, got " << l(0, 0, 0) << '\n';
        return EXIT_FAILURE;
    }

    const Tensor3 r = Environment::update_right(boundary, ket, identity);
    if (r.dimension(0) != 1 || r.dimension(1) != 1 || r.dimension(2) != 1) {
        std::cerr << "update_right: unexpected shape\n";
        return EXIT_FAILURE;
    }
    if (!close(r(0, 0, 0), 1.0)) {
        std::cerr << "update_right: expected 1.0, got " << r(0, 0, 0) << '\n';
        return EXIT_FAILURE;
    }

    const Tensor3 l2 = Environment::update_left(l, ket, identity);
    if (!close(l2(0, 0, 0), 1.0)) {
        std::cerr << "update_left (chained, 2 sites): expected 1.0, got " << l2(0, 0, 0) << '\n';
        return EXIT_FAILURE;
    }

    std::cout << "All environment tests passed.\n";
    return EXIT_SUCCESS;
}
