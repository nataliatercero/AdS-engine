#pragma once

#include "dmrg/core/tensor_types.hpp"
#include "dmrg/environment/environment.hpp"
#include "dmrg/mpo/mpo.hpp"
#include "dmrg/mps/mps.hpp"

namespace dmrg {

struct DmrgConfig {
    Index max_bond_dim = 100;
    Scalar svd_cutoff = 1e-10;
    Index max_sweeps = 10;
    Scalar energy_tol = 1e-10;
};

class DmrgSolver {
public:
    DmrgSolver(Mps& psi, const Mpo& h, DmrgConfig config);

    Scalar run();

private:
    Scalar sweep_two_site();

    Mps& psi_;
    const Mpo& h_;
    DmrgConfig config_;
    Environment env_;
};

}  // namespace dmrg
