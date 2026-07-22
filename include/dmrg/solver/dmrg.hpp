#pragma once

#include <functional>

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
    using SweepCallback = std::function<void(Index sweep, Scalar energy)>;

    DmrgSolver(Mps& psi, const Mpo& h, DmrgConfig config);

    // Runs full left-right-left sweeps until |dE| < energy_tol or max_sweeps is
    // reached. If given, on_sweep is called with the local ground energy found
    // after each full sweep, letting callers observe convergence as it happens.
    Scalar run(const SweepCallback& on_sweep = nullptr);

private:
    Scalar sweep_two_site();

    Mps& psi_;
    const Mpo& h_;
    DmrgConfig config_;
    Environment env_;
};

}  // namespace dmrg
