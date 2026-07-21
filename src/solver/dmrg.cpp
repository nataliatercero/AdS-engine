#include "dmrg/solver/dmrg.hpp"

#include <stdexcept>

namespace dmrg {

DmrgSolver::DmrgSolver(Mps& psi, const Mpo& h, DmrgConfig config)
    : psi_(psi), h_(h), config_(config) {}

Scalar DmrgSolver::sweep_two_site() { throw std::logic_error("DmrgSolver::sweep_two_site not implemented"); }

Scalar DmrgSolver::run() { throw std::logic_error("DmrgSolver::run not implemented"); }

}  // namespace dmrg
