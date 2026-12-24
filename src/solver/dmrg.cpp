#include "dmrg/solver/dmrg.hpp"

#include <Eigen/SVD>
#include <Spectra/SymEigsSolver.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "dmrg/solver/effective_hamiltonian.hpp"

namespace dmrg {

namespace {

Tensor3 unflatten3(const Matrix& m, Index d0, Index d1, Index d2) {
    Tensor3 t(d0, d1, d2);
    Eigen::Map<Matrix>(t.data(), m.rows(), m.cols()) = m;
    return t;
}

// Number of singular values to keep: capped by max_bond_dim, and trimmed of
// the trailing tail that falls below svd_cutoff relative to the largest one.
Index truncation_rank(const Vector& s, const DmrgConfig& config) {
    Index chi = std::min<Index>(s.size(), config.max_bond_dim);
    if (chi < 1) chi = 1;
    const Scalar threshold = config.svd_cutoff * s(0);
    while (chi > 1 && s(chi - 1) < threshold) --chi;
    return chi;
}

}  // namespace

DmrgSolver::DmrgSolver(Mps& psi, const Mpo& h, DmrgConfig config) : psi_(psi), h_(h), config_(config) {}

Scalar DmrgSolver::sweep_two_site() {
    const Index n = psi_.length();
    Scalar energy = 0.0;

    auto ground_state = [&](Index l) -> std::pair<Scalar, Vector> {
        const Tensor3& l_env = env_.left(l);
        const Tensor3& r_env = env_.right(l + 2);
        const Tensor4& wl = h_.site(l);
        const Tensor4& wr = h_.site(l + 1);

        EffectiveHamiltonian op(l_env, wl, wr, r_env);
        const Index dim = op.rows();

        Vector guess(dim);
        {
            const Tensor4 merged = psi_.site(l).contract(psi_.site(l + 1), Pairs<1>{ Pair(MpsRight, MpsLeft) });
            guess = Eigen::Map<const Vector>(merged.data(), dim);
        }

        // A small Krylov space is enough near convergence. Nearly degenerate local
        // problems need a larger one, so it is enlarged if the solver does not converge.
        const Index nev = 1;
        for (const Index krylov_dim : { Index(6), Index(24), Index(80) }) {
            const Index ncv = std::min(dim, krylov_dim);
            Spectra::SymEigsSolver<EffectiveHamiltonian> eigs(op, nev, ncv);
            eigs.init(guess.data());
            eigs.compute(Spectra::SortRule::SmallestAlge);
            if (eigs.info() == Spectra::CompInfo::Successful) {
                return { eigs.eigenvalues()(0), eigs.eigenvectors().col(0) };
            }
            if (ncv == dim) break;
        }
        throw std::runtime_error("DmrgSolver: local eigensolver did not converge");
    };

    for (Index l = 0; l < n - 1; ++l) {
        const Index dl = psi_.site(l).dimension(0);
        const Index sl = psi_.site(l).dimension(1);
        const Index sr = psi_.site(l + 1).dimension(1);
        const Index dr = psi_.site(l + 1).dimension(2);

        const auto [local_energy, gs] = ground_state(l);
        energy = local_energy;

        Eigen::Map<const Matrix> gs_mat(gs.data(), dl * sl, sr * dr);
        Eigen::BDCSVD<Matrix> svd(gs_mat, Eigen::ComputeThinU | Eigen::ComputeThinV);

        const Index chi = truncation_rank(svd.singularValues(), config_);
        Vector s = svd.singularValues().head(chi);
        s /= s.norm();

        psi_.site(l) = unflatten3(svd.matrixU().leftCols(chi), dl, sl, chi);
        const Matrix remainder = s.asDiagonal() * svd.matrixV().leftCols(chi).transpose();
        psi_.site(l + 1) = unflatten3(remainder, chi, sr, dr);

        env_.left(l + 1) = Environment::update_left(env_.left(l), psi_.site(l), h_.site(l));
        psi_.orthogonality_center = l + 1;
    }

    for (Index l = n - 2; l >= 0; --l) {
        const Index dl = psi_.site(l).dimension(0);
        const Index sl = psi_.site(l).dimension(1);
        const Index sr = psi_.site(l + 1).dimension(1);
        const Index dr = psi_.site(l + 1).dimension(2);

        const auto [local_energy, gs] = ground_state(l);
        energy = local_energy;

        Eigen::Map<const Matrix> gs_mat(gs.data(), dl * sl, sr * dr);
        Eigen::BDCSVD<Matrix> svd(gs_mat, Eigen::ComputeThinU | Eigen::ComputeThinV);

        const Index chi = truncation_rank(svd.singularValues(), config_);
        Vector s = svd.singularValues().head(chi);
        s /= s.norm();

        psi_.site(l + 1) = unflatten3(svd.matrixV().leftCols(chi).transpose(), chi, sr, dr);
        const Matrix remainder = svd.matrixU().leftCols(chi) * s.asDiagonal();
        psi_.site(l) = unflatten3(remainder, dl, sl, chi);

        env_.right(l + 1) = Environment::update_right(env_.right(l + 2), psi_.site(l + 1), h_.site(l + 1));
        psi_.orthogonality_center = l;
    }

    return energy;
}

Scalar DmrgSolver::run(const SweepCallback& on_sweep) {
    const Index n = psi_.length();
    if (n < 2) throw std::invalid_argument("DmrgSolver::run: chain must have at least 2 sites");

    env_.reset(n);
    env_.left(0) = Environment::boundary(1);
    env_.right(n) = Environment::boundary(1);

    psi_.canonicalize_right(0);
    for (Index i = n - 1; i >= 1; --i) {
        env_.right(i) = Environment::update_right(env_.right(i + 1), psi_.site(i), h_.site(i));
    }

    Scalar energy = std::numeric_limits<Scalar>::max();
    for (Index sweep = 0; sweep < config_.max_sweeps; ++sweep) {
        const Scalar new_energy = sweep_two_site();
        if (on_sweep) on_sweep(sweep, new_energy);
        const bool converged = std::abs(new_energy - energy) < config_.energy_tol;
        energy = new_energy;
        if (converged) break;
    }
    return energy;
}

}  // namespace dmrg
