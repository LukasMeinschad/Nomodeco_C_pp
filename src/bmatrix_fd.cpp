// B-matrix from finite differences of the internal-coordinate value functions.
// Reference implementation to validate the analytical b_matrix().

#include "nomodeco/bmatrix_fd.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "nomodeco/internal_coords.hpp"

namespace nomodeco {

// Value q(p) of one internal coordinate, p = positions of its atoms
using ValueFn = std::function<double(const std::vector<Vec3>&)>;

// Fill row `row` of B: dq/dx for each Cartesian component of each atom in `atoms`
static void fill_row(BMatrix& B, Eigen::Index row, const Eigen::Ref<const Coords>& X,
                     const std::vector<int>& atoms, const ValueFn& q,
                     const FiniteDifference& fd) {
    std::vector<Vec3> p;
    p.reserve(atoms.size());
    for (int a : atoms) p.push_back(X.row(a).transpose());

    for (std::size_t i = 0; i < atoms.size(); ++i) {
        for (int k = 0; k < 3; ++k) {
            const double x0 = p[i][k];
            const double dq = fd.derivative(
                [&](double x) {
                    p[i][k] = x;  // displace atom i along axis k
                    return q(p);
                },
                x0);
            p[i][k] = x0;  // restore
            B(row, 3 * atoms[i] + k) = dq;
        }
    }
}

// Throw std::out_of_range if any index in m is not in [0, n_atoms)
template <typename IdxMat>
static void check_indices(const IdxMat& m, Eigen::Index n_atoms, const char* what) {
    for (Eigen::Index r = 0; r < m.rows(); ++r)
        for (Eigen::Index c = 0; c < m.cols(); ++c)
            if (m(r, c) < 0 || m(r, c) >= n_atoms)
                throw std::out_of_range(std::string("atom index out of range in ") + what +
                                        " (row " + std::to_string(r) + ")");
}

BMatrix b_matrix_fd(const Eigen::Ref<const Coords>& X, const ICSet& ics,
                    const FiniteDifference& fd) {
    const Eigen::Index n_atoms = X.rows();
    check_indices(ics.bonds, n_atoms, "bonds");
    check_indices(ics.angles, n_atoms, "angles");
    check_indices(ics.linear_angles, n_atoms, "linear_angles");
    check_indices(ics.out_of_plane, n_atoms, "out_of_plane");
    check_indices(ics.dihedrals, n_atoms, "dihedrals");

    BMatrix B = BMatrix::Zero(ics.size(), 3 * n_atoms);
    Eigen::Index row = 0;  // rows filled in order: bonds, angles, linear, oop, dihedrals

    // Bonds (i, j)
    for (Eigen::Index r = 0; r < ics.bonds.rows(); ++r, ++row) {
        fill_row(B, row, X, {ics.bonds(r, 0), ics.bonds(r, 1)},
                 [](const std::vector<Vec3>& p) { return bond_length(p[0], p[1]); }, fd);
    }

    // Angles (t0, t1, t2), t1 = vertex
    for (Eigen::Index r = 0; r < ics.angles.rows(); ++r, ++row) {
        fill_row(B, row, X, {ics.angles(r, 0), ics.angles(r, 1), ics.angles(r, 2)},
                 [](const std::vector<Vec3>& p) { return bond_angle(p[0], p[1], p[2]); }, fd);
    }

    // Linear angles (t0, t1, t2), t1 = center.
    // Axis and bend direction are fixed at the reference geometry, as in bmatrix.py:
    // even rows bend along u, odd rows along axis x u.
    for (Eigen::Index r = 0; r < ics.linear_angles.rows(); ++r, ++row) {
        const int t0 = ics.linear_angles(r, 0);
        const int t1 = ics.linear_angles(r, 1);
        const int t2 = ics.linear_angles(r, 2);
        const Vec3 axis = (X.row(t0) - X.row(t1)).transpose().normalized();
        const Vec3 u(axis.z(), axis.y(), -axis.x());
        const Vec3 direction = (r % 2 == 1) ? Vec3(axis.cross(u)) : u;
        fill_row(B, row, X, {t0, t1, t2},
                 [axis, direction](const std::vector<Vec3>& p) {
                     return linear_bend(p[1], p[0], p[2], axis, direction);
                 },
                 fd);
    }

    // Out-of-plane (center, wag, c, d)
    for (Eigen::Index r = 0; r < ics.out_of_plane.rows(); ++r, ++row) {
        fill_row(B, row, X,
                 {ics.out_of_plane(r, 0), ics.out_of_plane(r, 1),
                  ics.out_of_plane(r, 2), ics.out_of_plane(r, 3)},
                 [](const std::vector<Vec3>& p) {
                     return out_of_plane_angle(p[0], p[1], p[2], p[3]);
                 },
                 fd);
    }

    // Dihedrals (t0, t1, t2, t3), chain t0-t1-t2-t3.
    // Measured relative to the reference value and wrapped to [-pi, pi], so that
    // displacements across the +-pi branch cut (e.g. trans, 180 deg) stay continuous.
    // The constant offset cancels in every difference scheme.
    for (Eigen::Index r = 0; r < ics.dihedrals.rows(); ++r, ++row) {
        const int t0 = ics.dihedrals(r, 0);
        const int t1 = ics.dihedrals(r, 1);
        const int t2 = ics.dihedrals(r, 2);
        const int t3 = ics.dihedrals(r, 3);
        const double ref = dihedral(X.row(t0).transpose(), X.row(t1).transpose(),
                                    X.row(t2).transpose(), X.row(t3).transpose());
        const double two_pi = 2.0 * std::acos(-1.0);
        fill_row(B, row, X, {t0, t1, t2, t3},
                 [ref, two_pi](const std::vector<Vec3>& p) {
                     return std::remainder(dihedral(p[0], p[1], p[2], p[3]) - ref, two_pi);
                 },
                 fd);
    }

    return B;
}

}  // namespace nomodeco
