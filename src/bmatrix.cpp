// Wilson B-matrix for Nomodeco: C++ port of bmatrix.py
//
// The formulas are taken 1:1 from bmatrix.py (Wilson, Decius & Cross,
// "Molecular Vibrations", ch. 4). Differences in implementation only:
//   * sin(acos(c)) is computed as sqrt(1 - c^2) and cos(acos(c)) as c
//     (mathematically identical, saves trig calls);
//   * every quantity is computed once per coordinate instead of once per
//     function call (Python recomputes bond lengths/angles up to ~10x).

#include "nomodeco/bmatrix.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nomodeco {
namespace {

// ----- small geometry helpers ----------------------------------------------

// Unit vector pointing from P to Q (normalized_bond_vector(P, Q) in Python).
inline Vec3 unit(const Vec3& P, const Vec3& Q) { return (Q - P).normalized(); }

// cos of the angle P-V-Q with vertex V, clipped to [-1, 1] like np.clip
// in bond_angle().
inline double cos_angle(const Vec3& P, const Vec3& V, const Vec3& Q) {
    const Vec3 a = P - V, b = Q - V;
    return std::clamp(a.dot(b) / (a.norm() * b.norm()), -1.0, 1.0);
}

inline double sin_from_cos(double c) { return std::sqrt(std::max(0.0, 1.0 - c * c)); }

inline Vec3 atom(const Eigen::Ref<const Coords>& X, int i) { return X.row(i).transpose(); }

// Write a 3-vector into row `row`, columns 3*atom .. 3*atom+2.
inline void put(BMatrix& B, Eigen::Index row, int atom_idx, const Vec3& v) {
    B.row(row).segment<3>(3 * atom_idx) = v.transpose();
}

template <typename IdxMat>
void check_indices(const IdxMat& m, Eigen::Index n_atoms, const char* what) {
    for (Eigen::Index r = 0; r < m.rows(); ++r)
        for (Eigen::Index c = 0; c < m.cols(); ++c)
            if (m(r, c) < 0 || m(r, c) >= n_atoms)
                throw std::out_of_range(std::string("atom index out of range in ") + what +
                                        " (row " + std::to_string(r) + ")");
}

}  // namespace

// ----- angle bending:  C <- A -> B,  A = central atom -----------------------
AngleEntries angle_entries(const Vec3& A, const Vec3& B, const Vec3& C) {
    const double r_ab = (B - A).norm();
    const double r_ac = (C - A).norm();
    const Vec3 e_ab = (B - A) / r_ab;
    const Vec3 e_ac = (C - A) / r_ac;
    const double cos_phi = cos_angle(C, A, B);
    const double sin_phi = sin_from_cos(cos_phi);

    AngleEntries e;
    e.b = (e_ab * cos_phi - e_ac) / (r_ab * sin_phi);
    e.c = (e_ac * cos_phi - e_ab) / (r_ac * sin_phi);
    e.a = -(e.b + e.c);  // translational invariance: the row sums to zero
    return e;
}

// ----- linear angle bending:  C <- A -> B -----------------------------------
// Same convention as Python: u is e_AB rotated by +90 deg about the y-axis.
// First plane uses u, second plane uses e_AB x u.
// (Same limitation as Python: only meaningful for degenerate linear bends.)
AngleEntries linear_angle_entries(const Vec3& A, const Vec3& B, const Vec3& C, bool second_plane) {
    const double r_ab = (B - A).norm();
    const double r_ac = (C - A).norm();
    const Vec3 e_ab = (B - A) / r_ab;
    // Rotation about y by +90 deg: (x, y, z) -> (z, y, -x)
    const Vec3 u(e_ab.z(), e_ab.y(), -e_ab.x());
    const Vec3 dir = second_plane ? Vec3(e_ab.cross(u)) : u;

    AngleEntries e;
    e.b = -dir / r_ab;
    e.c = -dir / r_ac;
    e.a = -(e.b + e.c);
    return e;
}

// ----- torsion:  B - A - C - D,  A and C central ----------------------------
TorsionEntries torsion_entries(const Vec3& A, const Vec3& B, const Vec3& C, const Vec3& D,
                               bool wilson_sign) {
    const double r_ab = (B - A).norm();
    const double r_ac = (C - A).norm();
    const double r_cd = (D - C).norm();
    const Vec3 e_ba = unit(B, A);   // B -> A
    const Vec3 e_ac = unit(A, C);   // A -> C
    const Vec3 e_ca = -e_ac;        // C -> A
    const Vec3 e_dc = unit(D, C);   // D -> C

    const double cos_a = cos_angle(B, A, C);  // angle at A
    const double cos_c = cos_angle(A, C, D);  // angle at C
    const double sin2_a = 1.0 - cos_a * cos_a;
    const double sin2_c = 1.0 - cos_c * cos_c;

    const Vec3 x_a = e_ba.cross(e_ac);  // normal of plane B-A-C
    const Vec3 x_c = e_dc.cross(e_ca);  // normal of plane A-C-D

    // bmatrix.py subtracts the cross terms; Wilson (and translational
    // invariance, sum of all four entries = 0) requires adding them.
    const double s = wilson_sign ? -1.0 : 1.0;

    TorsionEntries e;
    e.b = -x_a / (r_ab * sin2_a);       // = (e_ac x e_ba) / (r_ab sin^2)
    e.d = -x_c / (r_cd * sin2_c);       // = (e_ca x e_dc) / (r_cd sin^2)
    e.a = x_a / (r_ab * sin2_a)
        - (cos_a / (r_ac * sin2_a)) * x_a
        - s * (cos_c / (r_ac * sin2_c)) * x_c;
    e.c = x_c / (r_cd * sin2_c)
        - (cos_c / (r_ac * sin2_c)) * x_c
        - s * (cos_a / (r_ac * sin2_a)) * x_a;
    return e;
}

// ----- out-of-plane:  B, C, D bound to A,  B is the wagging atom ------------
OOPEntries out_of_plane_entries(const Vec3& A, const Vec3& B, const Vec3& C, const Vec3& D,
                                bool allow_negative) {
    const double r_ab = (B - A).norm();
    const double r_ac = (C - A).norm();
    const double r_ad = (D - A).norm();
    const Vec3 e_ab = (B - A) / r_ab;
    const Vec3 e_ac = (C - A) / r_ac;
    const Vec3 e_ad = (D - A) / r_ad;

    const double cos_b = cos_angle(C, A, D), sin_b = sin_from_cos(cos_b);
    const double cos_c = cos_angle(B, A, D), sin_c = sin_from_cos(cos_c);
    const double cos_d = cos_angle(B, A, C), sin_d = sin_from_cos(cos_d);

    const Vec3 n = e_ac.cross(e_ad) / sin_b;  // unit normal of plane C-A-D
    // Python clips sin(theta) to [0, 1], i.e. negative theta is treated as 0.
    const double theta = std::asin(std::clamp(e_ab.dot(n), allow_negative ? -1.0 : 0.0, 1.0));

    OOPEntries e;
    if (std::abs(theta) <= 1e-8) {  // np.isclose(theta, 0): planar case
        e.b = n / r_ab;
        e.c = n * (sin_c / sin_b) / r_ac;
        e.d = n * (sin_d / sin_b) / r_ad;
    } else {
        const double cos_t = std::cos(theta);
        e.b = (n / cos_t - std::tan(theta) * e_ab) / r_ab;
        e.c = n * ((cos_b * cos_c - cos_d) / (cos_t * sin_b * sin_b)) / r_ac;
        e.d = n * ((cos_b * cos_d - cos_c) / (cos_t * sin_b * sin_b)) / r_ad;
    }
    e.a = -(e.b + e.c + e.d);
    return e;
}

// ----- full B-matrix ---------------------------------------------------------
BMatrix b_matrix(const Eigen::Ref<const Coords>& X, const ICSet& ics, Convention conv) {
    const bool wilson = (conv == Convention::Wilson);
    const Eigen::Index n_atoms = X.rows();
    check_indices(ics.bonds, n_atoms, "bonds");
    check_indices(ics.angles, n_atoms, "angles");
    check_indices(ics.linear_angles, n_atoms, "linear_angles");
    check_indices(ics.out_of_plane, n_atoms, "out_of_plane");
    check_indices(ics.dihedrals, n_atoms, "dihedrals");

    BMatrix B = BMatrix::Zero(ics.size(), 3 * n_atoms);

    // Row offsets of each block (same order as Python).
    const Eigen::Index off_ang = ics.bonds.rows();
    const Eigen::Index off_lin = off_ang + ics.angles.rows();
    const Eigen::Index off_oop = off_lin + ics.linear_angles.rows();
    const Eigen::Index off_dih = off_oop + ics.out_of_plane.rows();

    // Bonds (i, j): d r / d x_i = e_ji,  d r / d x_j = e_ij
    for (Eigen::Index r = 0; r < ics.bonds.rows(); ++r) {
        const int i = ics.bonds(r, 0), j = ics.bonds(r, 1);
        const Vec3 e = unit(atom(X, i), atom(X, j));
        put(B, r, i, -e);
        put(B, r, j, e);
    }

    // Angles (t0, t1, t2), t1 = vertex.  Python: A=t1, B=t0, C=t2.
    for (Eigen::Index r = 0; r < ics.angles.rows(); ++r) {
        const int t0 = ics.angles(r, 0), t1 = ics.angles(r, 1), t2 = ics.angles(r, 2);
        const auto e = angle_entries(atom(X, t1), atom(X, t0), atom(X, t2));
        put(B, off_ang + r, t0, e.b);
        put(B, off_ang + r, t1, e.a);
        put(B, off_ang + r, t2, e.c);
    }

    // Linear angles: alternate between first and second plane, as in Python.
    for (Eigen::Index r = 0; r < ics.linear_angles.rows(); ++r) {
        const int t0 = ics.linear_angles(r, 0), t1 = ics.linear_angles(r, 1),
                  t2 = ics.linear_angles(r, 2);
        const auto e = linear_angle_entries(atom(X, t1), atom(X, t0), atom(X, t2), r % 2 == 1);
        put(B, off_lin + r, t0, e.b);
        put(B, off_lin + r, t1, e.a);
        put(B, off_lin + r, t2, e.c);
    }

    // Out-of-plane (t0, t1, t2, t3) as generated by Nomodeco: t0 = central atom.
    //
    // Convention::Python reproduces bmatrix.py, which calls the entry functions
    // with (A=t1, B=t0, C=t2, D=t3): the geometry is evaluated as if the
    // WAGGING atom t1 were the center (probably a bug).
    // Convention::Wilson uses the central atom t0 as center (A=t0, B=t1).
    for (Eigen::Index r = 0; r < ics.out_of_plane.rows(); ++r) {
        const int t0 = ics.out_of_plane(r, 0), t1 = ics.out_of_plane(r, 1),
                  t2 = ics.out_of_plane(r, 2), t3 = ics.out_of_plane(r, 3);
        const auto e = wilson
            ? out_of_plane_entries(atom(X, t0), atom(X, t1), atom(X, t2), atom(X, t3), true)
            : out_of_plane_entries(atom(X, t1), atom(X, t0), atom(X, t2), atom(X, t3), false);
        put(B, off_oop + r, t0, e.a);
        put(B, off_oop + r, t1, e.b);
        put(B, off_oop + r, t2, e.c);
        put(B, off_oop + r, t3, e.d);
    }

    // Dihedrals (t0, t1, t2, t3): chain t0-t1-t2-t3.  Python: A=t1, B=t0, C=t2, D=t3.
    for (Eigen::Index r = 0; r < ics.dihedrals.rows(); ++r) {
        const int t0 = ics.dihedrals(r, 0), t1 = ics.dihedrals(r, 1),
                  t2 = ics.dihedrals(r, 2), t3 = ics.dihedrals(r, 3);
        const auto e = torsion_entries(atom(X, t1), atom(X, t0), atom(X, t2), atom(X, t3), wilson);
        put(B, off_dih + r, t0, e.b);
        put(B, off_dih + r, t1, e.a);
        put(B, off_dih + r, t2, e.c);
        put(B, off_dih + r, t3, e.d);
    }

    return B;
}

// ----- many IC sets in parallel ----------------------------------------------
std::vector<BMatrix> b_matrix_batch(const Eigen::Ref<const Coords>& X,
                                    const std::vector<ICSet>& sets, Convention conv) {
    // Validate up front: exceptions must not escape an OpenMP region.
    for (const auto& s : sets) {
        check_indices(s.bonds, X.rows(), "bonds");
        check_indices(s.angles, X.rows(), "angles");
        check_indices(s.linear_angles, X.rows(), "linear_angles");
        check_indices(s.out_of_plane, X.rows(), "out_of_plane");
        check_indices(s.dihedrals, X.rows(), "dihedrals");
    }

    std::vector<BMatrix> out(sets.size());
    const long n = static_cast<long>(sets.size());
    // dynamic schedule: IC sets can differ in size.
#pragma omp parallel for schedule(dynamic)
    for (long k = 0; k < n; ++k) out[k] = b_matrix(X, sets[k], conv);
    return out;
}

}  // namespace nomodeco
