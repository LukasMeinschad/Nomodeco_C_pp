// B-Matrix C++ port
// Formulas itself are taken 1:1 from bmatrix.py (Out of the book Wilson, Decius & Cross)


#include "nomodeco/bmatrix.hpp"
#include "nomodeco/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nomodeco {

    // Check function for different molecule indices
    // Here we use a template because it needs to work for Idx2, Idx3 and Idx4
    template <typename IdxMat>
    static void check_indices(const IdxMat& m, Eigen::Index n_atoms, const char* what) {
        // m is index matrix, n_atoms is how many atoms there are and what is a name for the error message
        for (Eigen::Index r = 0; r < m.rows(); ++r) 
            for (Eigen::Index c = 0; c < m.cols(); ++c) 
                if (m(r, c) < 0 || m(r, c) >= n_atoms) // either negative or larger than n_atoms-1
                    throw std::out_of_range(std::string("atom index out of range in ") + what + " (row " + std::to_string(r) + ")");
    }

// ----- angle bending entries C-A-B with A = central atom

AngleEntries angle_entries(const Vec3& A, const Vec3& B, const Vec3& C) {
    const double r_ab = (B-A).norm();
    const double r_ac = (C-A).norm();
    const Vec3 e_ab = (B - A) / r_ab;
    const Vec3 e_ac = (C - A) / r_ac;
    const double cos_phi = cos_angle(C, A, B);
    const double sin_phi = sin_from_cos(cos_phi);

    AngleEntries e;
    e.b = (e_ab * cos_phi - e_ac) / (r_ab * sin_phi);
    e.c = (e_ac * cos_phi - e_ab) / (r_ac * sin_phi);
    e.a = -(e.b + e.c);  
    return e; 
}

// Same as in the python script
// First plane uses u, second plane uses e_AB x u

AngleEntries linear_angle_entries(const Vec3& A, const Vec3& B, const Vec3& C, bool second_plane) {
    const double r_ab = (B - A).norm();
    const double r_ac = (C - A).norm();
    const Vec3 e_ab = (B - A) / r_ab;
    // Rotation about y axis by 90 deg
    const Vec3 u(e_ab.z(), e_ab.y(), -e_ab.x());
    const Vec3 dir = second_plane ? Vec3(e_ab.cross(u)) : u;

    AngleEntries e;
    e.b = - dir / r_ab;
    e.c = - dir / r_ac;
    e.a = -(e.b + e.c);
    return e;
}

TorsionEntries torsion_entries(const Vec3& A, const Vec3& B, const Vec3& C, const Vec3& D) {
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

    TorsionEntries e;
    e.b = -x_a / (r_ab * sin2_a);       // = (e_ac x e_ba) / (r_ab sin^2)
    e.d = -x_c / (r_cd * sin2_c);       // = (e_ca x e_dc) / (r_cd sin^2)
    e.a = x_a / (r_ab * sin2_a)
        - (cos_a / (r_ac * sin2_a)) * x_a
        + (cos_c / (r_ac * sin2_c)) * x_c;  // cross-plane term is + (Wilson)
    e.c = x_c / (r_cd * sin2_c)
        - (cos_c / (r_ac * sin2_c)) * x_c
        + (cos_a / (r_ac * sin2_a)) * x_a;  // cross-plane term is + (Wilson)
    return e;
}

OOPEntries out_of_plane_entries(const Vec3& A, const Vec3& B, const Vec3& C, const Vec3& D) {
    const double r_ab = (B - A).norm();
    const double r_ac = (C - A).norm();
    const double r_ad = (D - A).norm();
    const Vec3 e_ab = (B - A) / r_ab;
    const Vec3 e_ac = (C - A) / r_ac;
    const Vec3 e_ad = (D - A) / r_ad;

    const double cos_b = cos_angle(C, A, D), sin_b = sin_from_cos(cos_b);
    const double cos_c = cos_angle(B, A, D);
    const double cos_d = cos_angle(B, A, C);

    const Vec3 n = e_ac.cross(e_ad) / sin_b;  // unit normal of plane C-A-D
    // Signed theta, clip to [-1, 1] (original [0, 1] was wrong for theta < 0)
    const double theta = std::asin(std::clamp(e_ab.dot(n), -1.0, 1.0));
    const double cos_t = std::cos(theta);

    // General formula, also valid at theta = 0 (no planar branch needed)
    OOPEntries e;
    e.b = (n / cos_t - std::tan(theta) * e_ab) / r_ab;
    e.c = n * ((cos_b * cos_c - cos_d) / (cos_t * sin_b * sin_b)) / r_ac;
    e.d = n * ((cos_b * cos_d - cos_c) / (cos_t * sin_b * sin_b)) / r_ad;
    e.a = -(e.b + e.c + e.d);
    return e;
}

// ----- Full Assembly of the B-Matrix -----

BMatrix b_matrix(const Eigen::Ref<const Coords>& X, const ICSet& ics) {
    // Get number of atoms
    const Eigen::Index n_atoms = X.rows();
    check_indices(ics.bonds, n_atoms, "bonds");
    check_indices(ics.angles, n_atoms, "angles");
    check_indices(ics.linear_angles, n_atoms, "linear_angles");
    check_indices(ics.out_of_plane, n_atoms, "out_of_plane");
    check_indices(ics.dihedrals, n_atoms, "dihedrals");

    // Initialize the B-Matrix with Zeros
    BMatrix B = BMatrix::Zero(ics.size(), 3 * n_atoms);

    // Row offsets with the ordering described above
    const Eigen::Index off_ang = ics.bonds.rows();
    const Eigen::Index off_lin = off_ang + ics.angles.rows();
    const Eigen::Index off_oop = off_lin + ics.linear_angles.rows();
    const Eigen::Index off_dih = off_oop + ics.out_of_plane.rows();


    // Start of with the loop over the bonds
    // Bonds (i, j) d r / d x_i = e_ji, d r / d x_j = e_ij
    for (Eigen::Index r = 0; r < ics.bonds.rows(); ++r) {
        const int i = ics.bonds(r, 0), j = ics.bonds(r, 1);
        // Construct unit vector
        const Vec3 e = unit(atom(X,i), atom(X,j));
        put(B, r, i, -e);
        put(B, r, j , e);
    }

    // Angles get the entries (t0, t1, t2) with t1 being the central one
    for (Eigen::Index r = 0; r < ics.angles.rows(); ++r) {
        const int t0 = ics.angles(r, 0), t1 = ics.angles(r, 1), t2 = ics.angles(r, 2);
        const auto e = angle_entries(atom(X, t1), atom(X, t0), atom(X, t2));
        put(B, off_ang + r, t0, e.b);
        put(B, off_ang + r, t1, e.a);
        put(B, off_ang + r, t2, e.c);
    }

    // Then fill in the linear angles
    for (Eigen::Index r = 0; r < ics.linear_angles.rows(); ++r) {
        const int t0 = ics.linear_angles(r, 0), t1 = ics.linear_angles(r, 1),
                  t2 = ics.linear_angles(r, 2);
        const auto e = linear_angle_entries(atom(X, t1), atom(X, t0), atom(X, t2), r % 2 == 1);
        put(B, off_lin + r, t0, e.b);
        put(B, off_lin + r, t1, e.a);
        put(B, off_lin + r, t2, e.c);
    }

    // Next the Out-of-plane (t0, t1, t2, t3) with t0 = central atom
    for (Eigen::Index r = 0; r < ics.out_of_plane.rows(); ++r) {
        const int t0 = ics.out_of_plane(r, 0), t1 = ics.out_of_plane(r, 1),
                  t2 = ics.out_of_plane(r, 2), t3 = ics.out_of_plane(r, 3);
        // A = t0 (central), B = t1 (wagging)
        const auto e = out_of_plane_entries(atom(X, t0), atom(X, t1), atom(X, t2), atom(X, t3));
        put(B, off_oop + r, t0, e.a);
        put(B, off_oop + r, t1, e.b);
        put(B, off_oop + r, t2, e.c);
        put(B, off_oop + r, t3, e.d);
    }

    // Then next the dihedrals (t0, t1, t2, t3) with the chain t0-t1-t2-t3
        for (Eigen::Index r = 0; r < ics.dihedrals.rows(); ++r) {
        const int t0 = ics.dihedrals(r, 0), t1 = ics.dihedrals(r, 1),
                  t2 = ics.dihedrals(r, 2), t3 = ics.dihedrals(r, 3);
        const auto e = torsion_entries(atom(X, t1), atom(X, t0), atom(X, t2), atom(X, t3));
        put(B, off_dih + r, t0, e.b);
        put(B, off_dih + r, t1, e.a);
        put(B, off_dih + r, t2, e.c);
        put(B, off_dih + r, t3, e.d);
    }

    return B;
}




}
