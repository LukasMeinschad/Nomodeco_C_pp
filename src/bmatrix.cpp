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
        - (cos_c / (r_ac * sin2_c)) * x_c;
    e.c = x_c / (r_cd * sin2_c)
        - (cos_c / (r_ac * sin2_c)) * x_c
        - (cos_a / (r_ac * sin2_a)) * x_a;
    return e;
}



}
