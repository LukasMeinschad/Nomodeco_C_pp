#pragma once 
// Implementation of the value functions of internal coordinates: q(x)
// These effectively compute the coordinates themselves, then a finite difference scheme for the B-matrix needs only these function
// B[i][j] =  d q_i / d x_j 
// Note that this here are purely mathematical definitions of these coordinates, any sign conventions are handled in the B-Matrix code

#include <algorithm>
#include <cmath>

#include "nomodeco/bmatrix.hpp" // for the Vec3 Type

namespace nomodeco {

    // Bond length |b-a|
    inline double bond_length(const Vec3& a, const Vec3& b) {
        return (b - a).norm();
    }

    // Angle p - vertex -q in radians with range [0, pi]
    // at exactly 0 or 180 deg, the derivative is infinite --> use linear_bend() for those geometries
    inline double bond_angle(const Vec3& p, const Vec3& vertex, const Vec3& q) {
        const Vec3 u = p - vertex, w = q - vertex;
        return std::acos(std::clamp(u.dot(w) / (u.norm() * w.norm()), -1.0, 1.0));
    }

    // Dihedral angle of the chain p0-p1-p2-p3 in radiands with range (-pi, pi]
    inline double dihedral(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3) {
        const Vec3 b0 = p1 - p0, b1 = p2 - p1, b2 = p3 - p2;
        const Vec3 n1 = b0.cross(b1), n2 = b1.cross(b2); // Normal vectors
        return std::atan2(b1.norm() * b0.dot(n2), n1.dot(n2));
    }

    // Out-of-plance angle:
    // Bond center -> wag and the planne spanned by center -> c and d 
    inline double out_of_plane_angle(const Vec3& center, const Vec3& wag, const Vec3& c, const Vec3& d) {
        const Vec3 e_w = (wag - center).normalized();
        const Vec3 n = (c - center).normalized().cross((d - center).normalized());
        return std::asin(std::clamp(e_w.dot(n) / n.norm(), -1.0, 1.0));
    }

    // Linear bend of chain c - center - b with:
    // Axis is unit vector along molecule
    // direction is the unit vector of the bend direction, perpencidular to the axis
    inline double linear_bend(const Vec3& center, const Vec3& b, const Vec3& c,
                          const Vec3& axis, const Vec3& direction) {
    const Vec3 cb = b - center, cc = c - center;
    return -(std::atan2(cb.dot(direction), cb.dot(axis)) +
             std::atan2(cc.dot(direction), -cc.dot(axis)));
}
}