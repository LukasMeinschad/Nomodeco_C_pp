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
    

}