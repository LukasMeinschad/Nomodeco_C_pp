#pragma once
// Small geometry helpers used by the B-matrix code.
// They live in a header (and not as `static` functions in bmatrix.cpp) so that
// the C++ unit tests can call them too. Functions DEFINED in a header must be
// `inline`, otherwise every .cpp that includes it gets its own copy and the
// linker reports "multiple definition".

#include <algorithm>
#include <cmath>

#include "nomodeco/bmatrix.hpp"

// Write everything in the nomodeco namespace
namespace nomodeco {

// Unit vector pointing from P to Q
inline Vec3 unit(const Vec3& P, const Vec3& Q) {
    return (Q - P).normalized();
}

// Cos of the angle P-V-Q (vertex V), clipped to [-1, 1]
inline double cos_angle(const Vec3& P, const Vec3& V, const Vec3& Q) {
    const Vec3 a = P - V, b = Q - V;
    return std::clamp(a.dot(b) / (a.norm() * b.norm()), -1.0, 1.0);
}

// Sine from cosine (for angles in [0, pi], so the sine is >= 0)
inline double sin_from_cos(double c) {
    return std::sqrt(std::max(0.0, 1.0 - c * c));
}

// Get the coordinates of atom i from the coordinate matrix X
inline Vec3 atom(const Eigen::Ref<const Coords>& X, int i) {
    return X.row(i).transpose();
}

// Write a 3-vector into row `row` of B
inline void put(BMatrix& B, Eigen::Index row, int atom_idx, const Vec3& v) {
    // Segment of 3 starting at column 3*atom_idx
    B.row(row).segment<3>(3 * atom_idx) = v.transpose();
}

}  // namespace nomodeco
