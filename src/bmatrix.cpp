// B-Matrix C++ port

#include "nomodeco/bmatrix.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

// Write everything in the nomodeco namespace
namespace nomodeco {

// Unit vector pointing from P to Q
static Vec3 unit(const Vec3& P, const Vec3& Q) {
    return (Q - P).normalized();
}
// Cos of the Angle P-V-Q clipped to [-1, 1]
static double cos_angle(const Vec3& P, const Vec3& V, const Vec3& Q) {
    const Vec3 a = P - V, b = Q - V;
    return std::clamp(a.dot(b) / (a.norm() * b.norm()), -1.0, 1.0);
}

// Sinus from Cosinus
static double sin_from_cos(double c) {
    return std::sqrt(std::max(0.0, 1.0 - c * c));
}

// Get the coordinates of atom i from the coordinate matrix X
static Vec3 atom(const Eigen::Ref<const Coords>& X, int i) {
    return X.row(i).transpose();
}

// Write a 3-vector into row
static void put(BMatrix& B, Eigen::Index row, int atom_idx, const Vec3& v) {
    // Segment of 3 starting at 3*atom_idx
    B.row(row).segment<3>(3* atom_idx) = v.transpose();
}


}
