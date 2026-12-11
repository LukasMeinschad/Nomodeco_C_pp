// Unit tests for bmatrix.cpp (GoogleTest).
//
// Filled step by step:
//   [x] Step 1: angle_entries
//   [ ] Step 2: linear_angle_entries
//   [ ] Step 3: torsion_entries
//   [ ] Step 4: out_of_plane_entries
//   [ ] Step 5: b_matrix (full matrix, row order, index check)
//   [ ] Step 6: b_matrix_batch
//
// Build & run:
//   cmake --build build -j && ./build/test_bmatrix

#include <gtest/gtest.h>

#include <cmath>
#include <functional>

#include "nomodeco/bmatrix.hpp"
#include "nomodeco/geometry.hpp"

using namespace nomodeco;

constexpr double TOL = 1e-12;  // for exact formulas
constexpr double FD_TOL = 1e-7;  // for finite differences

// =============================================================================
// Helpers
// =============================================================================

// Compare two 3-vectors component by component
static void expect_vec_near(const Vec3& a, const Vec3& b, double tol = TOL) {
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(a[k], b[k], tol) << "component " << k;
}

// Numerical derivative of a scalar function f with respect to the position of one atom:
//   d f / d x_atom  ~  (f(x + h) - f(x - h)) / 2h     for x, y, z
// `atoms` = positions of all atoms of the coordinate, `which` = the atom to move.
using ScalarFn = std::function<double(const std::vector<Vec3>&)>;

static Vec3 numerical_gradient(const ScalarFn& f, std::vector<Vec3> atoms, int which,
                               double h = 1e-6) {
    Vec3 grad;
    for (int k = 0; k < 3; ++k) {
        const double x0 = atoms[which][k];
        atoms[which][k] = x0 + h;
        const double f_plus = f(atoms);
        atoms[which][k] = x0 - h;
        const double f_minus = f(atoms);
        atoms[which][k] = x0;
        grad[k] = (f_plus - f_minus) / (2 * h);
    }
    return grad;
}

// =============================================================================
// Step 1: angle_entries     angle C <- A -> B,  A = central atom
//         returns e.a, e.b, e.c = d(angle) / d(position of A, B, C)
// =============================================================================

// The angle itself (in radians), the function whose derivative we test
static double angle(const std::vector<Vec3>& p) {  // p = {A, B, C}
    return std::acos(cos_angle(p[2], p[0], p[1]));
}

TEST(AngleEntries, RightAngleKnownValues) {
    // A at origin, B on x-axis, C on y-axis -> 90 degrees, all bond lengths 1.
    // Moving B towards C (+y) closes the angle -> d(angle)/dB = (0, -1, 0)
    // Moving C towards B (+x) closes the angle -> d(angle)/dC = (-1, 0, 0)
    const auto e = angle_entries(Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0));
    expect_vec_near(e.b, Vec3(0, -1, 0));
    expect_vec_near(e.c, Vec3(-1, 0, 0));
    expect_vec_near(e.a, Vec3(1, 1, 0));
}

TEST(AngleEntries, ScalesWithOneOverBondLength) {
    // Doubling A-B halves the derivative for B (same angle change needs twice the motion)
    const auto e = angle_entries(Vec3(0, 0, 0), Vec3(2, 0, 0), Vec3(0, 1, 0));
    expect_vec_near(e.b, Vec3(0, -0.5, 0));
    expect_vec_near(e.c, Vec3(-1, 0, 0));
}

TEST(AngleEntries, SumIsZero) {
    // Moving the whole molecule does not change the angle -> e.a + e.b + e.c = 0
    const auto e = angle_entries(Vec3(0.1, 0.2, 0.3), Vec3(1.2, -0.4, 0.5), Vec3(-0.7, 0.9, 0.1));
    expect_vec_near(e.a + e.b + e.c, Vec3::Zero());
}

TEST(AngleEntries, PerpendicularToBonds) {
    // Stretching a bond does not change the angle -> e.b is perpendicular to A-B,
    // e.c is perpendicular to A-C
    const Vec3 A(0.1, 0.2, 0.3), B(1.2, -0.4, 0.5), C(-0.7, 0.9, 0.1);
    const auto e = angle_entries(A, B, C);
    EXPECT_NEAR(e.b.dot(B - A), 0.0, TOL);
    EXPECT_NEAR(e.c.dot(C - A), 0.0, TOL);
}

TEST(AngleEntries, MatchesFiniteDifferences) {
    // Several geometries: 30, 60, 104.5 (water), 150 degrees, plus a 3D one
    const std::vector<std::vector<Vec3>> geometries = {
        {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(std::cos(M_PI / 6), std::sin(M_PI / 6), 0)},
        {Vec3(0, 0, 0), Vec3(1.5, 0, 0), Vec3(0.5, 0.8, 0)},
        {Vec3(0, 0, 0.1173), Vec3(0, 0.7572, -0.4692), Vec3(0, -0.7572, -0.4692)},
        {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(-0.9, 0.5, 0)},
        {Vec3(0.1, 0.2, 0.3), Vec3(1.2, -0.4, 0.5), Vec3(-0.7, 0.9, 0.1)},
    };
    for (const auto& p : geometries) {
        const auto e = angle_entries(p[0], p[1], p[2]);
        expect_vec_near(e.a, numerical_gradient(angle, p, 0), FD_TOL);
        expect_vec_near(e.b, numerical_gradient(angle, p, 1), FD_TOL);
        expect_vec_near(e.c, numerical_gradient(angle, p, 2), FD_TOL);
    }
}

// =============================================================================
// Step 2: linear_angle_entries           (to do)
// =============================================================================

// =============================================================================
// Step 3: torsion_entries                (to do)
// =============================================================================

// =============================================================================
// Step 4: out_of_plane_entries           (to do)
// =============================================================================

// =============================================================================
// Step 5: b_matrix                       (to do)
// =============================================================================

// =============================================================================
// Step 6: b_matrix_batch                 (to do)
// =============================================================================
