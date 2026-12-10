// Unit tests for the geometry helpers in geometry.hpp (GoogleTest).
//
// Build & run:
//   cmake -S . -B build && cmake --build build -j
//   ctest --test-dir build --output-on-failure      (or: ./build/test_geometry)

#include <gtest/gtest.h>

#include <cmath>

#include "nomodeco/geometry.hpp"

using namespace nomodeco;

constexpr double TOL = 1e-12;

// Helper: compare two 3-vectors component by component
static void expect_vec_near(const Vec3& a, const Vec3& b, double tol = TOL) {
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(a[k], b[k], tol) << "component " << k;
}

// ---------------------------------------------------------------- unit()
TEST(Unit, PointsFromPToQ) {
    expect_vec_near(unit(Vec3(0, 0, 0), Vec3(2, 0, 0)), Vec3(1, 0, 0));
    expect_vec_near(unit(Vec3(2, 0, 0), Vec3(0, 0, 0)), Vec3(-1, 0, 0));  // reversed direction
}

TEST(Unit, HasLengthOne) {
    const Vec3 u = unit(Vec3(1, 2, 3), Vec3(-4, 0.5, 7));
    EXPECT_NEAR(u.norm(), 1.0, TOL);
}

// ----------------------------------------------------------- cos_angle()
TEST(CosAngle, RightAngle) {
    // P=(1,0,0), V=origin, Q=(0,1,0) -> 90 deg -> cos = 0
    EXPECT_NEAR(cos_angle(Vec3(1, 0, 0), Vec3(0, 0, 0), Vec3(0, 1, 0)), 0.0, TOL);
}

TEST(CosAngle, KnownAngles) {
    const Vec3 V(0, 0, 0), P(1, 0, 0);
    EXPECT_NEAR(cos_angle(P, V, Vec3(1, 1, 0)), std::cos(M_PI / 4), TOL);    // 45 deg
    EXPECT_NEAR(cos_angle(P, V, Vec3(-1, 0, 0)), -1.0, TOL);                // 180 deg (linear)
    EXPECT_NEAR(cos_angle(P, V, Vec3(5, 0, 0)), 1.0, TOL);                  // 0 deg
}

TEST(CosAngle, IndependentOfBondLengths) {
    const Vec3 V(1, 1, 1);
    EXPECT_NEAR(cos_angle(V + Vec3(1, 0, 0), V, V + Vec3(1, 1, 0)),
                cos_angle(V + Vec3(7, 0, 0), V, V + Vec3(0.2, 0.2, 0)), TOL);
}

TEST(CosAngle, IsClippedToMinusOneOne) {
    // Nearly collinear vectors: rounding could give 1.0000000000000002 without clamp
    const double c = cos_angle(Vec3(1e8, 1e-8, 0), Vec3(0, 0, 0), Vec3(3e8, 3e-8, 0));
    EXPECT_LE(c, 1.0);
    EXPECT_GE(c, -1.0);
}

// -------------------------------------------------------- sin_from_cos()
TEST(SinFromCos, MatchesStdSin) {
    for (double phi = 0.0; phi <= M_PI; phi += 0.1)
        EXPECT_NEAR(sin_from_cos(std::cos(phi)), std::sin(phi), 1e-12) << "phi = " << phi;
}

TEST(SinFromCos, NeverNaNSlightlyOutsideRange) {
    // 1 - c*c would be negative -> sqrt(negative) = NaN without the max(0, ...)
    EXPECT_EQ(sin_from_cos(1.0 + 1e-15), 0.0);
    EXPECT_FALSE(std::isnan(sin_from_cos(-1.0 - 1e-15)));
}

// ---------------------------------------------------------------- atom()
TEST(Atom, ReturnsRowOfCoordinateMatrix) {
    Coords X(3, 3);
    X << 0, 0, 0,
         1, 2, 3,
         4, 5, 6;
    expect_vec_near(atom(X, 1), Vec3(1, 2, 3));
    expect_vec_near(atom(X, 2), Vec3(4, 5, 6));
}

// ----------------------------------------------------------------- put()
TEST(Put, WritesIntoCorrectColumns) {
    BMatrix B = BMatrix::Zero(2, 9);  // 2 internal coordinates, 3 atoms
    put(B, 1, 2, Vec3(7, 8, 9));      // row 1, atom 2 -> columns 6, 7, 8

    EXPECT_EQ(B(1, 6), 7);
    EXPECT_EQ(B(1, 7), 8);
    EXPECT_EQ(B(1, 8), 9);
    // everything else must still be zero
    EXPECT_EQ(B.row(0).norm(), 0.0);
    EXPECT_EQ(B.row(1).head(6).norm(), 0.0);
}

TEST(Put, OverwritesInsteadOfAdding) {
    // Same behaviour as Python: matrix[i, idx:idx+3] = value
    BMatrix B = BMatrix::Zero(1, 3);
    put(B, 0, 0, Vec3(1, 1, 1));
    put(B, 0, 0, Vec3(2, 3, 4));
    expect_vec_near(B.row(0).transpose(), Vec3(2, 3, 4));
}
