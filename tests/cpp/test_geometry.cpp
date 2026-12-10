// Unit tests for the geometry helpers in geometry.hpp (using GoogleTest)

// Build & run:
// cmake -S . -B build then cmake --build build -j
// cd build && ctest --output-on-failure   (or run ./build/test_geometry directly)

#include <gtest/gtest.h>
#include <cmath>
#include "nomodeco/geometry.hpp"

using namespace nomodeco;

// Define the tolerance for floating-point comparisons
constexpr double TOL = 1e-12;

static void expect_vec3_near(const Vec3& a, const Vec3& b, double tol = TOL) {
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(a[k], b[k], tol) << " component " << k;
}

// Test for the ------ unit() function
TEST(Unit, PointsFromPtoQ) {
    // Test unit vector from P to Q
    // P = (0,0,0), Q = (1,0,0) --> unit vector should be (1,0,0)
    // P = (2,0,0) Q = (0,0,0) --> unit vector should be (-1,0,0)
    expect_vec3_near(unit(Vec3(0,0,0), Vec3(2,0,0)), Vec3(1,0,0));
    expect_vec3_near(unit(Vec3(2,0,0), Vec3(0,0,0)), Vec3(-1,0,0));
}

TEST(Unit, HasLengthOne) {
    const Vec3 u = unit(Vec3(1,2,3), Vec3(-4,0.5,7));
    EXPECT_NEAR(u.norm(), 1.0, TOL);
}

// Test for the ------ cos_angle() function
TEST(CosAngle, RightAngle) {
    // P=(1,0,0), V=(0,0,0), Q=(0,1,0) -> 90 deg, cos = 0
    EXPECT_NEAR(cos_angle(Vec3(1,0,0), Vec3(0,0,0), Vec3(0,1,0)), 0.0, TOL);
}

TEST (CosAngle, KnownAngles) {
    const Vec3 V(0,0,0), P(1,0,0);
    EXPECT_NEAR(cos_angle(P, V, Vec3(1,1,0)), std::cos(M_PI/4), TOL); // 45 deg
    EXPECT_NEAR(cos_angle(P, V, Vec3(-1,0,0)), std::cos(M_PI), TOL); // 180 deg
    EXPECT_NEAR(cos_angle(P, V, Vec3(5,0,0)), std::cos(0.0), TOL); // 0 deg
}

// Test for the ------ sin_from_cos() function
TEST(SinFromCos, MatchesStdSin) {
    for (double phi = 0.0; phi <= M_PI; phi += 0.1) {
        EXPECT_NEAR(sin_from_cos(std::cos(phi)), std::sin(phi), TOL) << "phi = " << phi;
    }
}

// Test for the ------ atom() function
TEST(Atom, ReturnsRowOfCoordinateMatrix) {
    Coords X(3,3);
    X << 0, 0, 0,
         1, 2, 3,
         4, 5, 6;
    expect_vec3_near(atom(X, 0), Vec3(0,0,0));
    expect_vec3_near(atom(X, 1), Vec3(1,2,3));
    expect_vec3_near(atom(X, 2), Vec3(4,5,6));
}

// Test for the ------ put() function
TEST(Put, WritesIntoCorrectColumns) {
    BMatrix B = BMatrix::Zero(2, 9); // 2 rows, 3 atoms (3*3=9 columns)
    put(B, 1, 2, Vec3(7,8,9)); // Write into row 1, atom index 2

    EXPECT_EQ(B(1, 6), 7);
    EXPECT_EQ(B(1, 7), 8);
    EXPECT_EQ(B(1, 8), 9);
    // Everything else should still be zero
    EXPECT_EQ(B.row(0).norm(), 0.0);
    EXPECT_EQ(B.row(1).head(6).norm(), 0.0); // first 6 columns of row 1
}

TEST(Put, OverwritesInsteadOfAdding) {
    // Check that put() overwrites existing values instead of adding to them
    BMatrix B = BMatrix::Zero(1, 3);
    put(B, 0, 0, Vec3(1,1,1));
    put(B, 0, 0, Vec3(2,3,4)); // Overwrite
    expect_vec3_near(B.row(0).transpose(), Vec3(2,3,4));
}
