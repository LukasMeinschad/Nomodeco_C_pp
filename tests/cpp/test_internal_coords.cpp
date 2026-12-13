// Unit tests for the value functions in internal_coords.hpp
// Run with cmake --build build -j then ./build/tests/test_internal_coords

#include <gtest/gtest.h>
#include <cmath>

#include "nomodeco/internal_coords.hpp"

using namespace nomodeco;

constexpr double TOL = 1e-12;
constexpr double DEG = M_PI / 180.0;

// -- Bond length tests
TEST(BondLength, Basic) {
    Vec3 a(0.0, 0.0, 0.0);
    Vec3 b(1.0, 0.0, 0.0);
    EXPECT_NEAR(bond_length(a, b), 1.0, TOL);

    Vec3 c(0.0, 1.0, 0.0);
    EXPECT_NEAR(bond_length(a, c), 1.0, TOL);
}

TEST(BondLength, Symmetric) {
    const Vec3 a(0.1, -0.2, 0.3);
    const Vec3 b(-0.4, 0.5, -0.6);
    EXPECT_NEAR(bond_length(a, b), bond_length(b, a), TOL);
}

// -- Bond angle tests

TEST(BondAngle, KnownAngles) {
    const Vec3 V(0.0,0.0,0.0), P(1.0,0.0,0.0);
    EXPECT_NEAR(bond_angle(P, V, Vec3(0.0,2.0,0.0)), 90 * DEG, TOL);
    EXPECT_NEAR(bond_angle(P, V, Vec3(0.5, std::sqrt(3)/2, 0)), 60 * DEG, TOL);
    EXPECT_NEAR(bond_angle(P, V, Vec3(-3.0, 0.0, 0.0)), 180 * DEG, TOL); // linear clipped
}

// -- Dihedral tests

// Build dihedral of chain p0-p1-p2-p3 with p1 at origin, p0 on y-axis, p2 on x-axis and p3 rotated by phi around x-axis
static double dihedral_of(double phi) {
    return dihedral(Vec3(0, 1, 0), Vec3(0,0,0), Vec3(1, 0, 0), Vec3(1, std::cos(phi), std::sin(phi)));
}

TEST(Dihedral, KnownAnglesIncludingSign) {
    for (double deg : {0.0, 30.0, 60.0, 90.0, 120.0, 179.0, -30.0, -90.0, -179.0})
        EXPECT_NEAR(dihedral_of(deg * DEG), deg * DEG, TOL) << deg << " deg";
}