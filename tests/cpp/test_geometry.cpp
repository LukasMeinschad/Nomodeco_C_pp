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
