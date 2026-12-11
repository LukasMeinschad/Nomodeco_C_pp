// Unit test for the bmatrix.cpp file
// Build and run via cmake --build build -j 
// Then ./build/tests/test_bmatrix

#include <gtest/gtest.h>
#include <cmath>
#include <functional> 

#include "nomodeco/bmatrix.hpp"
#include "nomodeco/geometry.hpp"

using namespace nomodeco;

constexpr double TOL = 1e-12; // exact formulas
constexpr double FD_TOL = 1e-7; // finite difference formulas


// Helpers

static void expect_vec_near(const Vec3& a, const Vec3& b, double tol = TOL) {
    // Compare two vectors with a tolerance
    for (int k = 0; k <3; ++k) EXPECT_NEAR(a[k], b[k], tol) << "component " << k;
}

// Numerical Derivative of a scalar function f:
// df/dx_atom ~ (f(x + h) - f(x - h)) / (2 * h) for x,y,z

using ScalarFn = std::function<double(const std::vector<Vec3>&)>; // function that takes a vector of Vec3 and returns a double

static Vec3 numerical_gradient(const ScalarFn& f, std::vector<Vec3> atoms, int which, double h = 1e-6) {
    Vec3 grad;
    for (int k = 0; k < 3; ++k) {
        const double x0 = atoms[which][k];
        atoms[which][k] = x0 + h;
        const double f_plus = f(atoms);
        atoms[which][k] = x0 - h;
        const double f_minus = f(atoms);
        atoms[which][k] = x0; // restore
        grad[k] = (f_plus - f_minus) / (2 * h);
    }
    return grad;
}

// ---- Test the Angle Entries first ----

static double angle(const std::vector<Vec3>& p) {
    // p = {A, B, C} 
    return std::acos(cos_angle(p[2], p[0], p[1])); // angle at A
}
TEST (AngleEntries, RightAngleKnownValues) {
    // A at origin, B on x-axis, C on y axis = 90 degrees
    const auto e = angle_entries(Vec3(0,0,0), Vec3(1,0,0), Vec3(0,1,0));
    expect_vec_near(e.b, Vec3(0, -1, 0));
    expect_vec_near(e.c, Vec3(-1, 0, 0));
    expect_vec_near(e.a, Vec3(1, 1, 0));
}

TEST (AngleEntries, ScalesWithOneOverBondLength) {
    // Doubling A-B halves the derivative with respect to B
    const auto e = angle_entries(Vec3(0,0,0), Vec3(2,0,0), Vec3(0,1,0));
    expect_vec_near(e.b, Vec3(0, -0.5, 0));
    expect_vec_near(e.c, Vec3(-1, 0, 0));
}

TEST (AngleEntries, SumIsZero) {
    // Moving all the atoms does not change the angle!
    const auto e = angle_entries(Vec3(0.1,0.2,0.3), Vec3(1.2, -0.4, 0.5), Vec3(-0.7, 0.9, 0.1));
    expect_vec_near(e.a + e.b + e.c, Vec3::Zero());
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

// ---- Test the Linear Angle Entries ----

// Linear molecule along the z-axis 
static const Vec3 LIN_A(0, 0, 0), LIN_B(0, 0, 1.16), LIN_C(0, 0, -1.16);

TEST(LinearAngleEntries, KnownValuesFirstPlane) {
    // e_AB = (0,0,1) rotated about y -> u = (1,0,0), bending in xz plane
    const auto e = linear_angle_entries(Vec3(0,0,0), Vec3(0,0,1), Vec3(0,0,-1), false);
    expect_vec_near(e.b, Vec3(-1, 0, 0));
    expect_vec_near(e.c, Vec3(-1, 0, 0));
    expect_vec_near(e.a, Vec3(2, 0, 0));
}

TEST(LinearAngleEntries, KnownValuesSecondPlane) {
    // e_AB x u = (0,0,1) x (1,0,0) = (0,1,0) bending in yz plane
    const auto e = linear_angle_entries(Vec3(0,0,0), Vec3(0,0,1), Vec3(0,0,-1), true);
    expect_vec_near(e.b, Vec3(0, -1, 0));
    expect_vec_near(e.c, Vec3(0, -1, 0));
    expect_vec_near(e.a, Vec3(0, 2, 0));
}

TEST(LinearAngleEntries, SumIsZero) {
    // Moving all the atoms does not change the angle!
    for (bool second: {false, true}) {
        const auto e = linear_angle_entries(LIN_A, LIN_B, LIN_C, second);
        expect_vec_near(e.a + e.b + e.c, Vec3::Zero());
    }
}

TEST(LinearAngleEntries, MatchesFiniteDifferences) {
    // The linear bend as a function: both bonds are tilted away from the axis
    for (bool second : {false, true}) {
        const Vec3 axis = unit(LIN_A, LIN_B);
        const Vec3 d = -linear_angle_entries(LIN_A, LIN_B, LIN_C, second).b.normalized();
        const ScalarFn q = [&](const std::vector<Vec3>& p) {  // p = {A, B, C}
            const Vec3 ab = p[1] - p[0], ac = p[2] - p[0];
            return -(std::atan2(ab.dot(d), ab.dot(axis)) + std::atan2(ac.dot(d), -ac.dot(axis)));
        };
        const std::vector<Vec3> p = {LIN_A, LIN_B, LIN_C};
        const auto e = linear_angle_entries(LIN_A, LIN_B, LIN_C, second);
        expect_vec_near(e.a, numerical_gradient(q, p, 0), FD_TOL);
        expect_vec_near(e.b, numerical_gradient(q, p, 1), FD_TOL);
        expect_vec_near(e.c, numerical_gradient(q, p, 2), FD_TOL);
    }
}