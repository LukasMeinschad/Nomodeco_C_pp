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
