// Unit tests for the finite difference class
// Run with cmake --build build -j then ./build/tests/test_finite_difference


#include <gtest/gtest.h>

#include <cmath>

#include "nomodeco/finite_difference.hpp"
#include "nomodeco/internal_coords.hpp"

using namespace nomodeco;
using Scheme = FiniteDifference::Scheme;

// Define static functions for testing
static double sin_fn(double x) { return std::sin(x); }

TEST(FiniteDifference, DerivativeOfSine) {
    // d/dx sin(x) = cos(x)
    const double exact = std::cos(1.0);
    EXPECT_NEAR(FiniteDifference(Scheme::Forward, 1e-8).derivative(sin_fn, 1.0), exact, 1e-7);
    EXPECT_NEAR(FiniteDifference(Scheme::Central, 1e-6).derivative(sin_fn, 1.0), exact, 1e-9);
    EXPECT_NEAR(FiniteDifference(Scheme::Central4, 1e-3).derivative(sin_fn, 1.0), exact, 1e-12);
}

TEST(FiniteDifference, ExactForPolynomials){
    // Central --> exact up to order 2
    // Central4 --> exact up to order 4
    const auto quad = [](double x) { return 3 * x * x - 2 * x + 1; };       // f' = 6x - 2
    const auto quart = [](double x) { return x * x * x * x - x * x * x; };  // f' = 4x^3 - 3x^2
    EXPECT_NEAR(FiniteDifference(Scheme::Central, 0.1).derivative(quad, 2.0), 10.0, 1e-12);
    EXPECT_NEAR(FiniteDifference(Scheme::Central4, 0.1).derivative(quart, 2.0), 20.0, 1e-12);
}

TEST(FiniteDifference, ConvergenceOrder) {
    // Halving h divides the error by 2^order: Forward 2, Central 4, Central4 16
    struct Case { Scheme scheme; double h; double ratio; };
    for (const Case& c : {Case{Scheme::Forward, 1e-3, 2.0},
                          Case{Scheme::Central, 1e-2, 4.0},
                          Case{Scheme::Central4, 1e-1, 16.0}}) {
        const double exact = std::cos(1.0);
        const double err_h = std::abs(FiniteDifference(c.scheme, c.h).derivative(sin_fn, 1.0) - exact);
        const double err_h2 = std::abs(FiniteDifference(c.scheme, c.h / 2).derivative(sin_fn, 1.0) - exact);
        EXPECT_NEAR(err_h / err_h2, c.ratio, 0.1 * c.ratio) << "h = " << c.h;
    }
}


