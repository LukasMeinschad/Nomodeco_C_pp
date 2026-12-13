// Unit tests for bmatrix_fd
// Run with cmake --build build -j then ./build/tests/test_bmatrix_fd

// Main test system here used is the Water molecule

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "nomodeco/bmatrix.hpp"
#include "nomodeco/bmatrix_fd.hpp"
#include "nomodeco/internal_coords.hpp"

using namespace nomodeco;
using Scheme = FiniteDifference::Scheme;

constexpr double PI = 3.14159265358979323846;
constexpr double FD_TOL = 1e-8;

// ----- helpers 
static ICSet empty_set() {
    return ICSet{Idx2(0, 2), Idx3(0, 3), Idx3(0, 3), Idx4(0, 4), Idx4(0, 4)};
}
static Coords water() {
    Coords X(3, 3);
    X << 0.0,  0.7488258448, 0.5060473419,   // H
         0.0,  0.0,         -0.0637711825,   // O
         0.0, -0.7488258448, 0.5060473419;   // H
    return X;
}

static ICSet water_ics() {
    ICSet ics = empty_set();
    ics.bonds.resize(2, 2);
    ics.bonds << 1, 0,
                 1, 2;
    ics.angles.resize(1, 3);
    ics.angles << 0, 1, 2;   
    return ics;
}

static Vec3 atom_of(const Coords& X, int a) { return X.row(a).transpose(); }

// Helper that gives us the block of the B-matrix corresponding to atom a in row r
static Vec3 block(const BMatrix& B, Eigen::Index r, int a) {
    return B.block(r, 3 * a, 1, 3).transpose();
}

static double translation_error(const BMatrix& B) {
    // | Sum over rows of B | = 0 for translation invariance
    double m = 0;
    for (Eigen::Index r = 0; r < B.rows(); ++r) {
        Vec3 s = Vec3::Zero();
        for (Eigen::Index a = 0; a < B.cols() / 3; ++a) s += block(B, r, int(a));
        m = std::max(m, s.norm());
    }
    return m;
}

// ----- tests

TEST(WaterFD, GeometryValues) {
    const Coords X = water();
    EXPECT_NEAR(bond_length(atom_of(X, 1), atom_of(X, 0)), 0.940974652469357, 1e-12);
    EXPECT_NEAR(bond_length(atom_of(X, 1), atom_of(X, 2)), 0.940974652469357, 1e-12);
    EXPECT_NEAR(bond_angle(atom_of(X, 0), atom_of(X, 1), atom_of(X, 2)) * 180 / PI,
                105.46140747508194, 1e-9);
}

TEST(WaterFD, MatchesAnalyticBMatrix) {
    const Coords X = water();
    const BMatrix fd = b_matrix_fd(X, water_ics());
    const BMatrix an = b_matrix(X, water_ics());
    ASSERT_EQ(fd.rows(), 3);
    ASSERT_EQ(fd.cols(), 9);
    // Check that the finite difference B-matrix matches the analytic one
    // EXPECT_LT takes absolute value of difference (in this case max coefffs of the matrix) and checks that it is less than FD_TOL
    EXPECT_LT((fd - an).cwiseAbs().maxCoeff(), FD_TOL);
}

TEST(WaterFD, BondRowIsUnit) {
    // we have e_{OH} and -e_{OH} in the bond row
    const Coords X = water();
    const BMatrix B = b_matrix_fd(X, water_ics());
    const Vec3 e = (atom_of(X, 0) - atom_of(X, 1)).normalized();
    EXPECT_LT((block(B, 0, 0) - e).norm(), FD_TOL);
    EXPECT_LT((block(B, 0, 1) + e).norm(), FD_TOL);
    EXPECT_LT((block(B, 0, 2)).norm(), FD_TOL); // other H is not part of this bond
}

