// Tests for the primitive C generation


#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nomodeco/bmatrix.hpp"
#include "nomodeco/ic_generation.hpp"

using namespace nomodeco;

constexpr double PI = 3.14159265358979323846;


// ---- Test the Elements ----
TEST(Elements, StripsNumbering) {
    EXPECT_EQ(element_of("O1"), "O");
    EXPECT_EQ(element_of("C12"), "C");
    EXPECT_EQ(element_of("H"), "H");
    EXPECT_EQ(element_of("Cl2"), "Cl");
}

TEST(Elements, PyykkoRadii) {
    EXPECT_DOUBLE_EQ(covalent_radius("H3"), 0.32);
    EXPECT_DOUBLE_EQ(covalent_radius("C"), 0.75);
    EXPECT_DOUBLE_EQ(covalent_radius("O2"), 0.63);
    EXPECT_DOUBLE_EQ(covalent_radius("D1"), 0.25);   
    EXPECT_THROW(covalent_radius("Xx1"), std::invalid_argument);
}

// --- Test Degreee of covalence
TEST(DegreeOfCovalence, IsOneAtTheSumOfTheRadii) {
    // r = R_C + R_O = 1.38 A -> exp(-(1 - 1 )) = 1
    Coords X(2, 3);
    X << 0, 0, 0,
         1.38, 0, 0;
    EXPECT_NEAR(degree_of_covalence(X, {"C1", "O2"})(0, 1), 1.0, 1e-12);
    EXPECT_NEAR(degree_of_covalence(X, {"C1", "O2"})(1, 0), 1.0, 1e-12); // symmetric
}