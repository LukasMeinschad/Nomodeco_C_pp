// Tests for the primitive C generation


#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>



#include "nomodeco/bmatrix.hpp"
#include "nomodeco/ic_generation.hpp"

using namespace nomodeco;

constexpr double PI = 3.14159265358979323846;


static Coords water() {
    Coords X(3, 3);
    X << 0.0,  0.7488258448, 0.5060473419,   // H
         0.0,  0.0,         -0.0637711825,   // O
         0.0, -0.7488258448, 0.5060473419;   // H
    return X;

}
static const std::vector<std::string> WATER_SYM = {"H1", "O1", "H2"};



// C, O, O (linear)
static Coords co2() {
    Coords X(3, 3);
    X <<  0.0,  0.0, 0.0,
          1.16, 0.0, 0.0,
         -1.16, 0.0, 0.0;
    return X;
}
static const std::vector<std::string> CO2_SYM = {"C1", "O1", "O2"};

// O1, O2, H1 (on O1), H2 (on O2), skewed
static Coords h2o2() {
    Coords X(4, 3);
    X <<  0.000,  0.734, -0.053,
          0.000, -0.734, -0.053,
          0.839,  0.880,  0.422,
         -0.839, -0.880,  0.422;
    return X;
}
static const std::vector<std::string> H2O2_SYM = {"O1", "O2", "H1", "H2"};

// N, H, H, H (pyramidal)
static Coords nh3() {
    Coords X(4, 3);
    X <<  0.00,  0.000,  0.10,
          0.94,  0.000, -0.27,
         -0.47,  0.814, -0.27,
         -0.47, -0.814, -0.27;
    return X;
}
static const std::vector<std::string> NH3_SYM = {"N1", "H1", "H2", "H3"};

// C, H, H, H, H (tetrahedral)
static Coords methane() {
    const double a = 1.09 / std::sqrt(3.0);
    Coords X(5, 3);
    X <<  0,  0,  0,
          a,  a,  a,
          a, -a, -a,
         -a,  a, -a,
         -a, -a,  a;
    return X;
}
static const std::vector<std::string> CH4_SYM = {"C1", "H1", "H2", "H3", "H4"};

static std::vector<Bond> bonds_of(const Coords& X, const std::vector<std::string>& sym) {
    return covalent_bonds(degree_of_covalence(X, sym));
}

static Neighbors nb_of(const Coords& X, const std::vector<std::string>& sym) {
    return neighbors(int(X.rows()), bonds_of(X, sym));
}

// Row r of index matrix as an array for expect_eq checks
template <typename M>
static std::array<int, M::ColsAtCompileTime> row(const M& m, Eigen::Index r) {
    std::array<int, M::ColsAtCompileTime> a{};
    for (int c = 0; c < M::ColsAtCompileTime; ++c) a[c] = m(r, c);
    return a;
}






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

TEST(CovalentBonds, Water) {
    // O-H bonded, H-H not
    const std::vector<Bond> expected = {{0, 1}, {1, 2}};
    EXPECT_EQ(bonds_of(water(), WATER_SYM), expected);
}


TEST(CovalentBonds, H2O2) {
    // O1-O2, O1-H1, O2-H2
    const std::vector<Bond> expected = {{0, 1}, {0, 2}, {1, 3}};
    EXPECT_EQ(bonds_of(h2o2(), H2O2_SYM), expected);
}

TEST(CovalentBonds, IsolatedAtomsGiveNoBonds) {
    Coords X(2, 3);
    X << 0, 0, 0,
         10, 0, 0;
    EXPECT_TRUE(bonds_of(X, {"C", "C"}).empty());
}