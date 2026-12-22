// Unit tests for the bmatrix_sparse.cpp file

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

#include "nomodeco/bmatrix.hpp"
#include "nomodeco/bmatrix_sparse.hpp"

using namespace nomodeco;

constexpr double TOL = 1e-12;
using StorageIndex = SparseBMatrix::StorageIndex;


// ----- helpers

// ----- helpers

static ICSet empty_set() {
    return ICSet{Idx2(0, 2), Idx3(0, 3), Idx3(0, 3), Idx4(0, 4), Idx4(0, 4)};
}

// Water lies in the yz-plane: every x-derivative is exactly 0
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

// No symmetry, so every entry of a row is non-zero
static Coords generic4() {
    Coords X(4, 3);
    X <<  0.00,  0.00, 0.00,
          1.10,  0.10, 0.20,
         -0.30,  1.00, 0.15,
          0.20, -0.40, 1.05;
    return X;
}

// One coordinate of every type (two linear angles -> both planes)
static ICSet generic4_ics() {
    ICSet ics = empty_set();
    ics.bonds.resize(1, 2);
    ics.bonds << 0, 1;
    ics.angles.resize(1, 3);
    ics.angles << 1, 0, 2;
    ics.linear_angles.resize(2, 3);
    ics.linear_angles << 1, 0, 2,
                         1, 0, 2;
    ics.out_of_plane.resize(1, 4);
    ics.out_of_plane << 0, 1, 2, 3;
    ics.dihedrals.resize(1, 4);
    ics.dihedrals << 1, 0, 2, 3;
    return ics;
}

// Number of stored entries in row r (needs a compressed matrix)
static Eigen::Index row_nnz(const SparseBMatrix& B, Eigen::Index r) {
    return B.outerIndexPtr()[r + 1] - B.outerIndexPtr()[r];
}

// CSR memory: values + column indices + (rows + 1) row starts
static std::size_t expected_csr_bytes(Eigen::Index rows, Eigen::Index nnz) {
    return std::size_t(nnz) * sizeof(double)
         + std::size_t(nnz) * sizeof(StorageIndex)
         + std::size_t(rows + 1) * sizeof(StorageIndex);
}

TEST(SparseBMatrix, ShapeMatchesDense) {
    const SparseBMatrix B = b_matrix_sparse(water(), water_ics());
    EXPECT_EQ(B.rows(), 3);
    EXPECT_EQ(B.cols(), 9);
}

TEST(SparseBMatrix, IsCompressed) {
    const SparseBMatrix B = b_matrix_sparse(generic4(), generic4_ics());
    EXPECT_TRUE(B.isCompressed());
}

TEST(SparseBMatrix, WaterMatchesDense) {
    const SparseBMatrix S = b_matrix_sparse(water(), water_ics());
    const BMatrix D = b_matrix(water(), water_ics());
    EXPECT_LT((BMatrix(S.toDense()) - D).cwiseAbs().maxCoeff(), TOL);
}

TEST(SparseBMatrix, GenericMatchesDense) {
    // One coordinate of every type on a geometry without symmetry: every row
    // (bond, angle, both linear planes, out-of-plane, dihedral) must equal the dense one
    const SparseBMatrix S = b_matrix_sparse(generic4(), generic4_ics());
    const BMatrix D = b_matrix(generic4(), generic4_ics());
    ASSERT_EQ(S.rows(), D.rows());
    ASSERT_EQ(S.cols(), D.cols());
    const BMatrix diff = BMatrix(S.toDense()) - D;
    for (Eigen::Index r = 0; r < D.rows(); ++r)
        EXPECT_LT(diff.row(r).cwiseAbs().maxCoeff(), TOL) << "row " << r;
}

TEST(SparseBMatrix, NonZerosPerRowType) {
    const SparseBMatrix B = b_matrix_sparse(generic4(), generic4_ics());
    ASSERT_TRUE(B.isCompressed());
    ASSERT_EQ(B.rows(), 6);
    EXPECT_EQ(row_nnz(B, 0), 6);   // bond
    EXPECT_EQ(row_nnz(B, 1), 9);   // angle
    EXPECT_EQ(row_nnz(B, 2), 9);   // linear angle, plane 1
    EXPECT_EQ(row_nnz(B, 3), 9);   // linear angle, plane 2
    EXPECT_EQ(row_nnz(B, 4), 12);  // out of plane
    EXPECT_EQ(row_nnz(B, 5), 12);  // dihedral
    EXPECT_EQ(B.nonZeros(), 57);
}


TEST(SparseBMatrix, TranslationInvariance) {
    // Shifting all atoms must not change any IC -> x, y, z sums per row are 0
    const SparseBMatrix B = b_matrix_sparse(generic4(), generic4_ics());
    for (Eigen::Index r = 0; r < B.rows(); ++r) {
        Vec3 s = Vec3::Zero();
        for (SparseBMatrix::InnerIterator it(B, r); it; ++it)
            s(it.col() % 3) += it.value();
        EXPECT_LT(s.norm(), TOL) << "row " << r;
    }
}
