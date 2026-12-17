// Sparse B-matrix
// Stored in compressed row form
// Every row of B belongs to one internal coordinate
// Has nonzero elementso only in:
// 6 for the bonds, 9 for the angle and 12 for dihedral and out of plane

#pragma once
#include <cstddef>
#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include "nomodeco/bmatrix.hpp"

namespace nomodeco {

    // Use Row-Major = compressed sparse row (CSR) format
    using SparseBMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

    SparseBMatrix b_matrix_sparse(const Eigen::Ref<const Coords>& coords, 
    const ICSet& ics);

    // ----------- Sparsity
    struct Sparsity {
        Eigen::Index rows = 0, cols = 0;
        Eigen::Index nnz = 0; // stored non-zero entries
        double density = 0.0; // nnz / (rows * cols)
        std::size_t dense_bytes = 0; // rows * cols
        std::size_t sparse_bytes = 0; // CSR: nnz values + nnz column indices + rows + 1 where row starts
    };

    // Structural where every stored entry counts
    Sparsity sparsity(const SparseBMatrix& B);

    // Numerical only with |value| > tol counts as non-zero
    Sparsity sparsity(const BMatrix& B, double tol = 0.0);


} // namespace nomodeco