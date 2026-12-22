// Sparse B-matrix, see bmatrix_sparse.hpp

#include "nomodeco/bmatrix_sparse.hpp"

#include <stdexcept>
#include <string>

#include "nomodeco/geometry.hpp"   // unit, atom

namespace nomodeco {

template <typename IdxMat>
static void check_indices(const IdxMat& m, Eigen::Index n_atoms, const char* what) {
    for (Eigen::Index r = 0; r < m.rows(); ++r)
        for (Eigen::Index c = 0; c < m.cols(); ++c)
            if (m(r, c) < 0 || m(r, c) >= n_atoms)
                throw std::out_of_range(std::string("atom index out of range in ") + what);
}

// Sparse counterpart of put(): the 3 entries of atom atom_idx in row `row`.
// Space for them was reserved before, so insert() does not move memory.
static void insert3(SparseBMatrix& B, Eigen::Index row, int atom_idx, const Vec3& v) {
    for (int k = 0; k < 3; ++k) B.insert(row, 3 * atom_idx + k) = v[k];
}

SparseBMatrix b_matrix_sparse(const Eigen::Ref<const Coords>& X, const ICSet& ics) {
    check_indices(ics.bonds, X.rows(), "bonds");
    check_indices(ics.angles, X.rows(), "angles");
    check_indices(ics.linear_angles, X.rows(), "linear_angles");
    check_indices(ics.out_of_plane, X.rows(), "out_of_plane");
    check_indices(ics.dihedrals, X.rows(), "dihedrals");

    SparseBMatrix B(ics.size(), 3 * X.rows());

    // Reserve the exact number of entries per row: 3 per atom of the coordinate.
    Eigen::VectorXi per_row(ics.size());
    Eigen::Index r = 0;
    for (Eigen::Index k = 0; k < ics.bonds.rows(); ++k) per_row(r++) = 6;
    for (Eigen::Index k = 0; k < ics.angles.rows(); ++k) per_row(r++) = 9;
    for (Eigen::Index k = 0; k < ics.linear_angles.rows(); ++k) per_row(r++) = 9;
    for (Eigen::Index k = 0; k < ics.out_of_plane.rows(); ++k) per_row(r++) = 12;
    for (Eigen::Index k = 0; k < ics.dihedrals.rows(); ++k) per_row(r++) = 12;
    B.reserve(per_row);

    // Same loop as b_matrix() in bmatrix.cpp, insert3 instead of put
    const Eigen::Index off_ang = ics.bonds.rows();
    const Eigen::Index off_lin = off_ang + ics.angles.rows();
    const Eigen::Index off_oop = off_lin + ics.linear_angles.rows();
    const Eigen::Index off_dih = off_oop + ics.out_of_plane.rows();

    // Bonds (i, j)
    for (Eigen::Index k = 0; k < ics.bonds.rows(); ++k) {
        const int i = ics.bonds(k, 0), j = ics.bonds(k, 1);
        const Vec3 e = unit(atom(X, i), atom(X, j));
        insert3(B, k, i, -e);
        insert3(B, k, j, e);
    }

    // Angles (t0, t1, t2), t1 = vertex.  Python: A=t1, B=t0, C=t2.
    for (Eigen::Index k = 0; k < ics.angles.rows(); ++k) {
        const int t0 = ics.angles(k, 0), t1 = ics.angles(k, 1), t2 = ics.angles(k, 2);
        const auto e = angle_entries(atom(X, t1), atom(X, t0), atom(X, t2));
        insert3(B, off_ang + k, t0, e.b);
        insert3(B, off_ang + k, t1, e.a);
        insert3(B, off_ang + k, t2, e.c);
    }

    // Linear angles: alternate between first and second plane.
    for (Eigen::Index k = 0; k < ics.linear_angles.rows(); ++k) {
        const int t0 = ics.linear_angles(k, 0), t1 = ics.linear_angles(k, 1),
                  t2 = ics.linear_angles(k, 2);
        const auto e = linear_angle_entries(atom(X, t1), atom(X, t0), atom(X, t2), k % 2 == 1);
        insert3(B, off_lin + k, t0, e.b);
        insert3(B, off_lin + k, t1, e.a);
        insert3(B, off_lin + k, t2, e.c);
    }

    // Out-of-plane (t0, t1, t2, t3): A = t0 (central), B = t1 (wagging), C = t2, D = t3
    // (same as the dense b_matrix in bmatrix.cpp)
    for (Eigen::Index k = 0; k < ics.out_of_plane.rows(); ++k) {
        const int t0 = ics.out_of_plane(k, 0), t1 = ics.out_of_plane(k, 1),
                  t2 = ics.out_of_plane(k, 2), t3 = ics.out_of_plane(k, 3);
        const auto e = out_of_plane_entries(atom(X, t0), atom(X, t1), atom(X, t2), atom(X, t3));
        insert3(B, off_oop + k, t0, e.a);
        insert3(B, off_oop + k, t1, e.b);
        insert3(B, off_oop + k, t2, e.c);
        insert3(B, off_oop + k, t3, e.d);
    }

    // Dihedrals (t0, t1, t2, t3): chain t0-t1-t2-t3.  Python: A=t1, B=t0, C=t2, D=t3.
    for (Eigen::Index k = 0; k < ics.dihedrals.rows(); ++k) {
        const int t0 = ics.dihedrals(k, 0), t1 = ics.dihedrals(k, 1),
                  t2 = ics.dihedrals(k, 2), t3 = ics.dihedrals(k, 3);
        const auto e = torsion_entries(atom(X, t1), atom(X, t0), atom(X, t2), atom(X, t3));
        insert3(B, off_dih + k, t0, e.b);
        insert3(B, off_dih + k, t1, e.a);
        insert3(B, off_dih + k, t2, e.c);
        insert3(B, off_dih + k, t3, e.d);
    }

    B.makeCompressed();    
    return B;
}

// ------------------------------------------------------------------ sparsity
static Sparsity make_sparsity(Eigen::Index rows, Eigen::Index cols, Eigen::Index nnz) {
    Sparsity s;
    s.rows = rows;
    s.cols = cols;
    s.nnz = nnz;
    const double total = static_cast<double>(rows) * static_cast<double>(cols);
    s.density = total > 0 ? static_cast<double>(nnz) / total : 0.0;
    s.dense_bytes = static_cast<std::size_t>(rows * cols) * sizeof(double);
    s.sparse_bytes = static_cast<std::size_t>(nnz) * (sizeof(double) + sizeof(SparseBMatrix::StorageIndex)) +
                     static_cast<std::size_t>(rows + 1) * sizeof(SparseBMatrix::StorageIndex);
    return s;
}

Sparsity sparsity(const SparseBMatrix& B) {
    return make_sparsity(B.rows(), B.cols(), B.nonZeros());
}

Sparsity sparsity(const BMatrix& B, double tol) {
    const Eigen::Index nnz = (B.array().abs() > tol).count();
    return make_sparsity(B.rows(), B.cols(), nnz);
}

}  // namespace nomodeco
