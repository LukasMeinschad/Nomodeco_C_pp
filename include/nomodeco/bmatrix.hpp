#pragma once
// B-matrix for Nomodeco: C++ port of bmatrix.py (same formulas).
#include <Eigen/Dense>
#include <vector>

namespace nomodeco {

// ---- Types (row-major = same memory layout as numpy) -------------------------
using Vec3    = Eigen::Vector3d;
using Coords  = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;               // (n_atoms, 3) in Angstrom
using BMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;  // (n_ic, 3*n_atoms)
using Idx2 = Eigen::Matrix<int, Eigen::Dynamic, 2, Eigen::RowMajor>;  // n rows with 2 atom indices
using Idx3 = Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>;  // n rows with 3 atom indices
using Idx4 = Eigen::Matrix<int, Eigen::Dynamic, 4, Eigen::RowMajor>;  // n rows with 4 atom indices

// ---- One internal coordinate set (= one entry of Nomodeco's ic_dict) ---------
// Atoms are given as 0-based indices, not names.
struct ICSet {
    Idx2 bonds;          // (i, j)
    Idx3 angles;         // (i, center, k)
    Idx3 linear_angles;  // (i, center, k); alternately first / second plane
    Idx4 out_of_plane;   // (center, wag, c, d)
    Idx4 dihedrals;      // (i, j, k, l), chain i-j-k-l

    // total number of internal coordinates = rows of B
    Eigen::Index size() const {
        return bonds.rows() + angles.rows() + linear_angles.rows()
             + out_of_plane.rows() + dihedrals.rows();
    }
};

// ---- B-matrix -------------------------------------------------------------------
// Row r = derivative of internal coordinate r with respect to all x, y, z.
// Row order: bonds, angles, linear angles, out-of-plane, dihedrals.
// Throws std::out_of_range for invalid atom indices.
BMatrix b_matrix(const Eigen::Ref<const Coords>& coords, const ICSet& ics);

// Many IC sets at once, parallelised over the sets with OpenMP.
std::vector<BMatrix> b_matrix_batch(const Eigen::Ref<const Coords>& coords,
                                    const std::vector<ICSet>& sets);

// ---- Building blocks: derivative vectors for each atom of one coordinate -----
// Atom names as in bmatrix.py: A = central atom.
struct AngleEntries   { Vec3 a, b, c; };     // angle C <- A -> B
struct TorsionEntries { Vec3 a, b, c, d; };  // torsion B - A - C - D
struct OOPEntries     { Vec3 a, b, c, d; };  // B (wag), C, D bonded to A

AngleEntries   angle_entries       (const Vec3& A, const Vec3& B, const Vec3& C);
AngleEntries   linear_angle_entries(const Vec3& A, const Vec3& B, const Vec3& C, bool second_plane);
TorsionEntries torsion_entries     (const Vec3& A, const Vec3& B, const Vec3& C, const Vec3& D);
OOPEntries     out_of_plane_entries(const Vec3& A, const Vec3& B, const Vec3& C, const Vec3& D);

}  // namespace nomodeco
