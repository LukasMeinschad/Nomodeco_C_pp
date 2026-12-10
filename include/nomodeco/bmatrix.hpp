#pragma once
// Wilson B-Matrix port in C++
//
// Is a matrix of (n_internals x 3*n_atoms)
// Row i holds the derivative of the internal coordinate i with respect to all cartesian coordinates
// Row order: bonds, angles, linear angles, out-of-plane angles, dihedrals
//
// Internal coordinatesd are passed as ATOM INDICES (0-based) and not as atom names
// The conversion of name --> index is done in python

#include <Eigen/Dense>
#include <vector>

// Namespace 
namespace nomodeco {
    using Vec3 = Eigen::Vector3d;

    // Row-Major
    using Coords = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
    using BMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using Idx2 = Eigen::Matrix<int, Eigen::Dynamic, 2, Eigen::RowMajor>;
    using Idx3 = Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>;
    using Idx4 = Eigen::Matrix<int, Eigen::Dynamic, 4, Eigen::RowMajor>;

    // One complete internal coordinate set, one entry of ic_dict in nomodeco
    struct ICSet {
        Idx2 bonds; // (i,j)
        Idx3 angles; // (i, center, k)
        Idx3 linear_angles; // (i, center, k) 
        Idx4 out_of_plane; // (central, wag, c ,d)
        Idx4 dihedrals; // (i, j, k, l)

        // Total number of internal coordinates in this set
        Eigen::Index size() const {
            return bonds.rows() + angles.rows() + linear_angles.rows() + out_of_plane.rows() + dihedrals.rows();
        }
    };

// ---------------- B-Matrix ------------------------------
// Row r = derivative of internal coordinate r with respect to all cartesian coordinates
// Row order: bonds, angles, linear angles, out-of-plane angles, dihedrals
// Throws a std::out_of_range for invalid atom indices
BMatrix b_matrix(const Eigen::Ref<const Coords>& coords, const ICSet& ics);

// Parallelization over the Sets --> store B-Matrix in vector
std::vector<BMatrix> b_matrix_batch(const Eigen::Ref<const Coords>& coords,
                                    const std::vector<ICSet>& sets);
// Entries for each atom type
struct AngleEntries { Vec3 a, b, c; };
struct TorsionEntries { Vec3 a, b, c, d; };
struct OOPEntries { Vec3 a, b, c, d; };

AngleEntries   angle_entries       (const Vec3& A, const Vec3& B, const Vec3& C);
AngleEntries   linear_angle_entries(const Vec3& A, const Vec3& B, const Vec3& C, bool second_plane);
TorsionEntries torsion_entries     (const Vec3& A, const Vec3& B, const Vec3& C, const Vec3& D);
OOPEntries     out_of_plane_entries(const Vec3& A, const Vec3& B, const Vec3& C, const Vec3& D);

} // namespace nomodeco

