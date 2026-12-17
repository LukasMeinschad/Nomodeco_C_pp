#pragma once
// Generation of primitive internal coordinates (basically a port of the methods of
// the original nomodeco_classes.py; no symmetry and no topology here)

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "nomodeco/bmatrix.hpp"   // Coords, ICSet

namespace nomodeco {
    
    using Bond = std::pair<int, int>; // short alias for a bond (i,j)
    using Neighbors = std::vector<std::vector<int>>; // list of neighbours for each atom

// ------ definition of elements
std::string element_of(std::string_view symbol);

// Pyykko covalent radius in Angstrom
// throws an std::invalid_argument if the element is not known
double covalent_radius(std::string_view symbol);

// ------ connectivity
// (n x n) symmetric matrix, diagonal is 0; off diagonal matrix
// is the degree of covalence: exp(-(r_ij / (R_i + R_j) - 1))
Eigen::MatrixXd degree_of_covalence(const Coords& coords, const std::vector<std::string>& symbols);

// all pairs i < j with degofc(i, j) > threshold ordered by (i, j)
std::vector<Bond> covalent_bonds(const Eigen::MatrixXd& degofc, double threshold = 0.75);

// neighbors [i] in the order the bonds are given
Neighbors neighbors(int n_atoms, const std::vector<Bond>& bonds);

// ------ definition of the primitive ICs

struct AngleLists {
    Idx3 angles; // (i, center, k); with 10 deg < angle < 169 deg to avoid linear angles
    Idx3 linear_angles; // (i, center, k); angle >= 169 deg, everyone twice
};
AngleLists generate_angles(const Coords& X, const Neighbors& nb);

// chains (a,b,c,d) each one
// keep only if both angles a-b-c and b-c-d are > 15 deg
Idx4 generate_dihedrals(const Coords& X, const Neighbors& nb);


// (center, wag, c, d): 3 per neighbor triple of every atom
Idx4 generate_out_of_plane(const Neighbors& nb);

// build the IC set
ICSet generate_ic_set(const Coords& X, const std::vector<Bond>& bonds);

} // namespace nomodeco