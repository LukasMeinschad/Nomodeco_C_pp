// Primitive Internal Coordinate Generation

#include "nomodeco/ic_generation.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include "nomodeco/internal_coords.hpp"   // bond_angle

namespace nomodeco {
    
    const double RAD_TO_DEG = 180.0 / std::acos(-1.0);  // M_PI is not standard C++

// --- Define the Elements

std::string element_of(std::string_view symbol) {
    // use string view here to avoid copying the string
    std::string e;
    for (char c : symbol) {
        if (!std::isdigit(static_cast<unsigned char>(c))) e += c;
    }
    return e;
}

double covalent_radius(std::string_view symbol) {
    // Pyykko covalent radii in Angstrom
        static const std::unordered_map<std::string, double> radius = {
        {"H", 0.32}, {"D", 0.25}, {"He", 0.46},
        {"Li", 1.33}, {"Be", 1.02}, {"B", 0.85}, {"C", 0.75}, {"N", 0.71},
        {"O", 0.63}, {"F", 0.64}, {"Ne", 0.67},
        {"Na", 1.55}, {"Mg", 1.39}, {"Al", 1.26}, {"Si", 1.16}, {"P", 1.11},
        {"S", 1.03}, {"Cl", 0.99}, {"Ar", 0.96},
        {"K", 1.96}, {"Ca", 1.71}, {"Sc", 1.48}, {"Ti", 1.36}, {"V", 1.34},
        {"Cr", 1.22}, {"Mn", 1.19}, {"Fe", 1.16}, {"Co", 1.11}, {"Ni", 1.10},
        {"Cu", 1.12}, {"Zn", 1.18}, {"Ga", 1.24}, {"Ge", 1.21}, {"As", 1.21},
        {"Se", 1.16}, {"Br", 1.14}, {"Kr", 1.17},
        {"I", 1.33}, {"Xe", 1.31},
    };
    const auto it = radius.find(element_of(symbol));
    if (it == radius.end())
        throw std::invalid_argument("no covalent radius for element " + std::string(symbol));
    return it->second;
}

// --- Connectivity
Eigen::MatrixXd degree_of_covalence(const Coords& X, const std::vector<std::string>& symbols) {
    const Eigen::Index n = X.rows();
    if (static_cast<Eigen::Index>(symbols.size()) != n) 
        throw std::invalid_argument("number of symbols != number of atoms");
    
    std::vector<double> R(n); // define vector for covalent radii
    for (Eigen::Index i = 0; i < n; ++i) R[i] = covalent_radius(symbols[i]);

    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(n, n); // degree of covalence matrix

    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = i + 1; j < n; ++j) {
            const double r = (X.row(i) - X.row(j)).norm(); // distance between atoms i and j
            D(i, j) = D(j, i) = std::exp(-(r / (R[i] + R[j]) - 1.0)); // degree of covalence
        }
    }
    return D;
}




}