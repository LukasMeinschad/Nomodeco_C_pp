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


// --- Covalent bonds
std::vector<Bond> covalent_bonds(const Eigen::MatrixXd& degofc, double threshold) {
    std::vector<Bond> bonds;
    for (int i = 0; i < degofc.rows(); ++i) {
        for (int j = i + 1; j < degofc.cols(); ++j) {
            if (degofc(i, j) > threshold) {
                bonds.emplace_back(i, j);
            }
        }
    }
    return bonds;
}

// --- Construct the Neighbour List
Neighbors neighbors(int n_atoms, const std::vector<Bond>& bonds) { 
    Neighbors nb(n_atoms); // initialize vector of vectors for neighbours
    for (const auto& [a,b] : bonds) {
        nb[a].push_back(b);
        nb[b].push_back(a);
    }
    return nb;
}

// Construction of the primitive ICs

template <int W>
static Eigen::Matrix<int, Eigen::Dynamic, W, Eigen::RowMajor> to_matrix(const std::vector<std::array<int, W>>& rows) {
    Eigen::Matrix<int, Eigen::Dynamic, W, Eigen::RowMajor> m(rows.size(), W);
    for (std::size_t r = 0; r < rows.size(); ++r) 
        for (int c = 0; c < W; ++c) m(r, c) = rows[r][c];
    return m;
}

static double angle_deg(const Coords& X, int a, int center, int b) {
    return bond_angle(X.row(a).transpose(), X.row(center).transpose(), X.row(b).transpose()) * RAD_TO_DEG;
}

AngleLists generate_angles(const Coords& X, const Neighbors& nb) {
    std::vector<std::array<int, 3>> angles, linear;
    for (int center = 0; center < static_cast<int>(nb.size()); ++center) {
        const auto& n = nb[center];
        for (std::size_t i = 0; i < n.size(); ++i)
            for (std::size_t j = i + 1; j < n.size(); ++j) {
                const double phi = angle_deg(X, n[i], center, n[j]);
                if (phi > 10.0 && phi < 169.0) {
                    angles.push_back({n[i], center, n[j]});
                } else if (phi >= 169.0) {   // twofold degenerate bend
                    linear.push_back({n[i], center, n[j]});
                    linear.push_back({n[i], center, n[j]});
                }
            }
    }
    return {to_matrix<3>(angles), to_matrix<3>(linear)};
}

Idx4 generate_dihedrals(const Coords& X, const Neighbors& nb) {
    // std::set keeps every chain once and sorted
    std::set<std::array<int, 4>> unique;
    for (int b = 0; b < static_cast<int>(nb.size()); ++b)
        for (int a : nb[b])
            for (int c : nb[b]) {
                if (a == c) continue;
                for (int d : nb[c]) {
                    if (d == b || d == a) continue;
                    const std::array<int, 4> fwd{a, b, c, d}, rev{d, c, b, a};
                    unique.insert(std::min(fwd, rev));   // a-b-c-d == d-c-b-a
                }
            }

    std::vector<std::array<int, 4>> kept;
    for (const auto& t : unique)
        if (std::abs(angle_deg(X, t[0], t[1], t[2])) > 15.0 &&
            std::abs(angle_deg(X, t[1], t[2], t[3])) > 15.0)
            kept.push_back(t);
    return to_matrix<4>(kept);
}


Idx4 generate_out_of_plane(const Neighbors& nb) {
    std::vector<std::array<int, 4>> oop;
    for (int center = 0; center < static_cast<int>(nb.size()); ++center) {
        const auto& n = nb[center];
        for (std::size_t i = 0; i < n.size(); ++i)
            for (std::size_t j = i + 1; j < n.size(); ++j)
                for (std::size_t k = j + 1; k < n.size(); ++k) {
                    oop.push_back({center, n[i], n[j], n[k]});
                    oop.push_back({center, n[j], n[i], n[k]});
                    oop.push_back({center, n[k], n[i], n[j]});
                }
    }
    return to_matrix<4>(oop);
}


ICSet generate_ic_set(const Coords& X, const std::vector<Bond>& bonds) {
    const int n = static_cast<int>(X.rows());
    for (const auto& [a, b] : bonds)
        if (a < 0 || b < 0 || a >= n || b >= n)
            throw std::out_of_range("atom index out of range in bonds");

    const Neighbors nb = neighbors(n, bonds);
    AngleLists al = generate_angles(X, nb);

    ICSet ics;
    ics.bonds.resize(bonds.size(), 2);
    for (std::size_t r = 0; r < bonds.size(); ++r) {
        ics.bonds(r, 0) = bonds[r].first;
        ics.bonds(r, 1) = bonds[r].second;
    }
    ics.angles = std::move(al.angles);
    ics.linear_angles = std::move(al.linear_angles);
    ics.out_of_plane = generate_out_of_plane(nb);
    ics.dihedrals = generate_dihedrals(X, nb);
    return ics;
}


} // namespace nomodeco