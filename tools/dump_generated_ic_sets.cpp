// Runs the C++ IC set generation on one .xyz file and writes
// a JSON file with the symbols, coordinates and primitive ICs


// usage: dump_generated_ic_sets <molecule.xyz> [-o <output.json>]
//        without -o the output is <molecule>.json in the current directory
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nomodeco/bmatrix.hpp"
#include "nomodeco/ic_generation.hpp"

namespace fs = std::filesystem;
using namespace nomodeco;

struct Molecule {
    std::string name; // file name without extension
    std::vector<std::string> symbols; // "H", "H1"
    Coords coords; // in angstrom
};

// Read in a standard .xyz file
// line 1 = atom count, line 2 = comment, then "symbol x y z" (separated by spaces)
Molecule read_xyz(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path.string());

    int n = 0;
    std::string line;
    std::getline(in, line);
    std::istringstream(line) >> n;
    if (n <= 0) throw std::runtime_error(path.string() + ": bad atom count");
    std::getline(in, line);  // comment line

    Molecule mol{path.stem().string(), {}, Coords(n, 3)};
    for (int i = 0; i < n; ++i) {
        if (!std::getline(in, line))
            throw std::runtime_error(path.string() + ": expected " + std::to_string(n) + " atoms");
        std::istringstream ls(line);
        std::string sym;
        double x, y, z;
        if (!(ls >> sym >> x >> y >> z))
            throw std::runtime_error(path.string() + ": cannot read atom line '" + line + "'");
        mol.symbols.push_back(sym);
        mol.coords.row(i) << x, y, z;
    }
    return mol;
}

// write an (n x w) index matrix as [[i, j], [k, l]] and so on
template <typename Idx>
void write_rows(std::ostream& out, const Idx& m) {
    out << "[";
    for (Eigen::Index r = 0; r < m.rows(); ++r) {
        out << (r ? ", [" : "[");
        for (Eigen::Index c = 0; c < m.cols(); ++c) out << (c ? ", " : "") << m(r, c);
        out << "]";
    }
    out << "]";
}

void write_json(const fs::path& path, const Molecule& mol, const ICSet& ics) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);  // exact round trip

    out << "{\n  \"name\": \"" << mol.name << "\",\n  \"symbols\": [";
    for (std::size_t i = 0; i < mol.symbols.size(); ++i)
        out << (i ? ", " : "") << '"' << mol.symbols[i] << '"';
    out << "],\n  \"coords\": [";
    for (Eigen::Index i = 0; i < mol.coords.rows(); ++i)
        out << (i ? ",\n             [" : "[") << mol.coords(i, 0) << ", "
            << mol.coords(i, 1) << ", " << mol.coords(i, 2) << "]";
    out << "],\n";

    out << "  \"bonds\": ";          write_rows(out, ics.bonds);         out << ",\n";
    out << "  \"angles\": ";         write_rows(out, ics.angles);        out << ",\n";
    out << "  \"linear_angles\": ";  write_rows(out, ics.linear_angles); out << ",\n";
    out << "  \"out_of_plane\": ";   write_rows(out, ics.out_of_plane);  out << ",\n";
    out << "  \"dihedrals\": ";      write_rows(out, ics.dihedrals);     out << "\n}\n";
}

int main(int argc, char** argv) {
    fs::path input;
    fs::path output;

    // read the arguments: one .xyz file, optionally "-o <file>"
    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        if (arg == "-o") {
            if (a + 1 >= argc) {
                std::cerr << "error: -o needs a file name\n";
                return 1;
            }
            output = argv[++a];          // take the next argument and skip it
        } else if (input.empty()) {
            input = arg;
        } else {
            std::cerr << "error: only one .xyz file allowed, got '" << arg << "'\n";
            return 1;
        }
    }

    if (input.empty() || input.extension() != ".xyz") {
        std::cerr << "usage: " << argv[0] << " <molecule.xyz> [-o <output.json>]\n";
        return 1;
    }
    if (output.empty()) output = input.stem().string() + ".json";   // h2o.xyz -> h2o.json

    try {
        const Molecule mol = read_xyz(input);
        const auto bonds = covalent_bonds(degree_of_covalence(mol.coords, mol.symbols));
        const ICSet ics = generate_ic_set(mol.coords, bonds);

        if (output.has_parent_path()) fs::create_directories(output.parent_path());
        write_json(output, mol, ics);

        std::cout << mol.name << ": " << ics.size() << " internal coordinates -> "
                  << output.string() << "\n";
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}