// Python bindings: exposes the C++ kernels as module `nomodeco_cpp`.
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "nomodeco/bmatrix.hpp"

#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using namespace nomodeco;

static ICSet make_set(const Idx2& bonds, const Idx3& angles, const Idx3& linear_angles,
                      const Idx4& out_of_plane, const Idx4& dihedrals) {
    return ICSet{bonds, angles, linear_angles, out_of_plane, dihedrals};
}

PYBIND11_MODULE(nomodeco_cpp, m) {
    m.doc() = "C++ kernels for Nomodeco (Wilson B-matrix, ...)";

    py::enum_<Convention>(m, "Convention")
        .value("python", Convention::Python, "identical to bmatrix.py")
        .value("wilson", Convention::Wilson, "torsion/out-of-plane bugs of bmatrix.py fixed");

    py::class_<ICSet>(m, "ICSet")
        .def(py::init(&make_set), py::arg("bonds"), py::arg("angles"),
             py::arg("linear_angles"), py::arg("out_of_plane"), py::arg("dihedrals"))
        .def_readwrite("bonds", &ICSet::bonds)
        .def_readwrite("angles", &ICSet::angles)
        .def_readwrite("linear_angles", &ICSet::linear_angles)
        .def_readwrite("out_of_plane", &ICSet::out_of_plane)
        .def_readwrite("dihedrals", &ICSet::dihedrals)
        .def("__len__", [](const ICSet& s) { return s.size(); });

    m.def(
        "b_matrix",
        [](const Eigen::Ref<const Coords>& coords, const Idx2& bonds, const Idx3& angles,
           const Idx3& linear_angles, const Idx4& out_of_plane, const Idx4& dihedrals,
           Convention conv) {
            return b_matrix(coords, make_set(bonds, angles, linear_angles, out_of_plane, dihedrals),
                            conv);
        },
        py::arg("coords"), py::arg("bonds"), py::arg("angles"), py::arg("linear_angles"),
        py::arg("out_of_plane"), py::arg("dihedrals"),
        py::arg("convention") = Convention::Python,
        "Wilson B-matrix for one IC set. coords: (n_atoms, 3) float64; "
        "IC arrays: integer atom indices with shape (n, 2/3/3/4/4).");

    m.def("b_matrix_set", &b_matrix, py::arg("coords"), py::arg("ic_set"),
          py::arg("convention") = Convention::Python);

    // Release the GIL so the OpenMP threads run without Python involvement.
    m.def("b_matrix_batch", &b_matrix_batch, py::arg("coords"), py::arg("ic_sets"),
          py::arg("convention") = Convention::Python,
          py::call_guard<py::gil_scoped_release>(),
          "B-matrices for a list of ICSet objects, parallelised over sets with OpenMP.");

    // Benchmark helper: times ONLY the C++ batch (no Python <-> C++ conversion).
    // Returns seconds for computing `n_sets` B-matrices of `ic_set`.
    m.def(
        "time_b_matrix_batch",
        [](const Coords& coords, const ICSet& ic_set, int n_sets, Convention conv) {
            std::vector<ICSet> sets(n_sets, ic_set);
            py::gil_scoped_release release;
            const auto t0 = std::chrono::steady_clock::now();
            auto out = b_matrix_batch(coords, sets, conv);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double>(t1 - t0).count();
        },
        py::arg("coords"), py::arg("ic_set"), py::arg("n_sets"),
        py::arg("convention") = Convention::Python);

    m.def("max_threads", []() {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    });
    m.def("set_num_threads", [](int n) {
#ifdef _OPENMP
        omp_set_num_threads(n);
#else
        (void)n;
#endif
    });
}
