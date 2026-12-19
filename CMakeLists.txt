cmake_minimum_required(VERSION 3.18.4)
project(Nomodeco_cpp LANGUAGES CXX)

# std::clamp (used in geometry.hpp) needs C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------- Dependencies ----------
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# ---------- Header-only part (geometry.hpp, bmatrix.hpp declarations) ----------
# INTERFACE = nothing is compiled here; anything linking this target
# gets the include path and Eigen automatically.
add_library(nomodeco_headers INTERFACE)
target_include_directories(nomodeco_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nomodeco_headers INTERFACE Eigen3::Eigen)

# ---------- Main executable ----------
add_executable(nomodeco main.cpp)
target_link_libraries(nomodeco PRIVATE nomodeco_headers)

# TODO: once src/bmatrix.cpp compiles, add it as a library:
add_library(nomodeco_core src/bmatrix.cpp src/bmatrix_fd.cpp src/bmatrix_sparse.cpp src/ic_generation.cpp)
target_link_libraries(nomodeco_core PUBLIC nomodeco_headers)

# ---------- Tools ----------
# dump_generated_ic_sets <molecule.xyz> [-o <output.json>]: IC set of a molecule as JSON
add_executable(dump_generated_ic_sets tools/dump_generated_ic_sets.cpp)
target_link_libraries(dump_generated_ic_sets PRIVATE nomodeco_core)


# ---------- Tests (GoogleTest) ----------
include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(test_geometry tests/cpp/test_geometry.cpp)
target_link_libraries(test_geometry PRIVATE nomodeco_headers GTest::gtest_main)
add_executable(test_bmatrix tests/cpp/test_bmatrix.cpp)
target_link_libraries(test_bmatrix PRIVATE nomodeco_core GTest::gtest_main)
add_executable(test_internal_coords tests/cpp/test_internal_coords.cpp)
target_link_libraries(test_internal_coords PRIVATE nomodeco_core GTest::gtest_main)
add_executable(test_finite_difference tests/cpp/test_finite_difference.cpp)
target_link_libraries(test_finite_difference PRIVATE nomodeco_core GTest::gtest_main)
add_executable(test_bmatrix_fd tests/cpp/test_bmatrix_fd.cpp)
target_link_libraries(test_bmatrix_fd PRIVATE nomodeco_core GTest::gtest_main)
add_executable(test_ic_generation tests/cpp/test_ic_generation.cpp)
target_link_libraries(test_ic_generation PRIVATE nomodeco_core GTest::gtest_main)
add_executable(test_bmatrix_sparse tests/cpp/test_bmatrix_sparse.cpp)
target_link_libraries(test_bmatrix_sparse PRIVATE nomodeco_core GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(test_geometry)
gtest_discover_tests(test_bmatrix)
gtest_discover_tests(test_internal_coords)
gtest_discover_tests(test_finite_difference)
gtest_discover_tests(test_bmatrix_fd)
gtest_discover_tests(test_ic_generation)
gtest_discover_tests(test_bmatrix_sparse)