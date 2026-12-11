cmake_minimum_required(VERSION 3.18)
project(nomodeco_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- dependencies ----------------------------------------------------------
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenMP)

# pybind11: use the pip/conda-installed package if no system one is found
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
find_package(pybind11 CONFIG REQUIRED)

# ---- core library (pure C++, no Python) -------------------------------------
add_library(nomodeco_core STATIC src/bmatrix.cpp)
target_include_directories(nomodeco_core PUBLIC include)
target_link_libraries(nomodeco_core PUBLIC Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(nomodeco_core PUBLIC OpenMP::OpenMP_CXX)
endif()
target_compile_options(nomodeco_core PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)

# -march=native enables AVX etc. IMPORTANT: it must be PUBLIC so that every
# translation unit using Eigen (core lib AND bindings) gets the same flags.
# Mixed flags change Eigen's memory alignment -> heap corruption ("double free").
option(NOMODECO_NATIVE "Compile with -march=native" ON)
if(NOMODECO_NATIVE)
  target_compile_options(nomodeco_core PUBLIC -march=native)
endif()

# ---- Python module ------------------------------------------------------------
pybind11_add_module(nomodeco_cpp python/bindings.cpp)
target_link_libraries(nomodeco_cpp PRIVATE nomodeco_core)

# ---- C++ unit tests (GoogleTest, downloaded automatically) ----------------------
option(NOMODECO_BUILD_TESTS "Build C++ unit tests" ON)
if(NOMODECO_BUILD_TESTS)
  # Use an installed GoogleTest (apt: libgtest-dev, conda: gtest) or download it
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG        v1.15.2
      GIT_SHALLOW    TRUE)
    FetchContent_MakeAvailable(googletest)
  endif()

  enable_testing()
  include(GoogleTest)
  # one executable per test file
  foreach(name test_geometry test_bmatrix)
    add_executable(${name} tests/cpp/${name}.cpp)
    target_link_libraries(${name} PRIVATE nomodeco_core GTest::gtest_main)
    gtest_discover_tests(${name})
  endforeach()
endif()
