cmake_minimum_required(VERSION 3.24)
project(dmrg_mps LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

include(FetchContent)

set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 3.4.0
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(eigen)

FetchContent_Declare(
  spectra
  GIT_REPOSITORY https://github.com/yixuan/spectra.git
  GIT_TAG v1.0.1
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(spectra)

add_library(dmrg_core
  src/environment/environment.cpp
  src/mps/mps.cpp
  src/mpo/mpo.cpp
  src/solver/effective_hamiltonian.cpp
  src/solver/dmrg.cpp
  src/dynamics/complex_mps.cpp
  src/dynamics/tebd.cpp
)

target_include_directories(dmrg_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(dmrg_core PUBLIC Eigen3::Eigen Spectra)

target_compile_options(dmrg_core PUBLIC -Wall -Wextra -Wpedantic)

# Defined PUBLIC (not just for effective_hamiltonian.cpp) so every translation
# unit that includes <unsupported/Eigen/CXX11/Tensor> sees the same macro
# state -- mixing threaded/non-threaded Tensor instantiations across TUs is
# an ODR hazard.
target_compile_definitions(dmrg_core PUBLIC EIGEN_USE_THREADS)

add_executable(dmrg_ising apps/main.cpp)
target_link_libraries(dmrg_ising PRIVATE dmrg_core)

add_executable(dmrg_entanglement_scaling apps/entanglement_scaling.cpp)
target_link_libraries(dmrg_entanglement_scaling PRIVATE dmrg_core)

add_executable(dmrg_benchmark apps/benchmark.cpp)
target_link_libraries(dmrg_benchmark PRIVATE dmrg_core)

add_executable(dmrg_models apps/models.cpp)
target_link_libraries(dmrg_models PRIVATE dmrg_core)

add_executable(dmrg_dynamics apps/dynamics.cpp)
target_link_libraries(dmrg_dynamics PRIVATE dmrg_core)

enable_testing()
add_subdirectory(tests)
