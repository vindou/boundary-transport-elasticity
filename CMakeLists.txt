cmake_minimum_required(VERSION 3.24)

# The project configures with only a C++ toolchain. CUDA is opt-in: when a CUDA
# compiler is present it is enabled by default, but BTE_WITH_CUDA=OFF produces a
# fully functional CPU-only build (and test suite) with no NVIDIA toolkit.
project(boundary_transport_elasticity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  set(BTE_CUDA_DEFAULT ON)
else()
  set(BTE_CUDA_DEFAULT OFF)
endif()
option(BTE_WITH_CUDA "Build the CUDA backend for Boundary-Transport Elasticity" ${BTE_CUDA_DEFAULT})

if(BTE_WITH_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(BTE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA architectures")
  message(STATUS "Boundary-Transport Elasticity: CUDA backend ENABLED")
else()
  message(STATUS "Boundary-Transport Elasticity: CUDA backend DISABLED (CPU-only build)")
endif()

find_package(OpenMP QUIET)

enable_testing()

find_path(BTE_OCCT_INCLUDE_DIR TopoDS_Shape.hxx PATH_SUFFIXES opencascade)
find_library(BTE_OCCT_TKERNEL_LIBRARY TKernel)
find_library(BTE_OCCT_TKBREP_LIBRARY TKBRep)
find_library(BTE_OCCT_TKTOPOLOGY_LIBRARY TKTopAlgo)
find_library(BTE_OCCT_TKGEOMBASE_LIBRARY TKGeomBase)
find_library(BTE_OCCT_TKGEOMALG_LIBRARY TKGeomAlgo)
find_library(BTE_OCCT_TKG3D_LIBRARY TKG3d)
find_library(BTE_OCCT_TKPRIM_LIBRARY TKPrim)
find_library(BTE_OCCT_TKSTEP_LIBRARY TKSTEP)
find_library(BTE_OCCT_TKXSBASE_LIBRARY TKXSBase)
find_library(BTE_OCCT_TKIGES_LIBRARY TKIGES)
find_path(BTE_YAMLCPP_INCLUDE_DIR yaml-cpp/yaml.h)
find_library(BTE_YAMLCPP_LIBRARY yaml-cpp)

set(BTE_OCCT_FOUND OFF)
if(BTE_OCCT_INCLUDE_DIR AND EXISTS "${BTE_OCCT_INCLUDE_DIR}/opencascade/TopoDS_Shape.hxx")
  set(BTE_OCCT_INCLUDE_DIR "${BTE_OCCT_INCLUDE_DIR}/opencascade")
endif()
if(
  BTE_OCCT_INCLUDE_DIR
  AND BTE_OCCT_TKERNEL_LIBRARY
  AND BTE_OCCT_TKBREP_LIBRARY
  AND BTE_OCCT_TKTOPOLOGY_LIBRARY
  AND BTE_OCCT_TKGEOMBASE_LIBRARY
  AND BTE_OCCT_TKGEOMALG_LIBRARY
  AND BTE_OCCT_TKG3D_LIBRARY
  AND BTE_OCCT_TKPRIM_LIBRARY
)
  set(BTE_OCCT_FOUND ON)
endif()

# ---- Sources -------------------------------------------------------------
# Host C++ sources, always compiled. This includes the CPU reference drivers and
# backend dispatchers, so the library is fully functional without CUDA.
set(BTE_CPP_SOURCES
  boundary_transport_elasticity/boundary_transport_elasticity_solver.cpp
  boundary_transport_elasticity/cache/boundary_cache.cpp
  boundary_transport_elasticity/cache/cache_io.cpp
  boundary_transport_elasticity/geometry/bc_selectors.cpp
  boundary_transport_elasticity/geometry/analytic_surfaces.cpp
  boundary_transport_elasticity/geometry/boundary_sampler.cpp
  boundary_transport_elasticity/geometry/occ_brep_loader.cpp
  boundary_transport_elasticity/validation/benchmark_harness.cpp
  boundary_transport_elasticity/validation/reference_cases.cpp
  boundary_transport_elasticity/transport/stochastic_boundary_solver_cpu.cpp
  boundary_transport_elasticity/transport/boundary_path_tracer_cpu.cpp
  boundary_transport_elasticity/query/field_query_cpu.cpp
)

# CUDA drivers, compiled only when the CUDA backend is enabled.
set(BTE_CUDA_SOURCES
  boundary_transport_elasticity/query/field_query.cu
  boundary_transport_elasticity/transport/boundary_path_tracer.cu
  boundary_transport_elasticity/transport/stochastic_boundary_solver.cu
)

add_library(bte_kernels STATIC ${BTE_CPP_SOURCES})
if(BTE_WITH_CUDA)
  target_sources(bte_kernels PRIVATE ${BTE_CUDA_SOURCES})
  target_compile_definitions(bte_kernels PUBLIC BTE_WITH_CUDA=1)
  set_target_properties(bte_kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES ${BTE_CUDA_ARCHITECTURES})
endif()

target_include_directories(bte_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(bte_kernels PUBLIC cxx_std_17)

if(OpenMP_CXX_FOUND)
  target_link_libraries(bte_kernels PUBLIC OpenMP::OpenMP_CXX)
endif()

if(BTE_OCCT_FOUND)
  target_compile_definitions(bte_kernels PUBLIC BTE_WITH_OPENCASCADE=1)
  target_include_directories(bte_kernels PRIVATE ${BTE_OCCT_INCLUDE_DIR})
  target_link_libraries(bte_kernels PUBLIC
    ${BTE_OCCT_TKERNEL_LIBRARY}
    ${BTE_OCCT_TKBREP_LIBRARY}
    ${BTE_OCCT_TKTOPOLOGY_LIBRARY}
    ${BTE_OCCT_TKGEOMBASE_LIBRARY}
    ${BTE_OCCT_TKGEOMALG_LIBRARY}
    ${BTE_OCCT_TKG3D_LIBRARY}
    ${BTE_OCCT_TKPRIM_LIBRARY})
  if(BTE_OCCT_TKSTEP_LIBRARY)
    target_link_libraries(bte_kernels PUBLIC ${BTE_OCCT_TKSTEP_LIBRARY})
  endif()
  if(BTE_OCCT_TKXSBASE_LIBRARY)
    target_link_libraries(bte_kernels PUBLIC ${BTE_OCCT_TKXSBASE_LIBRARY})
  endif()
  if(BTE_OCCT_TKIGES_LIBRARY)
    target_link_libraries(bte_kernels PUBLIC ${BTE_OCCT_TKIGES_LIBRARY})
  endif()
endif()

if(BTE_YAMLCPP_INCLUDE_DIR)
  target_include_directories(bte_kernels PRIVATE ${BTE_YAMLCPP_INCLUDE_DIR})
endif()
if(BTE_YAMLCPP_LIBRARY)
  target_link_libraries(bte_kernels PUBLIC ${BTE_YAMLCPP_LIBRARY})
endif()

# ---- Tests ---------------------------------------------------------------
set(BTE_TEST_SOURCES
  tests/boundary_cache_tests.cpp
  tests/boundary_path_tracer_tests.cpp
  tests/field_query_tests.cpp
  tests/package_io_tests.cpp
  tests/stochastic_boundary_solver_tests.cpp
  tests/validation_benchmark_tests.cpp
  tests/kernel_tests.cpp
  tests/boundary_sampler_tests.cpp
  tests/invariant_tests.cpp
  tests/sampler_moment_tests.cpp
)
if(BTE_WITH_CUDA)
  list(APPEND BTE_TEST_SOURCES tests/kernel_cuda_tests.cu tests/backend_parity_tests.cpp)
endif()

add_executable(bte_kernel_tests ${BTE_TEST_SOURCES})
target_link_libraries(bte_kernel_tests PRIVATE bte_kernels)
if(BTE_WITH_CUDA)
  set_target_properties(bte_kernel_tests PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES ${BTE_CUDA_ARCHITECTURES})
endif()
add_test(NAME bte_kernel_tests COMMAND bte_kernel_tests)

# ---- CLI executables -----------------------------------------------------
foreach(cli bte_benchmark bte_solve bte_query bte_visualize)
  add_executable(${cli} cli/${cli}.cpp)
  target_link_libraries(${cli} PRIVATE bte_kernels)
  if(BTE_WITH_CUDA)
    set_target_properties(${cli} PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_ARCHITECTURES ${BTE_CUDA_ARCHITECTURES})
  endif()
endforeach()
