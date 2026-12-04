cmake_minimum_required(VERSION 3.18)

# Must be set before project(), otherwise CMake picks the compiler's (old) default architecture.
# T4 = 75; at least 60 is required (atomicAdd on double).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86)
endif()

project(MatrixMultiplicator LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Without optimizations the CPU baseline would be unfairly slow
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

# Core library: CSR matrix, SpMV, SpGEMM, generators, CPU reference
add_library(sparse_core STATIC
    src/csr_matrix.cu
    src/spmv_csr.cu
    src/spgemm.cu
    src/matrix_generator.cu
    src/cpu_reference.cu
    src/matrix_io.cu
)
target_include_directories(sparse_core PUBLIC include)
target_compile_options(sparse_core PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:
    -lineinfo
    --expt-relaxed-constexpr
>)

# Benchmark CLI: CPU vs. custom GPU kernels vs. cuSPARSE
add_executable(matrix_mult main.cu src/cusparse_wrappers.cu)
target_link_libraries(matrix_mult PRIVATE sparse_core CUDA::cusparse)
