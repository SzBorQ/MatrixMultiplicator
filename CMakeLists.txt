cmake_minimum_required(VERSION 3.18)

# Przed project(): później CMake wpisuje już domyślną (starą) architekturę kompilatora.
# T4 = 75; wymagane co najmniej 60 (atomicAdd dla double).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86)
endif()

project(MatrixMultiplicator LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Bez optymalizacji kod CPU (wersja porównawcza) byłby nieuczciwie wolny
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Typ kompilacji" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

# Wspólna biblioteka: macierz CSR, SpMV, SpGEMM, generator, wersje CPU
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

# Program: obliczenie wybrane flagami, porównanie CPU / własne kernele GPU / cuSPARSE
add_executable(matrix_mult main.cu src/cusparse_wrappers.cu)
target_link_libraries(matrix_mult PRIVATE sparse_core CUDA::cusparse)
