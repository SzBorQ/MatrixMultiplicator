#pragma once

#include <cstdint>
#include <iostream>

// Index and value types
using index_t = int;
using value_t = double;

// Memory space in which matrix data is allocated
enum class MemorySpace
{
    Host,
    Device
};

// ============================================================================
// Lightweight read-only views passed directly to CUDA kernels.
// Plain POD structs (no destructors), safe to pass by value.
// ============================================================================

struct CsrView
{
    int num_rows = 0;
    int num_cols = 0;
    int nnz = 0;
    const index_t *row_ptr = nullptr;
    const index_t *col_ind = nullptr;
    const value_t *values = nullptr;
};
