#pragma once

#include <cstdint>
#include <iostream>

// Konkretne typy indeksów i danych
using index_t = int;
using value_t = double;

// Przestrzeń adresowa, w której zaalokowane są dane macierzy
enum class MemorySpace
{
    Host,
    Device
};

// Formaty macierzy
enum class MatrixFormat
{
    CSR,
    COO,
    CSC
};

// ============================================================================
// Niemutowalne / lekkie widoki (Views) przekazywane bezpośrednio do kerneli CUDA
// Są to proste struktury POD (bez destruktorów), bezpieczne do kopiowania by-value.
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

struct CooView
{
    int num_rows = 0;
    int num_cols = 0;
    int nnz = 0;
    const index_t *row_ind = nullptr;
    const index_t *col_ind = nullptr;
    const value_t *values = nullptr;
};

struct CscView
{
    int num_rows = 0;
    int num_cols = 0;
    int nnz = 0;
    const index_t *col_ptr = nullptr;
    const index_t *row_ind = nullptr;
    const value_t *values = nullptr;
};
