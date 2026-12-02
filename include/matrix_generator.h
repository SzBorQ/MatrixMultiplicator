#pragma once

#include "types.h"
#include "csr_matrix.h"
#include <cstdint>

// ============================================================================
// Generatory macierzy rzadkich testowych (wynik: CsrMatrix w pamięci Host).
// Na GPU: generate_...(...).to(MemorySpace::Device).
// W każdym wierszu kolumny są posortowane rosnąco, bez duplikatów.
// ============================================================================

struct GeneratorOptions
{
    uint64_t seed = 42;
    value_t min_value = -1.0;
    value_t max_value = 1.0;
};

/**
 * @brief Losowa rzadkość: każdy element (i, j) jest niezerowy niezależnie
 *        z prawdopodobieństwem density (oczekiwane nnz = rows * cols * density).
 */
CsrMatrix generate_random_sparse(int rows, int cols, double density,
                                 const GeneratorOptions &opts = {});

/**
 * @brief Macierz wstęgowa z dolną szerokością pasma lower_bw i górną upper_bw:
 *        a_ij = 0 dla j < i - lower_bw lub j > i + upper_bw.
 *        band_density = 1.0 → całe pasmo wypełnione; < 1.0 → każdy element
 *        pasma niezerowy z tym prawdopodobieństwem.
 *        lower_bw = upper_bw = 0 → diagonalna, 1 i 1 → trójdiagonalna.
 */
CsrMatrix generate_banded(int rows, int cols, int lower_bw, int upper_bw,
                          double band_density = 1.0,
                          const GeneratorOptions &opts = {});

/**
 * @brief Symetryczne pasmo: |i - j| <= bandwidth.
 */
CsrMatrix generate_banded(int rows, int cols, int bandwidth,
                          double band_density = 1.0,
                          const GeneratorOptions &opts = {});
