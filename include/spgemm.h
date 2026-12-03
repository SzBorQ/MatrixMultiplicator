#pragma once

#include "types.h"
#include "csr_matrix.h"
#include <cuda_runtime.h>

/**
 * @brief Czasy etapów SpGEMM [ms] (czas ścienny, synchronizacja na granicy etapu).
 */
struct SpgemmTimes
{
    double setup_ms = 0.0;    // analiza wierszy C: rozmiary tablic haszujących
    double symbolic_ms = 0.0; // faza symboliczna: nnz każdego wiersza C
    double scan_ms = 0.0;     // prefix-sum → row_ptr oraz nnz(C)
    double alloc_ms = 0.0;    // alokacja macierzy wynikowej
    double numeric_ms = 0.0;  // faza numeryczna: col_ind i values + sortowanie wierszy

    double total_ms() const
    {
        return setup_ms + symbolic_ms + scan_ms + alloc_ms + numeric_ms;
    }
};

/**
 * @brief Główna funkcja SpGEMM dla formatu CSR: C = A * B
 *        Wymaga posortowanych rosnąco indeksów kolumn w wierszach B.
 *        Jeśli times != nullptr, mierzy czasy poszczególnych etapów.
 */
CsrMatrix spgemm_csr(const CsrMatrix& d_A, const CsrMatrix& d_B, cudaStream_t stream = 0,
                     SpgemmTimes* times = nullptr);
