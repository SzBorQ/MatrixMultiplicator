#pragma once

#include "types.h"
#include "csr_matrix.h"
#include <cuda_runtime.h>

/**
 * @brief SpGEMM stage times [ms] (wall-clock, synchronized at each stage boundary).
 */
struct SpgemmTimes
{
    double setup_ms = 0.0;    // row analysis of C: hash table sizes
    double symbolic_ms = 0.0; // symbolic phase: nnz of every row of C
    double scan_ms = 0.0;     // prefix sum -> row_ptr and nnz(C)
    double alloc_ms = 0.0;    // allocation of the output matrix
    double numeric_ms = 0.0;  // numeric phase: col_ind and values + row sorting

    double total_ms() const
    {
        return setup_ms + symbolic_ms + scan_ms + alloc_ms + numeric_ms;
    }
};

/**
 * @brief SpGEMM for CSR matrices: C = A * B
 *        Requires column indices sorted ascending within the rows of B.
 *        If times != nullptr, the individual stages are timed.
 */
CsrMatrix spgemm_csr(const CsrMatrix& d_A, const CsrMatrix& d_B, cudaStream_t stream = 0,
                     SpgemmTimes* times = nullptr);
