#pragma once

#include "types.h"
#include "csr_matrix.h"

// ============================================================================
// Sequential (single-threaded) CPU implementations — a baseline for the GPU
// versions and the reference result for correctness checks.
// All matrices and vectors must reside in Host memory.
// ============================================================================

// SpMV: y = A * x
void spmv_csr_cpu(const CsrMatrix &A, const value_t *x, value_t *y);

// SpGEMM: C = A * B (Gustavson's algorithm with a dense accumulator, sorted columns)
CsrMatrix spgemm_csr_cpu(const CsrMatrix &A, const CsrMatrix &B);
