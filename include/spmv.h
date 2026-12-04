#pragma once

#include "types.h"
#include "csr_matrix.h"
#include <cuda_runtime.h>

// ============================================================================
// SpMV: y = A * x
// Warp-per-row kernel for the CSR format.
// ============================================================================

void spmv_csr(const CsrMatrix& d_A, const value_t* d_x, value_t* d_y, cudaStream_t stream = 0);
