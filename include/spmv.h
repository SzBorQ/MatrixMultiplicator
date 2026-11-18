#pragma once

#include "types.h"
#include "csr_matrix.h"
#include "coo_matrix.h"
#include "csc_matrix.h"
#include <cuda_runtime.h>

// ============================================================================
// SpMV: y = alpha * A * x + beta * y
// Dedykowany osobny kernel dla każdego formatu: CSR, COO, CSC.
// ============================================================================

void spmv_csr(const CsrMatrix& d_A, const value_t* d_x, value_t* d_y, 
              value_t alpha = 1.0f, value_t beta = 0.0f, cudaStream_t stream = 0);

void spmv_coo(const CooMatrix& d_A, const value_t* d_x, value_t* d_y, 
              value_t alpha = 1.0f, value_t beta = 0.0f, cudaStream_t stream = 0);

void spmv_csc(const CscMatrix& d_A, const value_t* d_x, value_t* d_y, 
              value_t alpha = 1.0f, value_t beta = 0.0f, cudaStream_t stream = 0);
