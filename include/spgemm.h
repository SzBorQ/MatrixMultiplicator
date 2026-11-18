#pragma once

#include "types.h"
#include "csr_matrix.h"
#include "coo_matrix.h"
#include "csc_matrix.h"
#include <cuda_runtime.h>

/**
 * @brief Główna funkcja SpGEMM dla formatu CSR: C = A * B
 */
CsrMatrix spgemm_csr(const CsrMatrix& d_A, const CsrMatrix& d_B, cudaStream_t stream = 0);

/**
 * @brief Mnożenie COO x COO -> CSR (konwertuje wejścia do CSR, wykonuje spgemm_csr)
 */
CsrMatrix spgemm_coo(const CooMatrix& d_A, const CooMatrix& d_B, cudaStream_t stream = 0);

/**
 * @brief Mnożenie CSC x CSC -> CSR (konwertuje wejścia do CSR, wykonuje spgemm_csr)
 */
CsrMatrix spgemm_csc(const CscMatrix& d_A, const CscMatrix& d_B, cudaStream_t stream = 0);
