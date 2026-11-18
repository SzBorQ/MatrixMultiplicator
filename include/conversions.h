#pragma once

#include "types.h"
#include "csr_matrix.h"
#include "coo_matrix.h"
#include "csc_matrix.h"
#include <cuda_runtime.h>

/**
 * @brief Konwertuje macierz w formacie COO na format CSR na GPU.
 */
CsrMatrix convert_coo_to_csr(const CooMatrix& d_coo, cudaStream_t stream = 0);

/**
 * @brief Konwertuje macierz w formacie CSC na format CSR na GPU.
 */
CsrMatrix convert_csc_to_csr(const CscMatrix& d_csc, cudaStream_t stream = 0);
