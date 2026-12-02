#pragma once

#include "types.h"
#include "cuda_utils.h"
#include "csr_matrix.h"
#include <cusparse.h>

#define CHECK_CUSPARSE(call)                                                       \
    do                                                                             \
    {                                                                              \
        cusparseStatus_t cusparse_status_ = call;                                  \
        if (cusparse_status_ != CUSPARSE_STATUS_SUCCESS)                           \
        {                                                                          \
            std::cerr << "cuSPARSE Error at " << __FILE__ << ":" << __LINE__       \
                      << " code=" << cusparse_status_ << " ("                      \
                      << cusparseGetErrorString(cusparse_status_) << ")"           \
                      << std::endl;                                                \
            std::exit(EXIT_FAILURE);                                               \
        }                                                                          \
    } while (0)

// ============================================================================
// Porównawcze wywołania biblioteki cuSPARSE.
// Nasze struktury (indeksy int32, wartości value_t, indeksowanie od 0, kolumny
// posortowane w wierszach) mają dokładnie układ wymagany przez cuSPARSE, więc
// deskryptory wskazują na te same bufory urządzenia — bez kopiowania danych.
// ============================================================================

struct CusparseSpmvTimes
{
    double setup_ms = 0.0; // deskryptory + bufor roboczy
    double spmv_ms = 0.0;  // samo cusparseSpMV
};

// SpMV: y = A * x
void cusparse_spmv(cusparseHandle_t handle, const CsrMatrix &d_A, const value_t *d_x,
                   value_t *d_y, CusparseSpmvTimes *times = nullptr);

struct CusparseSpgemmTimes
{
    double setup_ms = 0.0;           // deskryptory macierzy i operacji
    double work_estimation_ms = 0.0; // cusparseSpGEMM_workEstimation (+ bufor)
    double compute_ms = 0.0;         // cusparseSpGEMM_compute (+ bufor)
    double copy_ms = 0.0;            // alokacja C + cusparseSpGEMM_copy

    double total_ms() const { return setup_ms + work_estimation_ms + compute_ms + copy_ms; }
};

// SpGEMM (CSR): C = A * B; wynik trafia bezpośrednio do CsrMatrix
CsrMatrix cusparse_spgemm(cusparseHandle_t handle, const CsrMatrix &d_A, const CsrMatrix &d_B,
                          CusparseSpgemmTimes *times = nullptr);
