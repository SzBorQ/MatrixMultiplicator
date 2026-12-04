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
// cuSPARSE baseline calls.
// Our layout (int32 indices, value_t values, zero-based indexing, columns sorted
// within rows) is exactly what cuSPARSE expects, so the descriptors point at the
// same device buffers — no data is copied.
// ============================================================================

struct CusparseSpmvTimes
{
    double setup_ms = 0.0; // descriptors + workspace buffer
    double spmv_ms = 0.0;  // cusparseSpMV only
};

// SpMV: y = A * x
void cusparse_spmv(cusparseHandle_t handle, const CsrMatrix &d_A, const value_t *d_x,
                   value_t *d_y, CusparseSpmvTimes *times = nullptr);

struct CusparseSpgemmTimes
{
    double setup_ms = 0.0;           // matrix and operation descriptors
    double work_estimation_ms = 0.0; // cusparseSpGEMM_workEstimation (+ buffer)
    double compute_ms = 0.0;         // cusparseSpGEMM_compute (+ buffer)
    double copy_ms = 0.0;            // allocate C + cusparseSpGEMM_copy

    double total_ms() const { return setup_ms + work_estimation_ms + compute_ms + copy_ms; }
};

// SpGEMM (CSR): C = A * B; the result is written directly into a CsrMatrix
CsrMatrix cusparse_spgemm(cusparseHandle_t handle, const CsrMatrix &d_A, const CsrMatrix &d_B,
                          CusparseSpgemmTimes *times = nullptr);
