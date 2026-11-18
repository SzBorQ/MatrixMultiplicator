#include "spgemm.h"
#include "conversions.h"
#include "cuda_utils.h"
#include <cassert>

// Faza 1: Faza symboliczna (Symbolic Phase)
__global__ void spgemm_symbolic_kernel(CsrView A,
                                       CsrView B,
                                       index_t* __restrict__ C_row_counts) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < A.num_rows) {
        // TODO: Zaimplementuj wyznaczenie unikalnych kolumn wiersza C[row]
    }
}

// Faza 2: Faza numeryczna (Numeric Phase)
__global__ void spgemm_numeric_kernel(CsrView A,
                                      CsrView B,
                                      const index_t* __restrict__ C_row_ptr,
                                      index_t* __restrict__ C_col_ind,
                                      value_t* __restrict__ C_values) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < A.num_rows) {
        // TODO: Zaimplementuj wyliczenie iloczynów dla wiersza C[row]
    }
}

CsrMatrix spgemm_csr(const CsrMatrix& d_A, const CsrMatrix& d_B, cudaStream_t stream) {
    assert(d_A.num_cols() == d_B.num_rows() && "Niezgodne wymiary macierzy do mnożenia!");

    int m = d_A.num_rows();
    int n = d_B.num_cols();
    (void)m; (void)n; (void)stream;

    // TODO: Zaimplementuj dwufazowy pipeline SpGEMM:
    // 1. Faza symboliczna: wyznacz C_row_counts
    // 2. Prefix-sum: wyznacz row_ptr oraz całkowite C_nnz
    // 3. Alokacja macierzy wynikowej: CsrMatrix d_C(m, n, C_nnz, MemorySpace::Device);
    // 4. Faza numeryczna: wypełnij d_C.col_ind() oraz d_C.values()

    CsrMatrix d_C;
    return d_C;
}

// Wrappery konwertujące wejścia do CSR
CsrMatrix spgemm_coo(const CooMatrix& d_A, const CooMatrix& d_B, cudaStream_t stream) {
    CsrMatrix d_A_csr = convert_coo_to_csr(d_A, stream);
    CsrMatrix d_B_csr = convert_coo_to_csr(d_B, stream);

    return spgemm_csr(d_A_csr, d_B_csr, stream);
}

CsrMatrix spgemm_csc(const CscMatrix& d_A, const CscMatrix& d_B, cudaStream_t stream) {
    CsrMatrix d_A_csr = convert_csc_to_csr(d_A, stream);
    CsrMatrix d_B_csr = convert_csc_to_csr(d_B, stream);

    return spgemm_csr(d_A_csr, d_B_csr, stream);
}
