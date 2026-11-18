#include "conversions.h"
#include "cuda_utils.h"

// TODO: Zaimplementuj kernel tworzący histogram wierszy z formatu COO
__global__ void count_rows_coo_kernel(const index_t* __restrict__ row_ind, 
                                      index_t* __restrict__ row_counts, 
                                      int nnz) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < nnz) {
        // atomicAdd(&row_counts[row_ind[idx]], 1);
    }
}

CsrMatrix convert_coo_to_csr(const CooMatrix& d_coo, cudaStream_t stream) {
    CsrMatrix d_csr(d_coo.num_rows(), d_coo.num_cols(), d_coo.nnz(), MemorySpace::Device);

    // TODO: Zaimplementuj logikę konwersji COO -> CSR:
    // 1. Jeśli COO jest posortowane po wierszach:
    //    - cudaMemcpyAsync col_ind_ i values_
    //    - wyznacz row_ptr_
    // 2. Jeśli COO nie jest posortowane:
    //    - posortuj według (row, col) na GPU (np. thrust / cub)
    (void)stream;
    return d_csr;
}

CsrMatrix convert_csc_to_csr(const CscMatrix& d_csc, cudaStream_t stream) {
    CsrMatrix d_csr(d_csc.num_rows(), d_csc.num_cols(), d_csc.nnz(), MemorySpace::Device);

    // TODO: Zaimplementuj logikę konwersji CSC -> CSR (transpozycja formatu rzadkiego):
    // 1. Zbuduj histogram wierszy macierzy CSR.
    // 2. Prefix sum histogramu -> row_ptr_.
    // 3. Rozproszenie (scatter) elementów kolumnowych do wierszowych pozycji CSR.
    (void)stream;
    return d_csr;
}
