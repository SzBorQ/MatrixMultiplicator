#include "spmv.h"
#include "cuda_utils.h"

__global__ void spmv_csr_scalar_kernel(CsrView A,
                                       const value_t *__restrict__ x,
                                       value_t *__restrict__ y,
                                       value_t alpha,
                                       value_t beta)
{
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < A.num_rows)
    {
        int row_start = A.row_ptr[row];
        int row_end = A.row_ptr[row + 1];
        value_t sum = 0.0f;
        for (int i = row_start; i < row_end; ++i)
        {
            sum += A.values[i] * x[A.col_ind[i]];
        }
        y[row] = alpha * sum + (beta != 0.0f ? beta * y[row] : 0.0f);
    }
}

void spmv_csr(const CsrMatrix &d_A, const value_t *d_x, value_t *d_y,
              value_t alpha, value_t beta, cudaStream_t stream)
{
    if (d_A.num_rows() == 0)
        return;

    const int block_size = 256;
    const int grid_size = (d_A.num_rows() + block_size - 1) / block_size;

    spmv_csr_scalar_kernel<<<grid_size, block_size, 0, stream>>>(
        d_A.view(), d_x, d_y, alpha, beta);
    CHECK_LAST_CUDA_ERROR();
}
