#include "spmv.h"
#include "cuda_utils.h"

__global__ void scale_y_csc_kernel(int n, value_t *y, value_t beta)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n)
    {
        y[idx] = (beta != 0.0f) ? beta * y[idx] : 0.0f;
    }
}

__global__ void spmv_csc_column_kernel(CscView A,
                                       const value_t *__restrict__ x,
                                       value_t *__restrict__ y,
                                       value_t alpha)
{
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col < A.num_cols)
    {

        value_t x_val = x[col] * alpha;
        int col_start = A.col_ptr[col];
        int col_end = A.col_ptr[col + 1];
        for (int i = col_start; i < col_end; ++i)
        {
            index_t row = A.row_ind[i];
            atomicAdd(&y[row], A.values[i] * x_val);
        }
    }
}

void spmv_csc(const CscMatrix &d_A, const value_t *d_x, value_t *d_y,
              value_t alpha, value_t beta, cudaStream_t stream)
{
    if (d_A.num_cols() == 0)
        return;

    if (beta != 1.0f)
    {
        int block_size = 256;
        int grid_size = (d_A.num_rows() + block_size - 1) / block_size;
        scale_y_csc_kernel<<<grid_size, block_size, 0, stream>>>(d_A.num_rows(), d_y, beta);
    }

    int block_size = 256;
    int grid_size = (d_A.num_cols() + block_size - 1) / block_size;

    spmv_csc_column_kernel<<<grid_size, block_size, 0, stream>>>(
        d_A.view(), d_x, d_y, alpha);
    CHECK_LAST_CUDA_ERROR();
}
