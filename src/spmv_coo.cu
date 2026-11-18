#include "spmv.h"
#include "cuda_utils.h"

__global__ void scale_y_kernel(int n, value_t *y, value_t beta)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n)
    {
        y[idx] = (beta != 0.0f) ? beta * y[idx] : 0.0f;
    }
}

__global__ void spmv_coo_atomic_kernel(CooView A,
                                       const value_t *__restrict__ x,
                                       value_t *__restrict__ y,
                                       value_t alpha)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < A.nnz)
    {
        index_t r = A.row_ind[idx];
        index_t c = A.col_ind[idx];
        value_t val = A.values[idx];
        value_t v = val * x[c] * alpha;
        atomicAdd(&y[r], v);
    }
}

void spmv_coo(const CooMatrix &d_A, const value_t *d_x, value_t *d_y,
              value_t alpha, value_t beta, cudaStream_t stream)
{
    if (d_A.nnz() == 0)
        return;

    if (beta != 1.0f)
    {
        int block_size = 256;
        int grid_size = (d_A.num_rows() + block_size - 1) / block_size;
        scale_y_kernel<<<grid_size, block_size, 0, stream>>>(d_A.num_rows(), d_y, beta);
    }

    int block_size = 256;
    int grid_size = (d_A.nnz() + block_size - 1) / block_size;

    spmv_coo_atomic_kernel<<<grid_size, block_size, 0, stream>>>(
        d_A.view(), d_x, d_y, alpha);
    CHECK_LAST_CUDA_ERROR();
}
