#include "spmv.h"
#include "cuda_utils.h"

namespace
{
    constexpr int WARP_SIZE = 32;
}
__global__ void spmv_csr_vector_kernel(CsrView A,
                                       const value_t *__restrict__ x,
                                       value_t *__restrict__ y)
{
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int num_warps = (gridDim.x * blockDim.x) / WARP_SIZE;

    for (int row = warp_id; row < A.num_rows; row += num_warps)
    {
        const int row_start = A.row_ptr[row];
        const int row_end = A.row_ptr[row + 1];

        value_t sum = 0.0;
        for (int j = row_start + lane; j < row_end; j += WARP_SIZE)
            sum += A.values[j] * __ldg(&x[A.col_ind[j]]);

#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);

        if (lane == 0)
            y[row] = sum;
    }
}

void spmv_csr(const CsrMatrix &d_A, const value_t *d_x, value_t *d_y, cudaStream_t stream)
{
    if (d_A.num_rows() == 0)
        return;

    const int block_size = 256;
    const int grid_size =
        (d_A.num_rows() * WARP_SIZE + block_size - 1) / block_size;

    spmv_csr_vector_kernel<<<grid_size, block_size, 0, stream>>>(
        d_A.view(), d_x, d_y);
    CHECK_LAST_CUDA_ERROR();
}
