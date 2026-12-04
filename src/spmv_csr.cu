#include "spmv.h"
#include "cuda_utils.h"

namespace
{
constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 256;
constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
}

// y = A * x, one warp per row.
// Lanes of a warp read adjacent elements of the row (values, col_ind), so memory access
// is coalesced; the 32 partial sums are reduced with warp shuffles in registers,
// without shared memory.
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

        // Lane `lane` sums row elements lane, lane + 32, lane + 64, ...
        // x is read via __ldg (read-only cache) — access to x is irregular.
        value_t sum = 0.0;
        for (int j = row_start + lane; j < row_end; j += WARP_SIZE)
            sum += A.values[j] * __ldg(&x[A.col_ind[j]]);

        // Tree reduction: after 5 steps (16, 8, 4, 2, 1) lane 0 holds the warp-wide sum.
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

    // One warp per row (the grid-stride loop also handles a smaller grid)
    const int grid_size = (d_A.num_rows() + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    spmv_csr_vector_kernel<<<grid_size, BLOCK_SIZE, 0, stream>>>(d_A.view(), d_x, d_y);
    CHECK_LAST_CUDA_ERROR();
}
