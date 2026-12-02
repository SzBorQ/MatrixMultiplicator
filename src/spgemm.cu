#include "spgemm.h"
#include "cuda_utils.h"
#include "device_hash_set.h"
#include "device_row_sort.h"
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <vector>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

namespace
{
constexpr int BLOCK_SIZE = 256;

// Limit pamięci na tablice haszujące przetwarzane naraz; przy większym zapotrzebowaniu
// wiersze są przetwarzane w kolejnych paczkach.
constexpr long long WORKSPACE_BUDGET_BYTES = 1LL << 30;

int grid_for(int n)
{
    return (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

// Pojemność tablicy dla oczekiwanej liczby kluczy: potęga 2, wypełnienie ≤ 0.5.
__host__ __device__ inline long long hash_capacity(long long keys)
{
    if (keys <= 0)
        return 0;
    long long c = 2;
    while (c < 2 * keys)
        c <<= 1;
    return c;
}

// Rozmieszczenie tablic haszujących wierszy w jednym buforze roboczym
// i podział wierszy na paczki mieszczące się w WORKSPACE_BUDGET_BYTES.
class WorkspacePlan
{
public:
    // d_caps: m + 1 pojemności (ostatnia = 0) na urządzeniu
    WorkspacePlan(const long long *d_caps, int m, size_t slot_bytes, cudaStream_t stream)
    {
        const size_t bytes = static_cast<size_t>(m + 1) * sizeof(long long);
        CHECK_CUDA(cudaMalloc(&d_offsets, bytes));
        thrust::exclusive_scan(thrust::cuda::par.on(stream),
                               thrust::device_pointer_cast(d_caps),
                               thrust::device_pointer_cast(d_caps + m + 1),
                               thrust::device_pointer_cast(d_offsets));

        std::vector<long long> h_offsets(m + 1);
        CHECK_CUDA(cudaMemcpyAsync(h_offsets.data(), d_offsets, bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        const long long budget =
            std::max<long long>(1, WORKSPACE_BUDGET_BYTES / static_cast<long long>(slot_bytes));
        chunk_bounds.push_back(0);
        int start = 0;
        for (int r = 0; r < m; ++r)
        {
            if (r > start && h_offsets[r + 1] - h_offsets[start] > budget)
            {
                max_chunk_slots = std::max(max_chunk_slots, h_offsets[r] - h_offsets[start]);
                chunk_bounds.push_back(r);
                start = r;
            }
        }
        max_chunk_slots = std::max(max_chunk_slots, h_offsets[m] - h_offsets[start]);
        chunk_bounds.push_back(m);
    }

    ~WorkspacePlan() { cudaFree(d_offsets); }

    WorkspacePlan(const WorkspacePlan &) = delete;
    WorkspacePlan &operator=(const WorkspacePlan &) = delete;

    long long *d_offsets = nullptr;  // m + 1: początek tablicy wiersza w buforze roboczym
    std::vector<int> chunk_bounds;   // paczki wierszy [b[i], b[i+1])
    long long max_chunk_slots = 0;   // rozmiar bufora roboczego (sloty)
};
} // namespace

// Górne ograniczenie nnz wiersza C: min(liczba iloczynów, rozpiętość kolumn).
// Rozpiętość liczona z pierwszej/ostatniej kolumny wierszy B (wymaga sortowania)
// — dla macierzy wstęgowych daje to ciasne ograniczenie.
__global__ void spgemm_symbolic_capacity_kernel(CsrView A, CsrView B,
                                                long long *__restrict__ caps)
{
    const int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= A.num_rows)
        return;

    long long products = 0;
    int min_col = B.num_cols;
    int max_col = -1;
    for (int p = A.row_ptr[row]; p < A.row_ptr[row + 1]; ++p)
    {
        const int k = A.col_ind[p];
        const int q_begin = B.row_ptr[k];
        const int q_end = B.row_ptr[k + 1];
        if (q_begin < q_end)
        {
            products += q_end - q_begin;
            min_col = min(min_col, B.col_ind[q_begin]);
            max_col = max(max_col, B.col_ind[q_end - 1]);
        }
    }
    const long long span = max_col >= min_col ? static_cast<long long>(max_col) - min_col + 1 : 0;
    caps[row] = hash_capacity(min(products, span));
}

__global__ void spgemm_numeric_capacity_kernel(const index_t *__restrict__ C_row_ptr, int m,
                                               long long *__restrict__ caps)
{
    const int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < m)
        caps[row] = hash_capacity(C_row_ptr[row + 1] - C_row_ptr[row]);
}

__global__ void spgemm_symbolic_kernel(CsrView A,
                                       CsrView B,
                                       int row_begin,
                                       int row_end,
                                       const long long *__restrict__ ws_offsets,
                                       index_t *__restrict__ key_ws,
                                       index_t *__restrict__ C_row_counts,
                                       int *__restrict__ overflow)
{
    const int row = row_begin + blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= row_end)
        return;

    DeviceHashSet hs;
    hs.table = key_ws + (ws_offsets[row] - ws_offsets[row_begin]);
    hs.capacity = static_cast<int>(ws_offsets[row + 1] - ws_offsets[row]);
    hs.size = 0;

    if (hs.capacity > 0)
    {
        hs_clear(hs);
        for (int p = A.row_ptr[row]; p < A.row_ptr[row + 1]; ++p)
        {
            const int k = A.col_ind[p];
            for (int q = B.row_ptr[k]; q < B.row_ptr[k + 1]; ++q)
                hs_insert(hs, B.col_ind[q]);
        }
        if (hs.size == hs.capacity)
            *overflow = 1;
    }

    C_row_counts[row] = hs.size;
}

__global__ void spgemm_numeric_kernel(CsrView A,
                                      CsrView B,
                                      int row_begin,
                                      int row_end,
                                      const long long *__restrict__ ws_offsets,
                                      index_t *__restrict__ key_ws,
                                      value_t *__restrict__ val_ws,
                                      const index_t *__restrict__ C_row_ptr,
                                      index_t *__restrict__ C_col_ind,
                                      value_t *__restrict__ C_values)
{
    const int row = row_begin + blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= row_end)
        return;

    const long long local = ws_offsets[row] - ws_offsets[row_begin];
    DeviceHashMap hm;
    hm.keys = key_ws + local;
    hm.vals = val_ws + local;
    hm.capacity = static_cast<int>(ws_offsets[row + 1] - ws_offsets[row]);
    if (hm.capacity == 0)
        return;
    hm_clear(hm);

    for (int p = A.row_ptr[row]; p < A.row_ptr[row + 1]; ++p)
    {
        const int k = A.col_ind[p];
        const value_t a_ik = A.values[p];

        for (int q = B.row_ptr[k]; q < B.row_ptr[k + 1]; ++q)
            hm_insert_add(hm, B.col_ind[q], a_ik * B.values[q]);
    }

    const int out_begin = C_row_ptr[row];
    int t = 0;
    for (int slot = 0; slot < hm.capacity; ++slot)
    {
        if (hm.keys[slot] != -1)
        {
            C_col_ind[out_begin + t] = hm.keys[slot];
            C_values[out_begin + t] = hm.vals[slot];
            ++t;
        }
    }

    sort_row_pairs(C_col_ind + out_begin, C_values + out_begin, t);
}

CsrMatrix spgemm_csr(const CsrMatrix &d_A, const CsrMatrix &d_B, cudaStream_t stream,
                     SpgemmTimes *times)
{
    assert(d_A.num_cols() == d_B.num_rows() && "Niezgodne wymiary macierzy do mnożenia!");

    const int m = d_A.num_rows();
    const int n = d_B.num_cols();
    StageTimer timer(times != nullptr, stream);

    if (m == 0)
    {
        CsrMatrix d_C(0, n, 0, MemorySpace::Device);
        CHECK_CUDA(cudaMemsetAsync(d_C.row_ptr(), 0, sizeof(index_t), stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return d_C;
    }

    const size_t caps_bytes = static_cast<size_t>(m + 1) * sizeof(long long);

    // 1. Ograniczenia nnz wierszy → rozmiary tablic haszujących → plan paczek
    long long *d_caps = nullptr;
    CHECK_CUDA(cudaMalloc(&d_caps, caps_bytes));
    CHECK_CUDA(cudaMemsetAsync(d_caps, 0, caps_bytes, stream));
    spgemm_symbolic_capacity_kernel<<<grid_for(m), BLOCK_SIZE, 0, stream>>>(
        d_A.view(), d_B.view(), d_caps);
    CHECK_LAST_CUDA_ERROR();

    index_t *d_row_counts = nullptr; // m + 1, ostatni = 0 → scan daje od razu nnz(C)
    index_t *d_key_ws = nullptr;
    int *d_overflow = nullptr;
    {
        WorkspacePlan plan(d_caps, m, sizeof(index_t), stream);
        CHECK_CUDA(cudaFree(d_caps));
        d_caps = nullptr;

        CHECK_CUDA(cudaMalloc(&d_row_counts, static_cast<size_t>(m + 1) * sizeof(index_t)));
        CHECK_CUDA(cudaMemsetAsync(d_row_counts, 0, static_cast<size_t>(m + 1) * sizeof(index_t),
                                   stream));
        CHECK_CUDA(cudaMalloc(&d_key_ws,
                              static_cast<size_t>(std::max(plan.max_chunk_slots, 1LL)) *
                                  sizeof(index_t)));
        CHECK_CUDA(cudaMalloc(&d_overflow, sizeof(int)));
        CHECK_CUDA(cudaMemsetAsync(d_overflow, 0, sizeof(int), stream));
        if (times)
            times->setup_ms = timer.lap();

        // 2. Faza symboliczna
        for (size_t c = 0; c + 1 < plan.chunk_bounds.size(); ++c)
        {
            const int begin = plan.chunk_bounds[c];
            const int end = plan.chunk_bounds[c + 1];
            spgemm_symbolic_kernel<<<grid_for(end - begin), BLOCK_SIZE, 0, stream>>>(
                d_A.view(), d_B.view(), begin, end, plan.d_offsets, d_key_ws, d_row_counts,
                d_overflow);
            CHECK_LAST_CUDA_ERROR();
        }
        if (times)
            times->symbolic_ms = timer.lap();
    }
    CHECK_CUDA(cudaFree(d_key_ws));
    d_key_ws = nullptr;

    // 3. Prefix-sum → row_ptr[0..m] (row_ptr[m] = nnz(C))
    index_t *d_row_ptr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_row_ptr, static_cast<size_t>(m + 1) * sizeof(index_t)));
    thrust::exclusive_scan(thrust::cuda::par.on(stream),
                           thrust::device_pointer_cast(d_row_counts),
                           thrust::device_pointer_cast(d_row_counts + m + 1),
                           thrust::device_pointer_cast(d_row_ptr));

    index_t C_nnz = 0;
    int overflow = 0;
    CHECK_CUDA(cudaMemcpyAsync(&C_nnz, d_row_ptr + m, sizeof(index_t),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&overflow, d_overflow, sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFree(d_row_counts));
    CHECK_CUDA(cudaFree(d_overflow));
    if (overflow)
    {
        CHECK_CUDA(cudaFree(d_row_ptr));
        throw std::runtime_error(
            "spgemm_csr: przepełnienie tablicy haszującej — indeksy kolumn w wierszach B "
            "muszą być posortowane rosnąco");
    }
    if (times)
        times->scan_ms = timer.lap();

    // 4. Alokacja wyniku + skopiowanie row_ptr
    CsrMatrix d_C(m, n, C_nnz, MemorySpace::Device);
    CHECK_CUDA(cudaMemcpyAsync(d_C.row_ptr(), d_row_ptr,
                               static_cast<size_t>(m + 1) * sizeof(index_t),
                               cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA(cudaFree(d_row_ptr));
    if (times)
        times->alloc_ms = timer.lap();

    // 5. Faza numeryczna — tablice dopasowane do dokładnego nnz każdego wiersza
    if (C_nnz > 0)
    {
        CHECK_CUDA(cudaMalloc(&d_caps, caps_bytes));
        CHECK_CUDA(cudaMemsetAsync(d_caps, 0, caps_bytes, stream));
        spgemm_numeric_capacity_kernel<<<grid_for(m), BLOCK_SIZE, 0, stream>>>(
            d_C.row_ptr(), m, d_caps);
        CHECK_LAST_CUDA_ERROR();

        WorkspacePlan plan(d_caps, m, sizeof(index_t) + sizeof(value_t), stream);
        CHECK_CUDA(cudaFree(d_caps));

        const size_t slots = static_cast<size_t>(std::max(plan.max_chunk_slots, 1LL));
        value_t *d_val_ws = nullptr;
        CHECK_CUDA(cudaMalloc(&d_key_ws, slots * sizeof(index_t)));
        CHECK_CUDA(cudaMalloc(&d_val_ws, slots * sizeof(value_t)));

        for (size_t c = 0; c + 1 < plan.chunk_bounds.size(); ++c)
        {
            const int begin = plan.chunk_bounds[c];
            const int end = plan.chunk_bounds[c + 1];
            spgemm_numeric_kernel<<<grid_for(end - begin), BLOCK_SIZE, 0, stream>>>(
                d_A.view(), d_B.view(), begin, end, plan.d_offsets, d_key_ws, d_val_ws,
                d_C.row_ptr(), d_C.col_ind(), d_C.values());
            CHECK_LAST_CUDA_ERROR();
        }

        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaFree(d_key_ws));
        CHECK_CUDA(cudaFree(d_val_ws));
    }
    if (times)
        times->numeric_ms = timer.lap();

    CHECK_CUDA(cudaStreamSynchronize(stream));
    return d_C;
}
