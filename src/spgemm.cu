#include "spgemm.h"
#include "cuda_utils.h"
#include <algorithm>
#include <cassert>
#include <cub/device/device_segmented_sort.cuh>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>

// ============================================================================
// SpGEMM C = A * B (CSR) — algorytm Gustavsona, jeden warp na wiersz C:
//   C[i,:] = suma po k z wiersza i macierzy A:  A[i,k] * B[k,:]
//
// 1. Analiza: górne ograniczenie nnz każdego wiersza C → rozmiar jego tablicy haszującej.
// 2. Faza symboliczna: liczba różnych kolumn w każdym wierszu C.
// 3. Prefix-sum → row_ptr i nnz(C); alokacja C.
// 4. Faza numeryczna: sumowanie A[i,k] * B[k,j] w tablicy i zapis wiersza C,
//    a na koniec posortowanie kolumn w wierszach (cub::DeviceSegmentedSort).
//
// Tablica wiersza leży w pamięci współdzielonej, gdy się mieści (≤ 256 slotów),
// a w przeciwnym razie w buforze w pamięci globalnej (osobny fragment dla każdego warpa).
// Wymaga posortowanych kolumn w wierszach B (zapewnia to generator i odczyt z pliku).
// ============================================================================

namespace
{
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_SIZE = 256;     // dla kernela analizy (wątek na wiersz)
constexpr int SHARED_TABLE = 256;   // sloty tablicy warpa w pamięci współdzielonej
constexpr long long WORKSPACE_BYTES = 1LL << 30; // limit bufora na tablice w pamięci globalnej

template <class T>
thrust::device_ptr<T> dev(T *p)
{
    return thrust::device_pointer_cast(p);
}

// Bufor na urządzeniu zwalniany automatycznie
template <class T>
struct DeviceArray
{
    T *ptr = nullptr;
    explicit DeviceArray(size_t n)
    {
        if (n > 0)
            CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~DeviceArray() { cudaFree(ptr); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
};
} // namespace

// Najmniejsza potęga 2 (≥ 32), przy której tablica dla `keys` kluczy jest wypełniona ≤ 50%
__host__ __device__ int hash_capacity(int keys)
{
    int c = WARP_SIZE;
    while (c < 2 * keys)
        c <<= 1;
    return c;
}

// Wstawia kolumnę do tablicy haszującej (adresowanie otwarte, puste sloty = -1).
// Zwraca slot kolumny; is_new = true, gdy kolumny jeszcze nie było.
__device__ int hash_insert(index_t *keys, int capacity, index_t key, bool &is_new)
{
    int slot = (static_cast<unsigned>(key) * 2654435761u) & (capacity - 1);
    while (true)
    {
        const index_t prev = atomicCAS(&keys[slot], -1, key);
        if (prev == -1 || prev == key)
        {
            is_new = prev == -1;
            return slot;
        }
        slot = (slot + 1) & (capacity - 1); // kolizja → następny slot
    }
}

// Górne ograniczenie nnz wiersza C: min(liczba iloczynów, zakres kolumn wyniku).
// Zakres z pierwszej/ostatniej kolumny wierszy B — dla macierzy wstęgowych daje ciasne
// ograniczenie, więc ich wiersze mieszczą się w pamięci współdzielonej.
__global__ void spgemm_bounds_kernel(CsrView A, CsrView B, int *bounds)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A.num_rows)
        return;
    long long products = 0;
    int min_col = B.num_cols;
    int max_col = -1;
    for (int p = A.row_ptr[row]; p < A.row_ptr[row + 1]; ++p)
    {
        const int k = A.col_ind[p];
        if (B.row_ptr[k] < B.row_ptr[k + 1])
        {
            products += B.row_ptr[k + 1] - B.row_ptr[k];
            min_col = min(min_col, B.col_ind[B.row_ptr[k]]);
            max_col = max(max_col, B.col_ind[B.row_ptr[k + 1] - 1]);
        }
    }
    const long long span = products > 0 ? max_col - min_col + 1 : 0;
    bounds[row] = static_cast<int>(min(products, span));
}

// Warp na wiersz C. NUMERIC = false → faza symboliczna (zapisuje nnz wiersza do C_row_counts),
// NUMERIC = true → numeryczna (zapisuje wiersz C od pozycji C_row_ptr[row], bez sortowania).
// Warpy przechodzą po wierszach co `liczba warpów` — przy dużych tablicach siatka jest
// ograniczona rozmiarem bufora key_ws / val_ws (ws_capacity slotów na warp).
template <bool NUMERIC>
__global__ void spgemm_warp_kernel(CsrView A, CsrView B, const int *bounds, int ws_capacity,
                                   index_t *key_ws, value_t *val_ws, index_t *C_row_counts,
                                   const index_t *C_row_ptr, index_t *C_cols, value_t *C_vals)
{
    __shared__ index_t s_keys[WARPS_PER_BLOCK][SHARED_TABLE];
    __shared__ value_t s_vals[NUMERIC ? WARPS_PER_BLOCK : 1][SHARED_TABLE];
    __shared__ int s_counter[WARPS_PER_BLOCK];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp_id = blockIdx.x * WARPS_PER_BLOCK + warp;
    const int num_warps = gridDim.x * WARPS_PER_BLOCK;
    int &counter = s_counter[warp];

    for (int row = warp_id; row < A.num_rows; row += num_warps)
    {
        // Wybór miejsca na tablicę: pamięć współdzielona albo fragment bufora globalnego
        const int capacity = hash_capacity(bounds[row]);
        index_t *keys = s_keys[warp];
        value_t *vals = NUMERIC ? s_vals[warp] : nullptr;
        if (capacity > SHARED_TABLE)
        {
            const size_t offset = static_cast<size_t>(warp_id) * ws_capacity;
            keys = key_ws + offset;
            vals = NUMERIC ? val_ws + offset : nullptr;
        }

        // 1. Czyszczenie tablicy
        for (int i = lane; i < capacity; i += WARP_SIZE)
        {
            keys[i] = -1;
            if (NUMERIC)
                vals[i] = 0.0;
        }
        if (lane == 0)
            counter = 0;
        __syncwarp();

        // 2. Wstawianie iloczynów A[row,k] * B[k,j]; wątki dzielą się wierszem B[k,:]
        //    (każdy co 32. element) → odczyty B są scalane
        for (int p = A.row_ptr[row]; p < A.row_ptr[row + 1]; ++p)
        {
            const int k = A.col_ind[p];
            const value_t a = A.values[p];
            for (int q = B.row_ptr[k] + lane; q < B.row_ptr[k + 1]; q += WARP_SIZE)
            {
                bool is_new;
                const int slot = hash_insert(keys, capacity, B.col_ind[q], is_new);
                if (NUMERIC)
                    atomicAdd(&vals[slot], a * B.values[q]);
                else if (is_new)
                    atomicAdd(&counter, 1);
            }
        }
        __syncwarp();

        // 3. Zapis: liczba niezer albo niepuste sloty do wiersza C
        if (!NUMERIC)
        {
            if (lane == 0)
                C_row_counts[row] = counter;
        }
        else
        {
            for (int i = lane; i < capacity; i += WARP_SIZE)
            {
                if (keys[i] != -1)
                {
                    const int pos = C_row_ptr[row] + atomicAdd(&counter, 1);
                    C_cols[pos] = keys[i];
                    C_vals[pos] = vals[i];
                }
            }
        }
        __syncwarp(); // tablica i licznik wolne dla następnego wiersza
    }
}

namespace
{
// Uruchamia fazę dla wszystkich wierszy. ws_capacity = 0 → wszystkie tablice w pamięci
// współdzielonej; w przeciwnym razie liczba warpów ograniczona rozmiarem bufora globalnego.
template <bool NUMERIC>
void run_phase(const CsrMatrix &A, const CsrMatrix &B, const int *bounds, int ws_capacity,
               index_t *C_row_counts, const index_t *C_row_ptr, index_t *C_cols,
               value_t *C_vals, cudaStream_t stream)
{
    const int m = A.num_rows();
    int warps = m;
    if (ws_capacity > 0)
    {
        const size_t slot_bytes = sizeof(index_t) + (NUMERIC ? sizeof(value_t) : 0);
        warps = static_cast<int>(std::clamp<long long>(
            WORKSPACE_BYTES / (static_cast<long long>(ws_capacity) * slot_bytes), 1, m));
    }
    DeviceArray<index_t> keys(static_cast<size_t>(warps) * ws_capacity);
    DeviceArray<value_t> vals(NUMERIC ? static_cast<size_t>(warps) * ws_capacity : 0);

    const int grid = (warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    spgemm_warp_kernel<NUMERIC><<<grid, WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
        A.view(), B.view(), bounds, ws_capacity, keys.ptr, vals.ptr, C_row_counts, C_row_ptr,
        C_cols, C_vals);
    CHECK_LAST_CUDA_ERROR();
    CHECK_CUDA(cudaStreamSynchronize(stream)); // bufory zwalniane dopiero po kernelu
}
} // namespace

CsrMatrix spgemm_csr(const CsrMatrix &d_A, const CsrMatrix &d_B, cudaStream_t stream,
                     SpgemmTimes *times)
{
    assert(d_A.num_cols() == d_B.num_rows() && "Niezgodne wymiary macierzy do mnożenia!");
    const int m = d_A.num_rows();
    const int n = d_B.num_cols();
    const auto policy = thrust::cuda::par.on(stream);
    StageTimer timer(times != nullptr, stream);

    // 1. Analiza: ograniczenia nnz wierszy; największe wyznacza rozmiar tablic w buforze globalnym
    DeviceArray<int> bounds(m);
    int ws_capacity = 0;
    if (m > 0)
    {
        spgemm_bounds_kernel<<<(m + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
            d_A.view(), d_B.view(), bounds.ptr);
        CHECK_LAST_CUDA_ERROR();
        const int max_bound =
            thrust::reduce(policy, dev(bounds.ptr), dev(bounds.ptr) + m, 0, thrust::maximum<int>());
        if (hash_capacity(max_bound) > SHARED_TABLE)
            ws_capacity = hash_capacity(max_bound);
    }
    if (times)
        times->setup_ms = timer.lap();

    // 2. Faza symboliczna: m + 1 liczników, ostatni = 0 → scan daje od razu nnz(C)
    DeviceArray<index_t> row_counts(static_cast<size_t>(m) + 1);
    CHECK_CUDA(cudaMemsetAsync(row_counts.ptr, 0, (static_cast<size_t>(m) + 1) * sizeof(index_t),
                               stream));
    if (m > 0)
        run_phase<false>(d_A, d_B, bounds.ptr, ws_capacity, row_counts.ptr, nullptr, nullptr,
                         nullptr, stream);
    if (times)
        times->symbolic_ms = timer.lap();

    // 3. Prefix-sum → row_ptr; row_ptr[m] = nnz(C)
    DeviceArray<index_t> row_ptr(static_cast<size_t>(m) + 1);
    thrust::exclusive_scan(policy, dev(row_counts.ptr), dev(row_counts.ptr) + m + 1,
                           dev(row_ptr.ptr));
    index_t nnz = 0;
    CHECK_CUDA(cudaMemcpyAsync(&nnz, row_ptr.ptr + m, sizeof(index_t), cudaMemcpyDeviceToHost,
                               stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (times)
        times->scan_ms = timer.lap();

    // 4. Alokacja C
    CsrMatrix d_C(m, n, nnz, MemorySpace::Device);
    CHECK_CUDA(cudaMemcpyAsync(d_C.row_ptr(), row_ptr.ptr,
                               (static_cast<size_t>(m) + 1) * sizeof(index_t),
                               cudaMemcpyDeviceToDevice, stream));
    if (times)
        times->alloc_ms = timer.lap();

    // 5. Faza numeryczna do buforów tymczasowych, potem sortowanie wierszy do C
    if (nnz > 0)
    {
        DeviceArray<index_t> cols(nnz);
        DeviceArray<value_t> vals(nnz);
        run_phase<true>(d_A, d_B, bounds.ptr, ws_capacity, nullptr, d_C.row_ptr(), cols.ptr,
                        vals.ptr, stream);

        size_t temp_bytes = 0;
        CHECK_CUDA(cub::DeviceSegmentedSort::SortPairs(nullptr, temp_bytes, cols.ptr,
                                                       d_C.col_ind(), vals.ptr, d_C.values(), nnz,
                                                       m, d_C.row_ptr(), d_C.row_ptr() + 1, stream));
        DeviceArray<char> temp(temp_bytes);
        CHECK_CUDA(cub::DeviceSegmentedSort::SortPairs(temp.ptr, temp_bytes, cols.ptr,
                                                       d_C.col_ind(), vals.ptr, d_C.values(), nnz,
                                                       m, d_C.row_ptr(), d_C.row_ptr() + 1, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    if (times)
        times->numeric_ms = timer.lap();
    return d_C;
}
