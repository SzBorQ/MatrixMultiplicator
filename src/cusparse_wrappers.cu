#include "cusparse_wrappers.h"
#include <stdexcept>
#include <type_traits>

namespace
{
static_assert(sizeof(index_t) == 4, "cuSPARSE: oczekiwane 32-bitowe indeksy");

constexpr cudaDataType VALUE_TYPE =
    std::is_same<value_t, double>::value ? CUDA_R_64F : CUDA_R_32F;
constexpr cusparseIndexType_t INDEX_TYPE = CUSPARSE_INDEX_32I;
constexpr cusparseOperation_t NON_TRANSPOSE = CUSPARSE_OPERATION_NON_TRANSPOSE;

// API cuSPARSE przyjmuje wskaźniki nie-const także dla danych tylko do odczytu
template <class T>
T *mut(const T *p)
{
    return const_cast<T *>(p);
}

cusparseSpMatDescr_t make_descr(const CsrMatrix &d_A)
{
    cusparseSpMatDescr_t descr = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsr(&descr, d_A.num_rows(), d_A.num_cols(), d_A.nnz(),
                                     mut(d_A.row_ptr()), mut(d_A.col_ind()), mut(d_A.values()),
                                     INDEX_TYPE, INDEX_TYPE, CUSPARSE_INDEX_BASE_ZERO,
                                     VALUE_TYPE));
    return descr;
}

void spmv(cusparseHandle_t handle, const CsrMatrix &d_A, const value_t *d_x, value_t *d_y,
          CusparseSpmvTimes *times)
{
    const value_t alpha = 1.0;
    const value_t beta = 0.0;
    HostTimer setup;
    cusparseSpMatDescr_t matA = make_descr(d_A);
    cusparseDnVecDescr_t vecX = nullptr;
    cusparseDnVecDescr_t vecY = nullptr;
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, d_A.num_cols(), mut(d_x), VALUE_TYPE));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, d_A.num_rows(), d_y, VALUE_TYPE));

    size_t buffer_size = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(handle, NON_TRANSPOSE, &alpha, matA, vecX, &beta,
                                           vecY, VALUE_TYPE, CUSPARSE_SPMV_ALG_DEFAULT,
                                           &buffer_size));

    void *buffer = nullptr;
    if (buffer_size > 0)
        CHECK_CUDA(cudaMalloc(&buffer, buffer_size));
    CHECK_CUDA(cudaDeviceSynchronize());
    if (times)
        times->setup_ms = setup.stop_ms();

    CudaTimer timer;
    timer.start();
    CHECK_CUSPARSE(cusparseSpMV(handle, NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                                VALUE_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, buffer));
    const double spmv_ms = timer.stop();
    if (times)
        times->spmv_ms = spmv_ms;

    cudaFree(buffer);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cusparseDestroySpMat(matA);
}
} // namespace

void cusparse_spmv(cusparseHandle_t handle, const CsrMatrix &d_A, const value_t *d_x,
                   value_t *d_y, CusparseSpmvTimes *times)
{
    spmv(handle, d_A, d_x, d_y, times);
}

CsrMatrix cusparse_spgemm(cusparseHandle_t handle, const CsrMatrix &d_A, const CsrMatrix &d_B,
                          CusparseSpgemmTimes *times)
{
    StageTimer timer(times != nullptr);
    const value_t alpha = 1.0;
    const value_t beta = 0.0;
    const int m = d_A.num_rows();
    const int n = d_B.num_cols();

    // 1. Deskryptory (C bez danych — rozmiar poznamy po fazie compute)
    cusparseSpMatDescr_t matA = make_descr(d_A);
    cusparseSpMatDescr_t matB = make_descr(d_B);
    cusparseSpMatDescr_t matC = nullptr;
    CHECK_CUSPARSE(cusparseCreateCsr(&matC, m, n, 0, nullptr, nullptr, nullptr, INDEX_TYPE,
                                     INDEX_TYPE, CUSPARSE_INDEX_BASE_ZERO, VALUE_TYPE));
    cusparseSpGEMMDescr_t desc = nullptr;
    CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&desc));
    if (times)
        times->setup_ms = timer.lap();

    // 2. Szacowanie pracy (dwa wywołania: rozmiar bufora, potem właściwe)
    size_t size1 = 0;
    void *buffer1 = nullptr;
    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(handle, NON_TRANSPOSE, NON_TRANSPOSE, &alpha,
                                                 matA, matB, &beta, matC, VALUE_TYPE,
                                                 CUSPARSE_SPGEMM_DEFAULT, desc, &size1, nullptr));
    if (size1 > 0)
        CHECK_CUDA(cudaMalloc(&buffer1, size1));
    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(handle, NON_TRANSPOSE, NON_TRANSPOSE, &alpha,
                                                 matA, matB, &beta, matC, VALUE_TYPE,
                                                 CUSPARSE_SPGEMM_DEFAULT, desc, &size1, buffer1));
    if (times)
        times->work_estimation_ms = timer.lap();

    // 3. Obliczenia
    size_t size2 = 0;
    void *buffer2 = nullptr;
    CHECK_CUSPARSE(cusparseSpGEMM_compute(handle, NON_TRANSPOSE, NON_TRANSPOSE, &alpha, matA,
                                          matB, &beta, matC, VALUE_TYPE,
                                          CUSPARSE_SPGEMM_DEFAULT, desc, &size2, nullptr));
    if (size2 > 0)
        CHECK_CUDA(cudaMalloc(&buffer2, size2));
    CHECK_CUSPARSE(cusparseSpGEMM_compute(handle, NON_TRANSPOSE, NON_TRANSPOSE, &alpha, matA,
                                          matB, &beta, matC, VALUE_TYPE,
                                          CUSPARSE_SPGEMM_DEFAULT, desc, &size2, buffer2));
    if (times)
        times->compute_ms = timer.lap();

    // 4. Alokacja wyniku w naszym formacie i skopiowanie do niego wyniku cuSPARSE
    int64_t c_rows = 0, c_cols = 0, c_nnz = 0;
    CHECK_CUSPARSE(cusparseSpMatGetSize(matC, &c_rows, &c_cols, &c_nnz));
    CsrMatrix d_C(m, n, static_cast<int>(c_nnz), MemorySpace::Device);
    CHECK_CUSPARSE(cusparseCsrSetPointers(matC, d_C.row_ptr(), d_C.col_ind(), d_C.values()));
    CHECK_CUSPARSE(cusparseSpGEMM_copy(handle, NON_TRANSPOSE, NON_TRANSPOSE, &alpha, matA, matB,
                                       &beta, matC, VALUE_TYPE, CUSPARSE_SPGEMM_DEFAULT, desc));
    if (times)
        times->copy_ms = timer.lap();

    CHECK_CUDA(cudaDeviceSynchronize());
    cudaFree(buffer1);
    cudaFree(buffer2);
    cusparseSpGEMM_destroyDescr(desc);
    cusparseDestroySpMat(matA);
    cusparseDestroySpMat(matB);
    cusparseDestroySpMat(matC);
    return d_C;
}
