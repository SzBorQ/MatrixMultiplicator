#include "csr_matrix.h"
#include "cuda_utils.h"
#include <utility>
#include <iostream>

CsrMatrix::CsrMatrix(int rows, int cols, int nnz, MemorySpace space)
{
    allocate(rows, cols, nnz, space);
}

CsrMatrix::~CsrMatrix()
{
    free();
}

CsrMatrix::CsrMatrix(CsrMatrix &&other) noexcept
    : num_rows_(other.num_rows_),
      num_cols_(other.num_cols_),
      nnz_(other.nnz_),
      mem_space_(other.mem_space_),
      row_ptr_(other.row_ptr_),
      col_ind_(other.col_ind_),
      values_(other.values_)
{
    other.num_rows_ = 0;
    other.num_cols_ = 0;
    other.nnz_ = 0;
    other.row_ptr_ = nullptr;
    other.col_ind_ = nullptr;
    other.values_ = nullptr;
}

CsrMatrix &CsrMatrix::operator=(CsrMatrix &&other) noexcept
{
    if (this != &other)
    {
        free();

        num_rows_ = other.num_rows_;
        num_cols_ = other.num_cols_;
        nnz_ = other.nnz_;
        mem_space_ = other.mem_space_;
        row_ptr_ = other.row_ptr_;
        col_ind_ = other.col_ind_;
        values_ = other.values_;

        other.num_rows_ = 0;
        other.num_cols_ = 0;
        other.nnz_ = 0;
        other.row_ptr_ = nullptr;
        other.col_ind_ = nullptr;
        other.values_ = nullptr;
    }
    return *this;
}

// ============================================================================
// Zarządzanie pamięcią (DO TWOJEJ SAMODZIELNEJ IMPLEMENTACJI)
// ============================================================================

void CsrMatrix::allocate(int rows, int cols, int nnz, MemorySpace space)
{
    free();
    num_rows_ = rows;
    num_cols_ = cols;
    nnz_ = nnz;
    mem_space_ = space;

    if (space == MemorySpace::Host)
    {
        row_ptr_ = new index_t[rows + 1];
        if (nnz > 0)
        {
            col_ind_ = new index_t[nnz];
            values_ = new value_t[nnz];
        }
        else
        {
            col_ind_ = nullptr;
            values_ = nullptr;
        }
    }
    if (space == MemorySpace::Device)
    {
        CHECK_CUDA(cudaMalloc(&row_ptr_, sizeof(index_t) * (rows + 1)));
        if (nnz > 0)
        {
            CHECK_CUDA(cudaMalloc(&col_ind_, sizeof(index_t) * nnz));
            CHECK_CUDA(cudaMalloc(&values_, sizeof(value_t) * nnz));
        }
        else
        {
            col_ind_ = nullptr;
            values_ = nullptr;
        }
    }
}

void CsrMatrix::free()
{
    if (mem_space_ == MemorySpace::Host)
    {
        delete[] row_ptr_;
        delete[] col_ind_;
        delete[] values_;
    }
    if (mem_space_ == MemorySpace::Device)
    {
        CHECK_CUDA(cudaFree(row_ptr_));
        CHECK_CUDA(cudaFree(col_ind_));
        CHECK_CUDA(cudaFree(values_));
    }
    row_ptr_ = nullptr;
    col_ind_ = nullptr;
    values_ = nullptr;
    num_cols_ = 0;
    num_rows_ = 0;
    nnz_ = 0;
}

CsrMatrix CsrMatrix::to(MemorySpace target_space, cudaStream_t stream) const
{
    CsrMatrix result(num_rows_, num_cols_, nnz_, target_space);
    if (num_rows_ > 0)
        CHECK_CUDA(cudaMemcpyAsync(result.row_ptr_, row_ptr_, sizeof(index_t) * (num_rows_ + 1), cudaMemcpyDefault, stream));
    if (nnz_ > 0)
    {
        CHECK_CUDA(cudaMemcpyAsync(result.col_ind_, col_ind_, sizeof(index_t) * nnz_, cudaMemcpyDefault, stream));
        CHECK_CUDA(cudaMemcpyAsync(result.values_, values_, sizeof(value_t) * nnz_, cudaMemcpyDefault, stream));
    }
    if (target_space == MemorySpace::Host)
    {
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    return result;
}

void CsrMatrix::print(const char *name) const
{
    std::cout << "--- " << name << " (CSR: " << num_rows_ << "x" << num_cols_
              << ", nnz=" << nnz_ << ", space="
              << (mem_space_ == MemorySpace::Host ? "Host" : "Device") << ") ---" << std::endl;
    if (mem_space_ == MemorySpace::Host && row_ptr_ != nullptr)
    {
        std::cout << "row_ptr: ";
        for (int i = 0; i <= num_rows_; ++i)
            std::cout << row_ptr_[i] << " ";
        std::cout << "\ncol_ind: ";
        for (int i = 0; i < nnz_; ++i)
            std::cout << col_ind_[i] << " ";
        std::cout << "\nvalues:  ";
        for (int i = 0; i < nnz_; ++i)
            std::cout << values_[i] << " ";
        std::cout << "\n"
                  << std::endl;
    }
}
