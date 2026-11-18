#include "csc_matrix.h"
#include "cuda_utils.h"
#include <utility>
#include <iostream>

CscMatrix::CscMatrix(int rows, int cols, int nnz, MemorySpace space)
{
    allocate(rows, cols, nnz, space);
}

CscMatrix::~CscMatrix()
{
    free();
}

CscMatrix::CscMatrix(CscMatrix &&other) noexcept
    : num_rows_(other.num_rows_),
      num_cols_(other.num_cols_),
      nnz_(other.nnz_),
      mem_space_(other.mem_space_),
      col_ptr_(other.col_ptr_),
      row_ind_(other.row_ind_),
      values_(other.values_)
{
    other.num_rows_ = 0;
    other.num_cols_ = 0;
    other.nnz_ = 0;
    other.col_ptr_ = nullptr;
    other.row_ind_ = nullptr;
    other.values_ = nullptr;
}

CscMatrix &CscMatrix::operator=(CscMatrix &&other) noexcept
{
    if (this != &other)
    {
        free();

        num_rows_ = other.num_rows_;
        num_cols_ = other.num_cols_;
        nnz_ = other.nnz_;
        mem_space_ = other.mem_space_;
        col_ptr_ = other.col_ptr_;
        row_ind_ = other.row_ind_;
        values_ = other.values_;

        other.num_rows_ = 0;
        other.num_cols_ = 0;
        other.nnz_ = 0;
        other.col_ptr_ = nullptr;
        other.row_ind_ = nullptr;
        other.values_ = nullptr;
    }
    return *this;
}

// ============================================================================
// Zarządzanie pamięcią
// ============================================================================

void CscMatrix::allocate(int rows, int cols, int nnz, MemorySpace space)
{
    free();
    num_rows_ = rows;
    num_cols_ = cols;
    nnz_ = nnz;
    mem_space_ = space;

    if (space == MemorySpace::Host)
    {
        col_ptr_ = new index_t[cols + 1];
        if (nnz > 0)
        {
            row_ind_ = new index_t[nnz];
            values_ = new value_t[nnz];
        }
        else
        {
            row_ind_ = nullptr;
            values_ = nullptr;
        }
    }
    if (space == MemorySpace::Device)
    {
        CHECK_CUDA(cudaMalloc(&col_ptr_, sizeof(index_t) * (cols + 1)));
        if (nnz > 0)
        {
            CHECK_CUDA(cudaMalloc(&row_ind_, sizeof(index_t) * nnz));
            CHECK_CUDA(cudaMalloc(&values_, sizeof(value_t) * nnz));
        }
        else
        {
            row_ind_ = nullptr;
            values_ = nullptr;
        }
    }
}

void CscMatrix::free()
{
    if (mem_space_ == MemorySpace::Host)
    {
        delete[] col_ptr_;
        delete[] row_ind_;
        delete[] values_;
    }
    if (mem_space_ == MemorySpace::Device)
    {
        CHECK_CUDA(cudaFree(col_ptr_));
        CHECK_CUDA(cudaFree(row_ind_));
        CHECK_CUDA(cudaFree(values_));
    }
    col_ptr_ = nullptr;
    row_ind_ = nullptr;
    values_ = nullptr;
    num_cols_ = 0;
    num_rows_ = 0;
    nnz_ = 0;
}

CscMatrix CscMatrix::to(MemorySpace target_space, cudaStream_t stream) const
{
    CscMatrix result(num_rows_, num_cols_, nnz_, target_space);
    if (num_cols_ > 0)
        CHECK_CUDA(cudaMemcpyAsync(result.col_ptr_, col_ptr_, sizeof(index_t) * (num_cols_ + 1), cudaMemcpyDefault, stream));
    if (nnz_ > 0)
    {
        CHECK_CUDA(cudaMemcpyAsync(result.row_ind_, row_ind_, sizeof(index_t) * nnz_, cudaMemcpyDefault, stream));
        CHECK_CUDA(cudaMemcpyAsync(result.values_, values_, sizeof(value_t) * nnz_, cudaMemcpyDefault, stream));
    }
    if (target_space == MemorySpace::Host)
    {
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    return result;
}

void CscMatrix::print(const char *name) const
{
    std::cout << "--- " << name << " (CSC: " << num_rows_ << "x" << num_cols_
              << ", nnz=" << nnz_ << ", space="
              << (mem_space_ == MemorySpace::Host ? "Host" : "Device") << ") ---" << std::endl;
    if (mem_space_ == MemorySpace::Host && col_ptr_ != nullptr)
    {
        std::cout << "col_ptr: ";
        for (int i = 0; i <= num_cols_; ++i)
            std::cout << col_ptr_[i] << " ";
        std::cout << "\nrow_ind: ";
        for (int i = 0; i < nnz_; ++i)
            std::cout << row_ind_[i] << " ";
        std::cout << "\nvalues:  ";
        for (int i = 0; i < nnz_; ++i)
            std::cout << values_[i] << " ";
        std::cout << "\n"
                  << std::endl;
    }
}
