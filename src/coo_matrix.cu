#include "coo_matrix.h"
#include "cuda_utils.h"
#include <utility>
#include <iostream>

CooMatrix::CooMatrix(int rows, int cols, int nnz, MemorySpace space)
{
    allocate(rows, cols, nnz, space);
}

CooMatrix::~CooMatrix()
{
    free();
}

CooMatrix::CooMatrix(CooMatrix &&other) noexcept
    : num_rows_(other.num_rows_),
      num_cols_(other.num_cols_),
      nnz_(other.nnz_),
      mem_space_(other.mem_space_),
      row_ind_(other.row_ind_),
      col_ind_(other.col_ind_),
      values_(other.values_)
{
    other.num_rows_ = 0;
    other.num_cols_ = 0;
    other.nnz_ = 0;
    other.row_ind_ = nullptr;
    other.col_ind_ = nullptr;
    other.values_ = nullptr;
}

CooMatrix &CooMatrix::operator=(CooMatrix &&other) noexcept
{
    if (this != &other)
    {
        free();

        num_rows_ = other.num_rows_;
        num_cols_ = other.num_cols_;
        nnz_ = other.nnz_;
        mem_space_ = other.mem_space_;
        row_ind_ = other.row_ind_;
        col_ind_ = other.col_ind_;
        values_ = other.values_;

        other.num_rows_ = 0;
        other.num_cols_ = 0;
        other.nnz_ = 0;
        other.row_ind_ = nullptr;
        other.col_ind_ = nullptr;
        other.values_ = nullptr;
    }
    return *this;
}

// ============================================================================
// Zarządzanie pamięcią
// ============================================================================

void CooMatrix::allocate(int rows, int cols, int nnz, MemorySpace space)
{
    free();
    num_rows_ = rows;
    num_cols_ = cols;
    nnz_ = nnz;
    mem_space_ = space;

    if (space == MemorySpace::Host)
    {
        if (nnz > 0)
        {
            row_ind_ = new index_t[nnz];
            col_ind_ = new index_t[nnz];
            values_ = new value_t[nnz];
        }
        else
        {
            row_ind_ = nullptr;
            col_ind_ = nullptr;
            values_ = nullptr;
        }
    }
    if (space == MemorySpace::Device)
    {
        if (nnz > 0)
        {
            CHECK_CUDA(cudaMalloc(&row_ind_, sizeof(index_t) * nnz));
            CHECK_CUDA(cudaMalloc(&col_ind_, sizeof(index_t) * nnz));
            CHECK_CUDA(cudaMalloc(&values_, sizeof(value_t) * nnz));
        }
        else
        {
            row_ind_ = nullptr;
            col_ind_ = nullptr;
            values_ = nullptr;
        }
    }
}

void CooMatrix::free()
{
    if (mem_space_ == MemorySpace::Host)
    {
        delete[] row_ind_;
        delete[] col_ind_;
        delete[] values_;
    }
    if (mem_space_ == MemorySpace::Device)
    {
        CHECK_CUDA(cudaFree(row_ind_));
        CHECK_CUDA(cudaFree(col_ind_));
        CHECK_CUDA(cudaFree(values_));
    }
    row_ind_ = nullptr;
    col_ind_ = nullptr;
    values_ = nullptr;
    num_cols_ = 0;
    num_rows_ = 0;
    nnz_ = 0;
}

CooMatrix CooMatrix::to(MemorySpace target_space, cudaStream_t stream) const
{
    CooMatrix result(num_rows_, num_cols_, nnz_, target_space);
    if (nnz_ > 0)
    {
        CHECK_CUDA(cudaMemcpyAsync(result.row_ind_, row_ind_, sizeof(index_t) * nnz_, cudaMemcpyDefault, stream));
        CHECK_CUDA(cudaMemcpyAsync(result.col_ind_, col_ind_, sizeof(index_t) * nnz_, cudaMemcpyDefault, stream));
        CHECK_CUDA(cudaMemcpyAsync(result.values_, values_, sizeof(value_t) * nnz_, cudaMemcpyDefault, stream));
    }
    if (target_space == MemorySpace::Host)
    {
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    return result;
}

void CooMatrix::print(const char *name) const
{
    std::cout << "--- " << name << " (COO: " << num_rows_ << "x" << num_cols_
              << ", nnz=" << nnz_ << ", space="
              << (mem_space_ == MemorySpace::Host ? "Host" : "Device") << ") ---" << std::endl;
    if (mem_space_ == MemorySpace::Host && values_ != nullptr)
    {
        for (int i = 0; i < nnz_; ++i)
        {
            std::cout << "(" << row_ind_[i] << ", " << col_ind_[i] << ") -> " << values_[i] << "\n";
        }
        std::cout << std::endl;
    }
}
