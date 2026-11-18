#pragma once

#include "types.h"
#include <cuda_runtime.h>

/**
 * @brief Klasa RAII zarządzająca macierzą rzadką w formacie COO (int, float).
 */
class CooMatrix
{
private:
    int num_rows_ = 0;
    int num_cols_ = 0;
    int nnz_ = 0;
    MemorySpace mem_space_ = MemorySpace::Host;

    index_t *row_ind_ = nullptr; // rozmiar: nnz
    index_t *col_ind_ = nullptr; // rozmiar: nnz
    value_t *values_ = nullptr;  // rozmiar: nnz

public:
    CooMatrix() = default;
    CooMatrix(int rows, int cols, int nnz, MemorySpace space = MemorySpace::Device);

    ~CooMatrix();

    CooMatrix(CooMatrix &&other) noexcept;
    CooMatrix &operator=(CooMatrix &&other) noexcept;

    CooMatrix(const CooMatrix &) = delete;
    CooMatrix &operator=(const CooMatrix &) = delete;

    void allocate(int rows, int cols, int nnz, MemorySpace space);
    void free();

    CooMatrix to(MemorySpace target_space, cudaStream_t stream = 0) const;

    // 6. Gettery
    int num_rows() const { return num_rows_; }
    int num_cols() const { return num_cols_; }
    int nnz() const { return nnz_; }
    MemorySpace memory_space() const { return mem_space_; }

    index_t *row_ind() { return row_ind_; }
    const index_t *row_ind() const { return row_ind_; }

    index_t *col_ind() { return col_ind_; }
    const index_t *col_ind() const { return col_ind_; }

    value_t *values() { return values_; }
    const value_t *values() const { return values_; }

    CooView view() const
    {
        return CooView{num_rows_, num_cols_, nnz_, row_ind_, col_ind_, values_};
    }

    void print(const char *name = "COO Matrix") const;
};
