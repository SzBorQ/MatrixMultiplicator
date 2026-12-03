
#pragma once

#include "types.h"
#include <cuda_runtime.h>

/**
 * @brief Klasa RAII zarządzająca macierzą rzadką w formacie CSR (index_t, value_t).
 * Posiada pełną kontrolę nad cyklem życia zaalokowanej pamięci (Host lub Device).
 *
 *   row_ptr[num_rows + 1]  początek każdego wiersza w col_ind / values (row_ptr[num_rows] = nnz)
 *   col_ind[nnz]           indeks kolumny każdego niezera (w wierszu rosnąco)
 *   values[nnz]            wartości niezer
 */
class CsrMatrix
{
private:
    int num_rows_ = 0;
    int num_cols_ = 0;
    int nnz_ = 0;
    MemorySpace mem_space_ = MemorySpace::Host;

    index_t *row_ptr_ = nullptr;
    index_t *col_ind_ = nullptr;
    value_t *values_ = nullptr;

public:
    // 1. Konstruktory
    CsrMatrix() = default;
    CsrMatrix(int rows, int cols, int nnz, MemorySpace space = MemorySpace::Device);

    // 2. Destruktor (zwalnia pamięć)
    ~CsrMatrix();

    // 3. Semantyka przenoszenia (Move constructor & Move assignment)
    CsrMatrix(CsrMatrix &&other) noexcept;
    CsrMatrix &operator=(CsrMatrix &&other) noexcept;

    // 4. Blokada niejawnego kopiowania wskaźników (Rule of 5)
    CsrMatrix(const CsrMatrix &) = delete;
    CsrMatrix &operator=(const CsrMatrix &) = delete;

    // 5. Zarządzanie pamięcią
    void allocate(int rows, int cols, int nnz, MemorySpace space);
    void free();

    // Głęboka kopia do wskazanej pamięci (Host ↔ Device, także Device → Device)
    CsrMatrix to(MemorySpace target_space, cudaStream_t stream = 0) const;

    // 6. Gettery
    int num_rows() const { return num_rows_; }
    int num_cols() const { return num_cols_; }
    int nnz() const { return nnz_; }
    MemorySpace memory_space() const { return mem_space_; }

    index_t *row_ptr() { return row_ptr_; }
    const index_t *row_ptr() const { return row_ptr_; }

    index_t *col_ind() { return col_ind_; }
    const index_t *col_ind() const { return col_ind_; }

    value_t *values() { return values_; }
    const value_t *values() const { return values_; }

    // Generuje lekki widok dla kerneli CUDA
    CsrView view() const
    {
        return CsrView{num_rows_, num_cols_, nnz_, row_ptr_, col_ind_, values_};
    }

    void print(const char *name = "CSR Matrix") const;
};
