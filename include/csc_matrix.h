#pragma once

#include "types.h"
#include <cuda_runtime.h>

/**
 * @brief Klasa RAII zarządzająca macierzą rzadką w formacie CSC (int, float).
 */
class CscMatrix {
private:
    int num_rows_ = 0;
    int num_cols_ = 0;
    int nnz_ = 0;
    MemorySpace mem_space_ = MemorySpace::Host;

    index_t* col_ptr_ = nullptr; // rozmiar: num_cols + 1
    index_t* row_ind_ = nullptr; // rozmiar: nnz
    value_t* values_  = nullptr; // rozmiar: nnz

public:
    // 1. Konstruktory
    CscMatrix() = default;
    CscMatrix(int rows, int cols, int nnz, MemorySpace space = MemorySpace::Device);

    // 2. Destruktor
    ~CscMatrix();

    // 3. Semantyka przenoszenia (Rule of 5)
    CscMatrix(CscMatrix&& other) noexcept;
    CscMatrix& operator=(CscMatrix&& other) noexcept;

    // 4. Blokada niejawnego kopiowania
    CscMatrix(const CscMatrix&) = delete;
    CscMatrix& operator=(const CscMatrix&) = delete;

    // 5. Zarządzanie pamięcią (do Twojej samodzielnej implementacji)
    void allocate(int rows, int cols, int nnz, MemorySpace space);
    void free();

    CscMatrix to(MemorySpace target_space, cudaStream_t stream = 0) const;

    // 6. Gettery
    int num_rows() const { return num_rows_; }
    int num_cols() const { return num_cols_; }
    int nnz() const { return nnz_; }
    MemorySpace memory_space() const { return mem_space_; }

    index_t* col_ptr() { return col_ptr_; }
    const index_t* col_ptr() const { return col_ptr_; }

    index_t* row_ind() { return row_ind_; }
    const index_t* row_ind() const { return row_ind_; }

    value_t* values() { return values_; }
    const value_t* values() const { return values_; }

    CscView view() const {
        return CscView{num_rows_, num_cols_, nnz_, col_ptr_, row_ind_, values_};
    }

    void print(const char* name = "CSC Matrix") const;
};
