#pragma once

#include "types.h"
#include "csr_matrix.h"

// ============================================================================
// Sekwencyjne (jednowątkowe) implementacje na CPU — wersja porównawcza dla GPU
// i wynik referencyjny przy sprawdzaniu poprawności.
// Wszystkie macierze i wektory muszą znajdować się w pamięci Host.
// ============================================================================

// SpMV: y = A * x
void spmv_csr_cpu(const CsrMatrix &A, const value_t *x, value_t *y);

// SpGEMM: C = A * B (algorytm Gustavsona z gęstym akumulatorem, kolumny posortowane)
CsrMatrix spgemm_csr_cpu(const CsrMatrix &A, const CsrMatrix &B);
