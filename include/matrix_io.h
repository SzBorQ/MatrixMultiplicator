#pragma once

#include "types.h"
#include "csr_matrix.h"
#include <ostream>
#include <string>

// ============================================================================
// Wczytywanie / zapis macierzy CSR (pamięć Host) w formacie tekstowym:
//   <liczba wierszy> <liczba kolumn>
//   <values>    (nnz liczb w jednej linii)
//   <row_ptr>   (wiersze + 1 liczb w jednej linii)
//   <col_ind>   (nnz liczb w jednej linii)
// ============================================================================

// Sprawdza poprawność struktury i sortuje kolumny w wierszach.
CsrMatrix read_csr_txt(const std::string &path);

void write_csr_txt(const CsrMatrix &A, const std::string &path);

// Format czytelny dla człowieka: gęsta tabela dla małych macierzy,
// lista niezerowych elementów w wierszach dla dużych.
void print_csr(const CsrMatrix &A, std::ostream &out);

// Wektor gęsty jako macierz CSR n x 1 (np. wynik SpMV do zapisu w formacie CSR)
CsrMatrix vector_to_csr(const value_t *v, int n);
