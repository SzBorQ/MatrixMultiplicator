#pragma once

#include "types.h"
#include "csr_matrix.h"
#include <ostream>
#include <string>

// ============================================================================
// Reading / writing CSR matrices (Host memory) in a plain-text format:
//   <rows> <cols>
//   <values>    (nnz numbers on one line)
//   <row_ptr>   (rows + 1 numbers on one line)
//   <col_ind>   (nnz numbers on one line)
// ============================================================================

// Validates the structure and sorts columns within each row.
CsrMatrix read_csr_txt(const std::string &path);

void write_csr_txt(const CsrMatrix &A, const std::string &path);

// Human-readable output: a dense table for small matrices,
// a per-row list of nonzeros for large ones.
void print_csr(const CsrMatrix &A, std::ostream &out);

// Dense vector as an n x 1 CSR matrix (e.g. to save the SpMV result in CSR format)
CsrMatrix vector_to_csr(const value_t *v, int n);
