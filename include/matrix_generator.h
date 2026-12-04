#pragma once

#include "types.h"
#include "csr_matrix.h"
#include <cstdint>

// ============================================================================
// Synthetic sparse matrix generators (result: CsrMatrix in Host memory).
// For the GPU: generate_...(...).to(MemorySpace::Device).
// Columns in every row are sorted ascending, without duplicates.
// ============================================================================

struct GeneratorOptions
{
    uint64_t seed = 42;
    value_t min_value = -1.0;
    value_t max_value = 1.0;
};

/**
 * @brief Uniform random sparsity: each entry (i, j) is nonzero independently
 *        with probability density (expected nnz = rows * cols * density).
 */
CsrMatrix generate_random_sparse(int rows, int cols, double density,
                                 const GeneratorOptions &opts = {});

/**
 * @brief Banded matrix with lower bandwidth lower_bw and upper bandwidth upper_bw:
 *        a_ij = 0 for j < i - lower_bw or j > i + upper_bw.
 *        band_density = 1.0 -> fully populated band; < 1.0 -> each band entry
 *        is nonzero with that probability.
 *        lower_bw = upper_bw = 0 -> diagonal, 1 and 1 -> tridiagonal.
 */
CsrMatrix generate_banded(int rows, int cols, int lower_bw, int upper_bw,
                          double band_density = 1.0,
                          const GeneratorOptions &opts = {});

/**
 * @brief Symmetric band: |i - j| <= bandwidth.
 */
CsrMatrix generate_banded(int rows, int cols, int bandwidth,
                          double band_density = 1.0,
                          const GeneratorOptions &opts = {});
