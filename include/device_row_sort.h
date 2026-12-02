#pragma once

#include "types.h"

// Sortuje pary (col, val) rosnąco po col — insertion sort (krótkie wiersze).
__device__ inline void sort_row_pairs(index_t *cols, value_t *vals, int nnz)
{
    for (int i = 1; i < nnz; ++i)
    {
        const index_t key_c = cols[i];
        const value_t key_v = vals[i];
        int j = i - 1;
        while (j >= 0 && cols[j] > key_c)
        {
            cols[j + 1] = cols[j];
            vals[j + 1] = vals[j];
            --j;
        }
        cols[j + 1] = key_c;
        vals[j + 1] = key_v;
    }
}
