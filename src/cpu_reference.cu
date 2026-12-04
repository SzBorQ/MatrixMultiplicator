#include "cpu_reference.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
template <class Matrix>
void require_host(const Matrix &A, const char *fn)
{
    if (A.memory_space() != MemorySpace::Host)
        throw std::invalid_argument(std::string(fn) + ": matrix must be in Host memory");
}
} // namespace

void spmv_csr_cpu(const CsrMatrix &A, const value_t *x, value_t *y)
{
    require_host(A, "spmv_csr_cpu");
    const index_t *row_ptr = A.row_ptr();
    const index_t *col_ind = A.col_ind();
    const value_t *values = A.values();

    for (int i = 0; i < A.num_rows(); ++i)
    {
        value_t sum = 0.0;
        for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p)
            sum += values[p] * x[col_ind[p]];
        y[i] = sum;
    }
}

CsrMatrix spgemm_csr_cpu(const CsrMatrix &A, const CsrMatrix &B)
{
    require_host(A, "spgemm_csr_cpu");
    require_host(B, "spgemm_csr_cpu");
    if (A.num_cols() != B.num_rows())
        throw std::invalid_argument("spgemm_csr_cpu: incompatible matrix dimensions");

    const int m = A.num_rows();
    const int n = B.num_cols();

    std::vector<index_t> row_ptr(static_cast<size_t>(m) + 1, 0);
    std::vector<index_t> col_ind;
    std::vector<value_t> values;

    // Dense accumulator: marker[j] == i means column j has already appeared in row i
    std::vector<index_t> marker(n, -1);
    std::vector<value_t> acc(n, 0.0);
    std::vector<index_t> row_cols;

    for (int i = 0; i < m; ++i)
    {
        row_cols.clear();
        for (int p = A.row_ptr()[i]; p < A.row_ptr()[i + 1]; ++p)
        {
            const int k = A.col_ind()[p];
            const value_t a_ik = A.values()[p];
            for (int q = B.row_ptr()[k]; q < B.row_ptr()[k + 1]; ++q)
            {
                const int j = B.col_ind()[q];
                if (marker[j] != i)
                {
                    marker[j] = i;
                    acc[j] = a_ik * B.values()[q];
                    row_cols.push_back(j);
                }
                else
                {
                    acc[j] += a_ik * B.values()[q];
                }
            }
        }

        std::sort(row_cols.begin(), row_cols.end());
        for (index_t j : row_cols)
        {
            col_ind.push_back(j);
            values.push_back(acc[j]);
        }
        row_ptr[i + 1] = static_cast<index_t>(col_ind.size());
    }

    CsrMatrix C(m, n, static_cast<int>(col_ind.size()), MemorySpace::Host);
    std::copy(row_ptr.begin(), row_ptr.end(), C.row_ptr());
    std::copy(col_ind.begin(), col_ind.end(), C.col_ind());
    std::copy(values.begin(), values.end(), C.values());
    return C;
}
