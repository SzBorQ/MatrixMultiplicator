#include "matrix_generator.h"
#include <algorithm>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace
{
void check_dims(int rows, int cols)
{
    if (rows < 0 || cols < 0)
        throw std::invalid_argument("Wymiary macierzy nie mogą być ujemne");
}

void check_probability(double p, const char *name)
{
    if (!(p >= 0.0 && p <= 1.0))
        throw std::invalid_argument(std::string(name) + " musi należeć do [0, 1]");
}

// Składa CSR na hoście z kolumn i wartości zebranych wierszami.
CsrMatrix build_host_csr(int rows, int cols, const std::vector<index_t> &row_ptr,
                         const std::vector<index_t> &col_ind,
                         const std::vector<value_t> &values)
{
    const int nnz = static_cast<int>(col_ind.size());
    CsrMatrix h(rows, cols, nnz, MemorySpace::Host);
    std::copy(row_ptr.begin(), row_ptr.end(), h.row_ptr());
    std::copy(col_ind.begin(), col_ind.end(), h.col_ind());
    std::copy(values.begin(), values.end(), h.values());
    return h;
}
} // namespace

CsrMatrix generate_random_sparse(int rows, int cols, double density,
                                 const GeneratorOptions &opts)
{
    check_dims(rows, cols);
    check_probability(density, "density");

    std::mt19937_64 rng(opts.seed);
    std::uniform_real_distribution<value_t> value_dist(opts.min_value, opts.max_value);
    std::binomial_distribution<int> count_dist(cols, density);

    std::vector<index_t> row_ptr(static_cast<size_t>(rows) + 1, 0);
    std::vector<index_t> col_ind;
    std::vector<value_t> values;
    col_ind.reserve(static_cast<size_t>(static_cast<double>(rows) * cols * density * 1.1) + 16);
    values.reserve(col_ind.capacity());

    std::vector<index_t> row_cols;
    std::unordered_set<index_t> chosen;

    for (int i = 0; i < rows; ++i)
    {
        // Liczba niezer w wierszu ~ Binomial(cols, density) — rozkład identyczny jak
        // przy niezależnym losowaniu każdego elementu, ale bez pętli po wszystkich cols.
        const int k = cols > 0 ? count_dist(rng) : 0;

        // Algorytm Floyda: k różnych kolumn z [0, cols) w O(k).
        chosen.clear();
        for (int j = cols - k; j < cols; ++j)
        {
            const index_t t = std::uniform_int_distribution<index_t>(0, j)(rng);
            chosen.insert(chosen.count(t) ? j : t);
        }

        row_cols.assign(chosen.begin(), chosen.end());
        std::sort(row_cols.begin(), row_cols.end());

        for (index_t c : row_cols)
        {
            col_ind.push_back(c);
            values.push_back(value_dist(rng));
        }
        row_ptr[i + 1] = static_cast<index_t>(col_ind.size());
    }

    return build_host_csr(rows, cols, row_ptr, col_ind, values);
}

CsrMatrix generate_banded(int rows, int cols, int lower_bw, int upper_bw,
                          double band_density, const GeneratorOptions &opts)
{
    check_dims(rows, cols);
    check_probability(band_density, "band_density");
    if (lower_bw < 0 || upper_bw < 0)
        throw std::invalid_argument("Szerokości pasma nie mogą być ujemne");

    std::mt19937_64 rng(opts.seed);
    std::uniform_real_distribution<value_t> value_dist(opts.min_value, opts.max_value);
    std::bernoulli_distribution keep(band_density);
    const bool full_band = band_density >= 1.0;

    std::vector<index_t> row_ptr(static_cast<size_t>(rows) + 1, 0);
    std::vector<index_t> col_ind;
    std::vector<value_t> values;
    const size_t band_width = static_cast<size_t>(lower_bw) + upper_bw + 1;
    col_ind.reserve(static_cast<size_t>(rows) * std::min(band_width, static_cast<size_t>(cols)));
    values.reserve(col_ind.capacity());

    for (int i = 0; i < rows; ++i)
    {
        const long long j_begin = std::max(0LL, static_cast<long long>(i) - lower_bw);
        const long long j_end = std::min(static_cast<long long>(cols) - 1,
                                         static_cast<long long>(i) + upper_bw);

        for (long long j = j_begin; j <= j_end; ++j)
        {
            if (full_band || keep(rng))
            {
                col_ind.push_back(static_cast<index_t>(j));
                values.push_back(value_dist(rng));
            }
        }
        row_ptr[i + 1] = static_cast<index_t>(col_ind.size());
    }

    return build_host_csr(rows, cols, row_ptr, col_ind, values);
}

CsrMatrix generate_banded(int rows, int cols, int bandwidth, double band_density,
                          const GeneratorOptions &opts)
{
    return generate_banded(rows, cols, bandwidth, bandwidth, band_density, opts);
}
