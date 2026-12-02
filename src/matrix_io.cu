#include "matrix_io.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
// Większe macierze są wypisywane jako lista niezer zamiast gęstej tabeli
constexpr int DENSE_PRINT_LIMIT = 32;

template <class T>
std::vector<T> parse_line(std::istream &in, const std::string &what, const std::string &path)
{
    std::string line;
    if (!std::getline(in, line))
        throw std::runtime_error(path + ": brak linii z " + what);
    std::istringstream ss(line);
    std::vector<T> out;
    T v{};
    while (ss >> v)
        out.push_back(v);
    if (!ss.eof())
        throw std::runtime_error(path + ": niepoprawna liczba w linii z " + what);
    return out;
}

void require_host(const CsrMatrix &A, const char *fn)
{
    if (A.memory_space() != MemorySpace::Host)
        throw std::invalid_argument(std::string(fn) + ": macierz musi być w pamięci Host");
}
} // namespace

CsrMatrix read_csr_txt(const std::string &path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Nie można otworzyć pliku " + path);

    const std::vector<long long> dims = parse_line<long long>(in, "wymiarami", path);
    if (dims.size() != 2 || dims[0] < 0 || dims[1] < 0 ||
        dims[0] > std::numeric_limits<int>::max() || dims[1] > std::numeric_limits<int>::max())
        throw std::runtime_error(path + ": pierwsza linia musi zawierać <wiersze> <kolumny>");
    const int rows = static_cast<int>(dims[0]);
    const int cols = static_cast<int>(dims[1]);

    const std::vector<value_t> values = parse_line<value_t>(in, "values", path);
    const std::vector<index_t> row_ptr = parse_line<index_t>(in, "row_ptr", path);
    const std::vector<index_t> col_ind = parse_line<index_t>(in, "col_ind", path);
    const int nnz = static_cast<int>(values.size());

    if (row_ptr.size() != static_cast<size_t>(rows) + 1)
        throw std::runtime_error(path + ": row_ptr musi mieć " + std::to_string(rows + 1) +
                                 " elementów");
    if (col_ind.size() != values.size())
        throw std::runtime_error(path + ": col_ind i values muszą mieć tyle samo elementów");
    if (row_ptr[0] != 0 || row_ptr[rows] != nnz)
        throw std::runtime_error(path + ": row_ptr musi zaczynać się od 0 i kończyć na nnz");
    for (int i = 0; i < rows; ++i)
        if (row_ptr[i] > row_ptr[i + 1])
            throw std::runtime_error(path + ": row_ptr musi być niemalejący");
    for (index_t c : col_ind)
        if (c < 0 || c >= cols)
            throw std::runtime_error(path + ": indeks kolumny poza zakresem");

    CsrMatrix A(rows, cols, nnz, MemorySpace::Host);
    std::copy(row_ptr.begin(), row_ptr.end(), A.row_ptr());

    // Kolumny w wierszach rosnąco (wymagane m.in. przez SpGEMM)
    std::vector<std::pair<index_t, value_t>> row;
    for (int i = 0; i < rows; ++i)
    {
        row.clear();
        for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p)
            row.emplace_back(col_ind[p], values[p]);
        std::stable_sort(row.begin(), row.end(),
                         [](const auto &a, const auto &b) { return a.first < b.first; });
        for (size_t t = 0; t < row.size(); ++t)
        {
            A.col_ind()[row_ptr[i] + t] = row[t].first;
            A.values()[row_ptr[i] + t] = row[t].second;
        }
    }
    return A;
}

void write_csr_txt(const CsrMatrix &A, const std::string &path)
{
    require_host(A, "write_csr_txt");
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("Nie można zapisać pliku " + path);

    out << A.num_rows() << ' ' << A.num_cols() << '\n';
    out << std::setprecision(std::numeric_limits<value_t>::max_digits10);
    for (int p = 0; p < A.nnz(); ++p)
        out << (p ? " " : "") << A.values()[p];
    out << '\n';
    for (int i = 0; i <= A.num_rows(); ++i)
        out << (i ? " " : "") << A.row_ptr()[i];
    out << '\n';
    for (int p = 0; p < A.nnz(); ++p)
        out << (p ? " " : "") << A.col_ind()[p];
    out << '\n';
    if (!out)
        throw std::runtime_error("Błąd zapisu do pliku " + path);
}

namespace
{
void print_csr_impl(const CsrMatrix &A, std::ostream &out)
{
    const int rows = A.num_rows();
    const int cols = A.num_cols();
    out << "Macierz " << rows << " x " << cols << ", nnz = " << A.nnz() << "\n";

    if (rows <= DENSE_PRINT_LIMIT && cols <= DENSE_PRINT_LIMIT)
    {
        constexpr int W = 11;
        out << std::setw(6) << "";
        for (int j = 0; j < cols; ++j)
            out << std::setw(W) << j;
        out << "\n" << std::fixed << std::setprecision(4);

        std::vector<value_t> dense(cols);
        std::vector<bool> present(cols);
        for (int i = 0; i < rows; ++i)
        {
            std::fill(present.begin(), present.end(), false);
            for (int p = A.row_ptr()[i]; p < A.row_ptr()[i + 1]; ++p)
            {
                dense[A.col_ind()[p]] = A.values()[p];
                present[A.col_ind()[p]] = true;
            }
            out << std::setw(6) << i;
            for (int j = 0; j < cols; ++j)
            {
                if (present[j])
                    out << std::setw(W) << dense[j];
                else
                    out << std::setw(W) << ".";
            }
            out << "\n";
        }
        return;
    }

    out << std::setprecision(6);
    for (int i = 0; i < rows; ++i)
    {
        out << "wiersz " << i << ":";
        for (int p = A.row_ptr()[i]; p < A.row_ptr()[i + 1]; ++p)
            out << "  [" << A.col_ind()[p] << "] " << A.values()[p];
        out << "\n";
    }
}
} // namespace

void print_csr(const CsrMatrix &A, std::ostream &out)
{
    require_host(A, "print_csr");
    std::ios saved_format(nullptr);
    saved_format.copyfmt(out);
    print_csr_impl(A, out);
    out.copyfmt(saved_format);
}

CsrMatrix vector_to_csr(const value_t *v, int n)
{
    CsrMatrix A(n, 1, n, MemorySpace::Host);
    for (int i = 0; i < n; ++i)
    {
        A.row_ptr()[i] = i;
        A.col_ind()[i] = 0;
        A.values()[i] = v[i];
    }
    A.row_ptr()[n] = n;
    return A;
}
