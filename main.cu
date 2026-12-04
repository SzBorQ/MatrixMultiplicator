// ============================================================================
// matrix_mult — a single computation selected by command-line flags:
//   generate / load matrices -> selected implementations -> timings (+ error)
//   -> optionally save and print the result.
//
//   SpMV:   y = A * x
//   SpGEMM: C = A * B
//   All matrices are stored in CSR format.
//
// Implementations: cpu (sequential), gpu (custom kernels), cusparse.
// ============================================================================

#include "cpu_reference.h"
#include "cuda_utils.h"
#include "cusparse_wrappers.h"
#include "matrix_generator.h"
#include "matrix_io.h"
#include "spgemm.h"
#include "spmv.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{

// Mixed error |got - ref| / max(1, |ref|); differences come only from summation order
constexpr double TOLERANCE = 1e-9;

struct Args
{
    std::string op;     // spmv | spgemm
    std::string matrix; // random | banded | file (loaded via --input)
    int n = 0;          // for a matrix from file: number of rows of A
    std::string input_a;
    std::string input_b;
    std::string input_x; // x vector for SpMV (n x 1 matrix); random by default
    std::string output;
    std::string print;  // "-" = stdout
    double density = -1.0;
    int bandwidth = -1;
    std::vector<std::string> impls = {"cpu", "gpu", "cusparse"};
    int reps = 10;
    uint64_t seed = 42;
    bool verify = false;
    std::string csv;
    long long nnz_a = 0; // filled in once the matrix is created
};

void print_usage()
{
    std::cout
        << "Usage:\n"
        << "  matrix_mult --op spmv|spgemm --matrix random|banded --n N\n"
        << "              (--density D | --bandwidth B) [options]\n"
        << "  matrix_mult --op spmv|spgemm --input A.txt [--input-b B.txt] [options]\n\n"
        << "  --op spmv|spgemm       operation (everything in CSR format)\n"
        << "  --matrix random|banded random or banded matrix of size N x N\n"
        << "  --density D            density of the random matrix, 0 < D <= 1\n"
        << "  --bandwidth B          bandwidth of the banded matrix (|i - j| <= B)\n"
        << "  --input FILE           load matrix A from a CSR .txt file instead of generating it\n"
        << "  --input-b FILE         matrix B for SpGEMM (default: B = A)\n"
        << "  --input-x FILE         x vector for SpMV as an n x 1 CSR matrix (default: random)\n"
        << "  --output FILE          save the result (C, or y as an n x 1 matrix) as CSR .txt\n"
        << "  --print FILE|-         pretty-print the result to a file or stdout (-)\n"
        << "  --impl cpu,gpu,cusparse implementations to run (default: all)\n"
        << "  --reps R               number of timed repetitions (default: 10)\n"
        << "  --verify               check results against the CPU reference\n"
        << "  --seed S               random generator seed (default: 42)\n"
        << "  --csv FILE             append results to a CSV file\n\n"
        << "Examples:\n"
        << "  matrix_mult --op spmv --matrix random --n 50000 --density 0.001 --verify\n"
        << "  matrix_mult --op spmv --matrix banded --n 500000 --bandwidth 4 --impl gpu,cusparse\n"
        << "  matrix_mult --op spgemm --matrix random --n 4096 --density 0.005 --verify\n"
        << "  matrix_mult --op spgemm --input A.txt --input-b B.txt --impl gpu --output C.txt "
           "--print -\n\n"
        << "CSR .txt file format:\n"
        << "  <rows> <cols>\n"
        << "  <values>\n"
        << "  <row_ptr>\n"
        << "  <col_ind>\n";
}

std::vector<std::string> split(const std::string &text)
{
    std::vector<std::string> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty())
            out.push_back(item);
    return out;
}

bool has(const std::vector<std::string> &list, const std::string &item)
{
    return std::find(list.begin(), list.end(), item) != list.end();
}

Args parse_args(int argc, char **argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        const std::string flag = argv[i];
        if (flag == "--verify")
        {
            a.verify = true;
            continue;
        }
        if (i + 1 >= argc)
            throw std::invalid_argument("Missing value for " + flag);
        const std::string value = argv[++i];

        if (flag == "--op")
            a.op = value;
        else if (flag == "--matrix")
            a.matrix = value;
        else if (flag == "--n")
            a.n = std::stoi(value);
        else if (flag == "--density")
            a.density = std::stod(value);
        else if (flag == "--bandwidth")
            a.bandwidth = std::stoi(value);
        else if (flag == "--impl")
            a.impls = split(value);
        else if (flag == "--reps")
            a.reps = std::stoi(value);
        else if (flag == "--seed")
            a.seed = std::stoull(value);
        else if (flag == "--csv")
            a.csv = value;
        else if (flag == "--input")
            a.input_a = value;
        else if (flag == "--input-b")
            a.input_b = value;
        else if (flag == "--input-x")
            a.input_x = value;
        else if (flag == "--output")
            a.output = value;
        else if (flag == "--print")
            a.print = value;
        else
            throw std::invalid_argument("Unknown option: " + flag);
    }

    if (a.op != "spmv" && a.op != "spgemm")
        throw std::invalid_argument("--op must be: spmv | spgemm");
    if (!a.input_x.empty() && a.op != "spmv")
        throw std::invalid_argument("--input-x requires --op spmv");
    if (!a.input_b.empty() && (a.input_a.empty() || a.op != "spgemm"))
        throw std::invalid_argument("--input-b requires --op spgemm and --input");
    if (!a.input_a.empty())
    {
        if (!a.matrix.empty() || a.n != 0 || a.density >= 0.0 || a.bandwidth >= 0)
            throw std::invalid_argument(
                "--input cannot be combined with --matrix, --n, --density or --bandwidth");
        a.matrix = "file";
    }
    else
    {
        if (a.matrix != "random" && a.matrix != "banded")
            throw std::invalid_argument("--matrix must be: random | banded (or use --input)");
        if (a.n <= 0)
            throw std::invalid_argument("--n must be positive");
        if (a.matrix == "random" && !(a.density > 0.0 && a.density <= 1.0))
            throw std::invalid_argument("random matrix requires --density in (0, 1]");
        if (a.matrix == "banded" && a.bandwidth < 0)
            throw std::invalid_argument("banded matrix requires --bandwidth >= 0");
    }
    if (a.reps <= 0)
        throw std::invalid_argument("--reps must be positive");

    if (a.impls.empty())
        throw std::invalid_argument("--impl requires at least one implementation");
    for (const std::string &impl : a.impls)
        if (impl != "cpu" && impl != "gpu" && impl != "cusparse")
            throw std::invalid_argument("Unknown implementation: " + impl);
    return a;
}

// One result line: to stdout and (optionally) to CSV. flops <= 0 / err < 0 -> no value.
void report(const Args &a, const std::string &impl,
            const std::string &stage, double ms, double flops = 0.0, double err = -1.0)
{
    std::cout << "  " << std::left << std::setw(12) << ("[" + impl + "]")
              << std::setw(36) << stage << std::right << std::setw(12) << std::fixed
              << std::setprecision(3) << ms << " ms";
    if (flops > 0.0)
        std::cout << std::setw(10) << std::setprecision(2) << flops / (ms * 1e6) << " GFLOP/s";
    if (err >= 0.0)
    {
        std::cout << "   error ";
        if (std::isinf(err))
            std::cout << "structure mismatch";
        else
            std::cout << std::scientific << std::setprecision(1) << err << std::fixed;
        std::cout << (err <= TOLERANCE ? " OK" : " FAIL");
    }
    std::cout << "\n";

    if (a.csv.empty())
        return;
    const bool new_file = !std::ifstream(a.csv).good();
    std::ofstream out(a.csv, std::ios::app);
    if (new_file)
        out << "operation,matrix,n,density,bandwidth,nnz_A,implementation,stage,"
               "time_ms,gflops,error\n";
    out << std::setprecision(10) << a.op << ',' << a.matrix << ',' << a.n << ',';
    if (a.matrix == "random")
        out << a.density << ",,";
    else if (a.matrix == "banded")
        out << ',' << a.bandwidth << ',';
    else
        out << ",,";
    out << a.nnz_a << ',' << impl << ",\"" << stage << "\"," << ms << ',';
    if (flops > 0.0)
        out << flops / (ms * 1e6);
    out << ',';
    if (err >= 0.0)
        out << err;
    out << '\n';
}

CsrMatrix generate(const Args &a, uint64_t seed)
{
    GeneratorOptions gen;
    gen.seed = seed;
    if (a.matrix == "random")
        return generate_random_sparse(a.n, a.n, a.density, gen);
    return generate_banded(a.n, a.n, a.bandwidth, 1.0, gen);
}

std::vector<value_t> random_vector(int n, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<value_t> dist(-1.0, 1.0);
    std::vector<value_t> v(n);
    for (value_t &e : v)
        e = dist(rng);
    return v;
}

// Vector stored as an n x 1 CSR matrix (missing entries = 0)
std::vector<value_t> read_vector(const std::string &path, int n)
{
    const CsrMatrix v = read_csr_txt(path);
    if (v.num_cols() != 1 || v.num_rows() != n)
        throw std::invalid_argument(path + ": vector x must have dimension " + std::to_string(n) +
                                    " x 1");
    std::vector<value_t> x(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int p = v.row_ptr()[i]; p < v.row_ptr()[i + 1]; ++p)
            x[i] += v.values()[p];
    return x;
}

double vector_error(const std::vector<value_t> &got, const std::vector<value_t> &ref)
{
    double err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i)
        err = std::max(err, std::fabs(got[i] - ref[i]) / std::max(1.0, std::fabs(ref[i])));
    return err;
}

// Compares host CSR matrices (order within a row does not matter);
// returns +inf on structural mismatch.
double csr_error(const CsrMatrix &got, const CsrMatrix &ref)
{
    const double MISMATCH = std::numeric_limits<double>::infinity();
    if (got.num_rows() != ref.num_rows() || got.nnz() != ref.nnz())
        return MISMATCH;

    double err = 0.0;
    std::vector<std::pair<index_t, value_t>> g, r;
    for (int i = 0; i < ref.num_rows(); ++i)
    {
        if (got.row_ptr()[i + 1] != ref.row_ptr()[i + 1])
            return MISMATCH;
        g.clear();
        r.clear();
        for (int p = got.row_ptr()[i]; p < got.row_ptr()[i + 1]; ++p)
            g.emplace_back(got.col_ind()[p], got.values()[p]);
        for (int p = ref.row_ptr()[i]; p < ref.row_ptr()[i + 1]; ++p)
            r.emplace_back(ref.col_ind()[p], ref.values()[p]);
        std::sort(g.begin(), g.end());
        std::sort(r.begin(), r.end());
        for (size_t t = 0; t < g.size(); ++t)
        {
            if (g[t].first != r[t].first)
                return MISMATCH;
            err = std::max(err, std::fabs(g[t].second - r[t].second) /
                                    std::max(1.0, std::fabs(r[t].second)));
        }
    }
    return err;
}

// ----------------------------------------------------------------------------
// SpMV
// ----------------------------------------------------------------------------
bool wants_result(const Args &a)
{
    return !a.output.empty() || !a.print.empty();
}

// Returns vector y (the CPU result, or the first GPU implementation's if CPU was not run)
std::vector<value_t> bench_spmv(const Args &a, const CsrMatrix &h_A)
{
    const std::vector<value_t> x = a.input_x.empty()
                                       ? random_vector(h_A.num_cols(), a.seed + 1000)
                                       : read_vector(a.input_x, h_A.num_cols());
    const double flops = 2.0 * a.nnz_a;
    std::vector<value_t> y(h_A.num_rows());
    std::vector<value_t> result;

    std::vector<value_t> ref;
    if (a.verify)
    {
        ref.resize(h_A.num_rows());
        spmv_csr_cpu(h_A, x.data(), ref.data());
    }

    // --- CPU ---
    if (has(a.impls, "cpu"))
    {
        double total = 0.0;
        for (int r = 0; r < a.reps; ++r)
        {
            HostTimer t;
            spmv_csr_cpu(h_A, x.data(), y.data());
            total += t.stop_ms();
        }
        report(a, "cpu", "spmv", total / a.reps, flops, a.verify ? vector_error(y, ref) : -1.0);
        result = y;
    }

    if (!has(a.impls, "gpu") && !has(a.impls, "cusparse"))
        return result;

    CHECK_CUDA(cudaFree(nullptr)); // initialize the CUDA context outside of timed regions

    const size_t y_bytes = y.size() * sizeof(value_t);
    CudaTimer ct;
    ct.start();
    CsrMatrix d_A = h_A.to(MemorySpace::Device);
    value_t *d_x = nullptr;
    value_t *d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, x.size() * sizeof(value_t)));
    CHECK_CUDA(cudaMalloc(&d_y, y_bytes));
    CHECK_CUDA(cudaMemcpy(d_x, x.data(), x.size() * sizeof(value_t), cudaMemcpyHostToDevice));
    report(a, "gpu", "copy H2D A + x", ct.stop());

    // --- GPU: custom kernel ---
    if (has(a.impls, "gpu"))
    {
        // First call: warm-up + result for verification
        spmv_csr(d_A, d_x, d_y);
        ct.start();
        CHECK_CUDA(cudaMemcpy(y.data(), d_y, y_bytes, cudaMemcpyDeviceToHost));
        report(a, "gpu", "copy D2H y", ct.stop());

        double total = 0.0;
        for (int r = 0; r < a.reps; ++r)
        {
            ct.start();
            spmv_csr(d_A, d_x, d_y);
            total += ct.stop();
        }
        report(a, "gpu", "spmv", total / a.reps, flops, a.verify ? vector_error(y, ref) : -1.0);
        if (result.empty())
            result = y;
    }

    // --- cuSPARSE ---
    if (has(a.impls, "cusparse"))
    {
        cusparseHandle_t handle = nullptr;
        CHECK_CUSPARSE(cusparseCreate(&handle));
        cusparse_spmv(handle, d_A, d_x, d_y);
        CHECK_CUDA(cudaMemcpy(y.data(), d_y, y_bytes, cudaMemcpyDeviceToHost));

        double setup = 0.0, compute = 0.0;
        for (int r = 0; r < a.reps; ++r)
        {
            CusparseSpmvTimes t;
            cusparse_spmv(handle, d_A, d_x, d_y, &t);
            setup += t.setup_ms;
            compute += t.spmv_ms;
        }
        report(a, "cusparse", "setup (descriptors, buffer)", setup / a.reps);
        report(a, "cusparse", "spmv", compute / a.reps, flops,
               a.verify ? vector_error(y, ref) : -1.0);
        if (result.empty())
            result = y;
        cusparseDestroy(handle);
    }

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    return result;
}

// ----------------------------------------------------------------------------
// SpGEMM (CSR)
// ----------------------------------------------------------------------------
// Returns matrix C on the host (the CPU result, or the first GPU implementation's if CPU was not run)
CsrMatrix bench_spgemm(const Args &a, const CsrMatrix &h_A, const CsrMatrix &h_B)
{
    long long products = 0;
    for (int p = 0; p < h_A.nnz(); ++p)
    {
        const int k = h_A.col_ind()[p];
        products += h_B.row_ptr()[k + 1] - h_B.row_ptr()[k];
    }
    const double flops = 2.0 * static_cast<double>(products);
    std::cout << "  products a_ik * b_kj: " << products << "\n";

    // --- CPU (single run); the result also serves as the verification reference ---
    CsrMatrix ref;
    if (has(a.impls, "cpu"))
    {
        HostTimer t;
        ref = spgemm_csr_cpu(h_A, h_B);
        report(a, "cpu", "spgemm (1 run)", t.stop_ms(), flops);
    }
    else if (a.verify)
    {
        ref = spgemm_csr_cpu(h_A, h_B);
    }
    if (ref.row_ptr() != nullptr)
        std::cout << "  nnz(C) = " << ref.nnz() << "\n";

    if (!has(a.impls, "gpu") && !has(a.impls, "cusparse"))
        return ref;

    CsrMatrix result; // GPU result, used when CPU was not run

    CHECK_CUDA(cudaFree(nullptr)); // initialize the CUDA context outside of timed regions
    CudaTimer ct;
    ct.start();
    const CsrMatrix d_A = h_A.to(MemorySpace::Device);
    const CsrMatrix d_B = h_B.to(MemorySpace::Device);
    report(a, "gpu", "copy H2D A + B", ct.stop());

    // --- Custom implementation ---
    if (has(a.impls, "gpu"))
    {
        double err = -1.0;
        {
            // First call: warm-up + result for verification
            const CsrMatrix d_C = spgemm_csr(d_A, d_B);
            ct.start();
            CsrMatrix h_C = d_C.to(MemorySpace::Host);
            report(a, "gpu", "copy D2H C", ct.stop());
            if (a.verify)
                err = csr_error(h_C, ref);
            result = std::move(h_C);
        }

        SpgemmTimes sum;
        for (int r = 0; r < a.reps; ++r)
        {
            SpgemmTimes t;
            const CsrMatrix d_C = spgemm_csr(d_A, d_B, 0, &t);
            sum.setup_ms += t.setup_ms;
            sum.symbolic_ms += t.symbolic_ms;
            sum.scan_ms += t.scan_ms;
            sum.alloc_ms += t.alloc_ms;
            sum.numeric_ms += t.numeric_ms;
        }
        report(a, "gpu", "row analysis", sum.setup_ms / a.reps);
        report(a, "gpu", "symbolic phase", sum.symbolic_ms / a.reps);
        report(a, "gpu", "prefix sum (row_ptr, nnz)", sum.scan_ms / a.reps);
        report(a, "gpu", "allocate C", sum.alloc_ms / a.reps);
        report(a, "gpu", "numeric phase + sorting", sum.numeric_ms / a.reps);
        report(a, "gpu", "spgemm (total)", sum.total_ms() / a.reps, flops, err);
    }

    // --- cuSPARSE ---
    if (has(a.impls, "cusparse"))
    {
        cusparseHandle_t handle = nullptr;
        CHECK_CUSPARSE(cusparseCreate(&handle));

        double err = -1.0;
        {
            const CsrMatrix d_C = cusparse_spgemm(handle, d_A, d_B);
            if (a.verify || (wants_result(a) && result.row_ptr() == nullptr))
            {
                CsrMatrix h_C = d_C.to(MemorySpace::Host);
                if (a.verify)
                    err = csr_error(h_C, ref);
                if (result.row_ptr() == nullptr)
                    result = std::move(h_C);
            }
        }

        CusparseSpgemmTimes sum;
        for (int r = 0; r < a.reps; ++r)
        {
            CusparseSpgemmTimes t;
            const CsrMatrix d_C = cusparse_spgemm(handle, d_A, d_B, &t);
            sum.setup_ms += t.setup_ms;
            sum.work_estimation_ms += t.work_estimation_ms;
            sum.compute_ms += t.compute_ms;
            sum.copy_ms += t.copy_ms;
        }
        report(a, "cusparse", "descriptors", sum.setup_ms / a.reps);
        report(a, "cusparse", "workEstimation", sum.work_estimation_ms / a.reps);
        report(a, "cusparse", "compute", sum.compute_ms / a.reps);
        report(a, "cusparse", "allocate C + copy", sum.copy_ms / a.reps);
        report(a, "cusparse", "spgemm (total)", sum.total_ms() / a.reps, flops, err);

        cusparseDestroy(handle);
    }
    return has(a.impls, "cpu") ? std::move(ref) : std::move(result);
}
} // namespace

int main(int argc, char **argv)
{
    if (argc == 1 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")
    {
        print_usage();
        return 0;
    }

    try
    {
        Args a = parse_args(argc, argv);
        const bool from_file = a.matrix == "file";

        // 1. Input data: generated or loaded from file
        HostTimer t;
        const CsrMatrix h_A = from_file ? read_csr_txt(a.input_a) : generate(a, a.seed);
        CsrMatrix h_B;
        if (a.op == "spgemm")
        {
            if (!from_file)
                h_B = generate(a, a.seed + 1);
            else
                h_B = read_csr_txt(a.input_b.empty() ? a.input_a : a.input_b);
        }
        const double input_ms = t.stop_ms();

        if (a.op == "spgemm" && h_A.num_cols() != h_B.num_rows())
            throw std::invalid_argument("SpGEMM: number of columns of A must equal number of rows of B");
        if (from_file)
            a.n = h_A.num_rows();
        a.nnz_a = h_A.nnz();

        std::cout << (a.op == "spmv" ? "SpMV" : "SpGEMM") << " | ";
        if (a.matrix == "random")
            std::cout << "random " << a.n << "x" << a.n << ", density " << a.density;
        else if (a.matrix == "banded")
            std::cout << "banded " << a.n << "x" << a.n << ", bandwidth " << a.bandwidth;
        else
            std::cout << "from file " << a.input_a << " (" << h_A.num_rows() << "x"
                      << h_A.num_cols() << ")";
        std::cout << " | repetitions: " << a.reps << "\n  nnz(A) = " << h_A.nnz();
        if (a.op == "spgemm")
            std::cout << ", nnz(B) = " << h_B.nnz();
        std::cout << "\n";
        report(a, "cpu", from_file ? "load from file" : "generate matrices",
               input_ms);

        // 2. Benchmark the selected implementations
        CsrMatrix result;
        if (a.op == "spmv")
        {
            const std::vector<value_t> y = bench_spmv(a, h_A);
            result = vector_to_csr(y.data(), static_cast<int>(y.size()));
        }
        else
        {
            result = bench_spgemm(a, h_A, h_B);
        }

        // 3. Save / print the result
        if (!a.output.empty())
        {
            HostTimer w;
            write_csr_txt(result, a.output);
            report(a, "cpu", "write result to file", w.stop_ms());
        }
        if (a.print == "-")
        {
            print_csr(result, std::cout);
        }
        else if (!a.print.empty())
        {
            std::ofstream out(a.print);
            if (!out)
                throw std::runtime_error("Cannot write file " + a.print);
            print_csr(result, out);
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
