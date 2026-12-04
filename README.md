# MatrixMultiplicator — Sparse Matrix Kernels in CUDA

GPU implementations of the two core sparse linear-algebra operations, written from scratch in CUDA C++ and benchmarked against a sequential CPU baseline and NVIDIA's **cuSPARSE** library:

- **SpMV** — sparse matrix × dense vector, `y = A · x`
- **SpGEMM** — sparse matrix × sparse matrix, `C = A · B`

All matrices use the **CSR** (Compressed Sparse Row) format. The project includes a command-line benchmark tool that generates or loads matrices, runs selected implementations, reports per-stage timings and GFLOP/s, and verifies results against the CPU reference.

## Highlights

- **Warp-per-row SpMV** with coalesced loads, read-only cache (`__ldg`) for the irregular `x` accesses and a register-only warp-shuffle reduction.
- **Hash-based Gustavson SpGEMM** with separate symbolic and numeric phases, one warp per output row:
  - per-row hash tables in **shared memory**, with automatic fallback to a bounded **global-memory workspace** for long rows,
  - tight per-row nnz upper bounds (`min(#products, column span)`), so banded matrices stay entirely in shared memory,
  - lock-free insertion with `atomicCAS` / `atomicAdd` and linear probing,
  - `thrust` prefix sum for `row_ptr` and `cub::DeviceSegmentedSort` to produce sorted CSR output.
- **Zero-copy cuSPARSE integration** — the CSR layout matches what cuSPARSE expects, so its descriptors wrap the same device buffers.
- **RAII memory management** — a move-only `CsrMatrix` class owning host or device memory, with deep copies via `to(MemorySpace)`.
- **Detailed profiling** — CUDA-event and wall-clock timers for H2D/D2H transfers and every algorithm stage, with optional CSV output for further analysis.
- **Correctness checks** — every GPU result can be compared against a CPU reference (mixed relative/absolute error, tolerance `1e-9`).

## Algorithms

### SpMV (`src/spmv_csr.cu`)

Each row is processed by one warp. Lane `l` accumulates elements `l, l+32, l+64, …` of the row, so consecutive lanes read consecutive `values`/`col_ind` entries (coalesced). The 32 partial sums are then reduced in 5 `__shfl_down_sync` steps, and lane 0 writes `y[row]`. A grid-stride loop keeps the kernel correct for any grid size.

### SpGEMM (`src/spgemm.cu`)

Gustavson's row-wise formulation: `C[i,:] = Σ_k A[i,k] · B[k,:]`.

| Stage | What happens |
|---|---|
| 1. Analysis | One thread per row computes an upper bound on `nnz(C[i,:])`, which sizes that row's hash table. |
| 2. Symbolic | One warp per row inserts the column indices into the hash table and counts distinct columns. |
| 3. Scan | Exclusive prefix sum over row counts → `row_ptr` and `nnz(C)`. |
| 4. Allocate | Exact-size allocation of the output matrix. |
| 5. Numeric | Same warp-per-row pass, now accumulating `A[i,k]·B[k,j]` in the table; rows are then sorted by column with a segmented sort. |

Hash tables use open addressing with a multiplicative hash and are kept at ≤ 50% load. Tables up to 256 slots live in shared memory; larger rows use a slice of a global workspace capped at 1 GiB, which in turn limits how many warps run concurrently.

### Baselines

- **CPU** (`src/cpu_reference.cu`): sequential SpMV and Gustavson SpGEMM with a dense accumulator.
- **cuSPARSE** (`src/cusparse_wrappers.cu`): `cusparseSpMV` and the `cusparseSpGEMM_workEstimation / compute / copy` pipeline, each stage timed separately.

## Project structure

```text
MatrixMultiplicator/
├── CMakeLists.txt
├── main.cu                    # Benchmark CLI
├── include/
│   ├── types.h                # index_t, value_t, MemorySpace, CsrView
│   ├── csr_matrix.h           # RAII CsrMatrix (Host / Device)
│   ├── cuda_utils.h           # Error-check macros, CudaTimer, HostTimer, StageTimer
│   ├── spmv.h                 # GPU SpMV
│   ├── spgemm.h               # GPU SpGEMM (+ per-stage timings)
│   ├── cpu_reference.h        # Sequential CPU SpMV / SpGEMM
│   ├── cusparse_wrappers.h    # cuSPARSE SpMV / SpGEMM
│   ├── matrix_generator.h     # Random and banded matrix generators
│   └── matrix_io.h            # CSR text I/O and pretty-printing
└── src/                       # Implementations
```

## Requirements

- NVIDIA GPU with compute capability **6.0+** (needed for `atomicAdd` on `double`)
- CUDA Toolkit 11.x or newer (with cuSPARSE, Thrust and CUB)
- CMake 3.18+, C++17 compiler

The default target architectures are `75;80;86`. Override them for your GPU, e.g. `-DCMAKE_CUDA_ARCHITECTURES=89`.

## Build

```bash
cmake -S . -B build
cmake --build build -j
./build/matrix_mult --help
```

The build type defaults to `Release` so that the CPU baseline is compiled with optimizations.

## Usage

Each run performs one experiment: create or load the input, run the selected implementations (`cpu`, `gpu`, `cusparse`), and report timings averaged over `--reps` repetitions.

```bash
# SpMV on a random 50 000 × 50 000 matrix with 0.1% density, verified against the CPU
./build/matrix_mult --op spmv --matrix random --n 50000 --density 0.001 --verify

# SpMV on a banded matrix, GPU kernel vs. cuSPARSE only
./build/matrix_mult --op spmv --matrix banded --n 500000 --bandwidth 4 --impl gpu,cusparse

# SpGEMM with results appended to a CSV file
./build/matrix_mult --op spgemm --matrix random --n 4096 --density 0.005 --verify --csv results.csv

# SpGEMM on matrices loaded from files, saving and printing the result
./build/matrix_mult --op spgemm --input A.txt --input-b B.txt --verify --output C.txt --print -
```

| Option | Description |
|---|---|
| `--op spmv\|spgemm` | Operation to run |
| `--matrix random\|banded` | Generated `N × N` input matrix |
| `--n N` | Matrix size |
| `--density D` | Density of a random matrix, `0 < D ≤ 1` |
| `--bandwidth B` | Bandwidth of a banded matrix (`\|i − j\| ≤ B`) |
| `--input FILE` | Load `A` from a CSR text file instead of generating it |
| `--input-b FILE` | Load `B` for SpGEMM (default: `B = A`) |
| `--input-x FILE` | Load `x` for SpMV as an `n × 1` CSR matrix (default: random) |
| `--output FILE` | Save the result in CSR text format |
| `--print FILE\|-` | Pretty-print the result to a file or stdout |
| `--impl cpu,gpu,cusparse` | Implementations to run (default: all) |
| `--reps R` | Timed repetitions (default: 10) |
| `--verify` | Compare results against the CPU reference |
| `--seed S` | Generator seed (default: 42) |
| `--csv FILE` | Append results to a CSV file |

### CSR text format

```text
<rows> <cols>
<values>     # nnz numbers
<row_ptr>    # rows + 1 numbers
<col_ind>    # nnz numbers
```

Example: the 3 × 3 matrix `[[1 0 2] [0 3 0] [4 0 5]]`:

```text
3 3
1 2 3 4 5
0 2 3 5
0 2 1 0 2
```

Input files are validated (dimensions, monotonic `row_ptr`, column bounds), and columns are sorted within each row on load.

## What gets measured

For every implementation the tool reports separately:

- input generation / file loading,
- host↔device transfers (H2D inputs, D2H result),
- the computation itself, in ms and GFLOP/s (`2·nnz(A)` flops for SpMV, `2·#products` for SpGEMM),
- SpGEMM stages: analysis, symbolic phase, scan, allocation, numeric phase and sort for the custom kernel; descriptor setup, work estimation, compute and copy for cuSPARSE,
- the maximum error against the CPU reference with `--verify`.

The first GPU call is a warm-up and is not timed. CUDA context creation also happens outside the timed regions.
