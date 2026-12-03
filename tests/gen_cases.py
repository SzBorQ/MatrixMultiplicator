#!/usr/bin/env python3
"""Generuje przypadki testowe poprawności (z przypadkami brzegowymi).

Każdy przypadek to katalog tests/cases/<nazwa>/ z plikami:
  op            "spmv" albo "spgemm"
  A.txt         macierz A (CSR .txt)
  B.txt         macierz B (tylko spgemm; brak pliku = B = A)
  x.txt         wektor x jako macierz n x 1 (tylko spmv)
  expected.txt  oczekiwany wynik policzony niezależnie w Pythonie

Przypadki niepoprawnych danych trafiają do tests/cases_invalid/<nazwa>/
(pliki + "args" z flagami); program musi zakończyć się błędem.

Użycie: python3 tests/gen_cases.py [katalog_wyjściowy]   (domyślnie tests/)
"""
import os
import random
import shutil
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(ROOT, "cases")
INVALID = os.path.join(ROOT, "cases_invalid")
rng = random.Random(12345)


# ----------------------------------------------------------------------------
# Reprezentacja: (rows, cols, wiersze) gdzie wiersze = lista list (kolumna, wartość)
# ----------------------------------------------------------------------------
def write_csr(path, rows, cols, row_lists, shuffle_rows=False):
    values, row_ptr, col_ind = [], [0], []
    for r in row_lists:
        entries = list(r)
        if shuffle_rows:
            rng.shuffle(entries)
        for c, v in entries:
            col_ind.append(c)
            values.append(v)
        row_ptr.append(len(col_ind))
    with open(path, "w") as f:
        f.write(f"{rows} {cols}\n")
        f.write(" ".join(repr(float(v)) for v in values) + "\n")
        f.write(" ".join(map(str, row_ptr)) + "\n")
        f.write(" ".join(map(str, col_ind)) + "\n")


def vector_rows(x):
    return [[(0, v)] if v != 0.0 else [] for v in x]


def spmv(rows, row_lists, x):
    return [sum(v * x[c] for c, v in r) for r in row_lists]


def spgemm(a_rows, b_rows, b_cols):
    out = []
    for r in a_rows:
        acc = {}
        for k, a in r:
            for j, b in b_rows[k]:
                acc[j] = acc.get(j, 0.0) + a * b
        out.append(sorted(acc.items()))
    return out


def new_case(name):
    d = os.path.join(CASES, name)
    os.makedirs(d)
    return d


def spmv_case(name, rows, cols, a_rows, x=None, shuffle=False):
    d = new_case(name)
    if x is None:
        x = [rng.uniform(-1, 1) for _ in range(cols)]
    open(os.path.join(d, "op"), "w").write("spmv\n")
    write_csr(os.path.join(d, "A.txt"), rows, cols, a_rows, shuffle)
    write_csr(os.path.join(d, "x.txt"), cols, 1, vector_rows(x))
    y = spmv(rows, a_rows, x)
    write_csr(os.path.join(d, "expected.txt"), rows, 1, [[(0, v)] for v in y])


def spgemm_case(name, a, b=None, shuffle=False):
    """a, b = (rows, cols, row_lists); b=None → program liczy A * A."""
    d = new_case(name)
    open(os.path.join(d, "op"), "w").write("spgemm\n")
    write_csr(os.path.join(d, "A.txt"), *a, shuffle_rows=shuffle)
    bb = a if b is None else b
    if b is not None:
        write_csr(os.path.join(d, "B.txt"), *b, shuffle_rows=shuffle)
    c = spgemm(a[2], bb[2], bb[1])
    write_csr(os.path.join(d, "expected.txt"), a[0], bb[1], c)


def random_matrix(rows, cols, density, lo=-1.0, hi=1.0):
    out = []
    for _ in range(rows):
        k = sum(1 for _ in range(cols) if rng.random() < density) if cols <= 2000 else \
            min(cols, max(0, int(rng.gauss(cols * density, (cols * density) ** 0.5))))
        cs = sorted(rng.sample(range(cols), k))
        out.append([(c, rng.uniform(lo, hi)) for c in cs])
    return rows, cols, out


def banded(n, bw):
    return n, n, [[(j, rng.uniform(-1, 1)) for j in range(max(0, i - bw), min(n, i + bw + 1))]
                  for i in range(n)]


def banded_sparse(n, bw, density):
    return n, n, [[(j, rng.uniform(-1, 1)) for j in range(max(0, i - bw), min(n, i + bw + 1))
                   if rng.random() < density] for i in range(n)]


def identity(n):
    return n, n, [[(i, 1.0)] for i in range(n)]


def arrow(n):
    """Pierwszy wiersz i pierwsza kolumna pełne + przekątna; A*A jest gęsta."""
    rows = []
    for i in range(n):
        if i == 0:
            rows.append([(j, rng.uniform(-1, 1)) for j in range(n)])
        else:
            rows.append([(0, rng.uniform(-1, 1)), (i, rng.uniform(-1, 1))])
    return n, n, rows


# ============================================================================
# SpMV
# ============================================================================
def gen_spmv():
    spmv_case("spmv_01_1x1", 1, 1, [[(0, 3.5)]], x=[-2.0])
    spmv_case("spmv_02_zero_matrix", 3, 4, [[], [], []])
    spmv_case("spmv_03_empty_rows", 6, 5,
              [[], [(1, 2.0), (4, -1.0)], [], [], [(0, 1.5)], []])
    spmv_case("spmv_04_wide", 3, 7,
              [[(0, 1.0), (6, 2.0)], [(3, -4.0)], [(1, 0.5), (2, 0.25), (5, 8.0)]])
    spmv_case("spmv_05_tall", 7, 3, [[(i % 3, float(i + 1))] for i in range(7)])
    spmv_case("spmv_06_unsorted_columns", *random_matrix(50, 40, 0.3)[0:3], shuffle=True)
    # Długości wierszy wokół rozmiaru warpa (32) i długie wiersze
    lens = [0, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 5000]
    n = 6000
    rows = [[(c, rng.uniform(-1, 1)) for c in sorted(rng.sample(range(n), L))] for L in lens]
    spmv_case("spmv_07_warp_boundary_rows", len(lens), n, rows)
    spmv_case("spmv_08_single_dense_row", 1, 20000,
              [[(j, rng.uniform(-1, 1)) for j in range(20000)]])
    spmv_case("spmv_09_single_column", 20000, 1, [[(0, rng.uniform(-1, 1))] for _ in range(20000)])
    spmv_case("spmv_10_cancellation", 3, 4,
              [[(0, 1.0), (1, -1.0)], [(0, 2.0), (2, 1.0), (3, -1.0)], [(3, 5.0)]],
              x=[3.0, 3.0, 1.0, 7.0])
    spmv_case("spmv_11_large_small_magnitude", 4, 4,
              [[(0, 1e150), (1, 2e150)], [(2, 1e-150)], [(3, -1e100)], [(0, 1e-300), (3, 1.0)]],
              x=[1.0, -0.5, 3e-150, 2.0])
    spmv_case("spmv_12_sparse_x", *random_matrix(300, 300, 0.05)[0:3],
              x=[rng.uniform(-1, 1) if i % 7 == 0 else 0.0 for i in range(300)])
    spmv_case("spmv_13_random_rect", *random_matrix(1500, 2500, 0.01))
    spmv_case("spmv_14_many_rows_banded", *banded(300000, 1))


# ============================================================================
# SpGEMM
# ============================================================================
def gen_spgemm():
    spgemm_case("spgemm_01_1x1", (1, 1, [[(0, -3.0)]]), (1, 1, [[(0, 4.0)]]))
    spgemm_case("spgemm_02_zero_A", (4, 3, [[], [], [], []]), random_matrix(3, 5, 0.5))
    # A trafia wyłącznie w puste wiersze B → C ma zero niezer
    spgemm_case("spgemm_03_empty_product",
                (3, 4, [[(1, 1.0)], [(1, 2.0), (3, 3.0)], []]),
                (4, 3, [[(0, 1.0)], [], [(2, 5.0)], []]))
    spgemm_case("spgemm_04_rectangular",
                (3, 5, [[(0, 1.0), (4, 2.0)], [(2, -1.0)], [(1, 3.0), (3, 0.5)]]),
                (5, 2, [[(1, 2.0)], [(0, 1.0), (1, 1.0)], [(0, 4.0)], [], [(0, -1.0)]]))
    n = 400
    col = (n, 1, [[(0, rng.uniform(-1, 1))] for _ in range(n)])
    row = (1, n, [[(j, rng.uniform(-1, 1)) for j in range(n)]])
    spgemm_case("spgemm_05_outer_product_dense", col, row)
    spgemm_case("spgemm_06_inner_product_1x1", row, col)
    a = random_matrix(200, 200, 0.05)
    spgemm_case("spgemm_07_times_identity", a, identity(200))
    spgemm_case("spgemm_08_identity_times", identity(200), a)
    # Iloczyny znoszą się: C[0][0] = 1*1 + 1*(-1) = 0
    spgemm_case("spgemm_09_cancellation",
                (2, 2, [[(0, 1.0), (1, 1.0)], [(1, 2.0)]]),
                (2, 2, [[(0, 1.0), (1, 3.0)], [(0, -1.0)]]))
    spgemm_case("spgemm_10_empty_rows_and_cols",
                (6, 6, [[], [(2, 1.0), (5, -2.0)], [], [(0, 4.0)], [], [(2, 0.5)]]),
                (6, 6, [[(5, 1.0)], [], [(0, 2.0), (3, 1.0)], [], [], [(5, 3.0)]]))
    spgemm_case("spgemm_11_unsorted_input", random_matrix(80, 60, 0.2),
                random_matrix(60, 70, 0.2), shuffle=True)
    spgemm_case("spgemm_12_arrow_dense_result", arrow(800))
    # Kilka bardzo długich wierszy (duże tablice haszujące) + reszta prawie pusta
    n = 3000
    heavy = [[(c, rng.uniform(-1, 1)) for c in sorted(rng.sample(range(n), 1500 if i % 500 == 0 else 2))]
             for i in range(n)]
    spgemm_case("spgemm_13_skewed_rows", (n, n, heavy))
    spgemm_case("spgemm_14_random_rect", random_matrix(500, 800, 0.02), random_matrix(800, 300, 0.02))
    spgemm_case("spgemm_15_banded_A_times_A", banded(20000, 3))
    spgemm_case("spgemm_16_values_large_small",
                (2, 2, [[(0, 1e150), (1, 1e-150)], [(0, -2.0)]]),
                (2, 2, [[(0, 1e-150), (1, 3.0)], [(1, 1e150)]]))
    # Wiersze > 128 niezer → tablica haszująca w pamięci globalnej
    spgemm_case("spgemm_17_block_rows_300", random_matrix(300, 5000, 17 / 5000),
                random_matrix(5000, 5000, 17 / 5000))
    spgemm_case("spgemm_18_block_rows_600", random_matrix(300, 5000, 25 / 5000),
                random_matrix(5000, 5000, 25 / 5000))
    spgemm_case("spgemm_19_banded_wide", banded_sparse(2000, 400, 0.05))
    # Pasmo 10 → tablica w pamięci współdzielonej; pasmo 50 → zakres ~200 kolumn → globalna
    spgemm_case("spgemm_20_banded_bw10", banded(3000, 10))
    spgemm_case("spgemm_21_banded_bw50", banded(400, 50))


# ============================================================================
# Niepoprawne dane wejściowe — program musi zakończyć się błędem
# ============================================================================
def invalid(name, args, files):
    d = os.path.join(INVALID, name)
    os.makedirs(d)
    for fname, content in files.items():
        open(os.path.join(d, fname), "w").write(content)
    open(os.path.join(d, "args"), "w").write(args + "\n")


def gen_invalid():
    ok = "3 3\n1 2 3\n0 1 2 3\n0 1 2\n"
    invalid("bad_dims_line", "--op spmv --input A.txt", {"A.txt": "3\n1\n0 1 1 1\n0\n"})
    invalid("negative_dims", "--op spmv --input A.txt", {"A.txt": "-1 3\n\n0\n\n"})
    invalid("row_ptr_too_short", "--op spmv --input A.txt", {"A.txt": "3 3\n1 2\n0 1 2\n0 1\n"})
    invalid("row_ptr_not_from_zero", "--op spmv --input A.txt", {"A.txt": "2 2\n1 2\n1 1 2\n0 1\n"})
    invalid("row_ptr_wrong_end", "--op spmv --input A.txt", {"A.txt": "2 2\n1 2\n0 1 3\n0 1\n"})
    invalid("row_ptr_decreasing", "--op spmv --input A.txt", {"A.txt": "3 3\n1 2\n0 2 1 2\n0 1\n"})
    invalid("col_out_of_range", "--op spmv --input A.txt", {"A.txt": "2 2\n1 2\n0 1 2\n0 2\n"})
    invalid("col_negative", "--op spmv --input A.txt", {"A.txt": "2 2\n1 2\n0 1 2\n0 -1\n"})
    invalid("values_col_ind_mismatch", "--op spmv --input A.txt", {"A.txt": "2 2\n1 2\n0 1 2\n0\n"})
    invalid("not_a_number", "--op spmv --input A.txt", {"A.txt": "2 2\n1 abc\n0 1 2\n0 1\n"})
    invalid("missing_lines", "--op spmv --input A.txt", {"A.txt": "2 2\n1 2\n"})
    invalid("missing_file", "--op spmv --input does_not_exist.txt", {})
    invalid("spgemm_dim_mismatch", "--op spgemm --input A.txt --input-b B.txt",
            {"A.txt": ok, "B.txt": "2 3\n1\n0 1 1\n0\n"})
    invalid("spmv_x_wrong_size", "--op spmv --input A.txt --input-x x.txt",
            {"A.txt": ok, "x.txt": "2 1\n1 1\n0 1 2\n0 0\n"})
    invalid("input_x_for_spgemm", "--op spgemm --input A.txt --input-x A.txt", {"A.txt": ok})
    invalid("input_and_generator", "--op spmv --input A.txt --matrix random --n 10 --density 0.1",
            {"A.txt": ok})
    invalid("unknown_flag", "--op spmv --input A.txt --format coo", {"A.txt": ok})
    invalid("unknown_impl", "--op spmv --input A.txt --impl mkl", {"A.txt": ok})
    invalid("density_out_of_range", "--op spmv --matrix random --n 10 --density 1.5", {})
    invalid("zero_reps", "--op spmv --input A.txt --reps 0", {"A.txt": ok})


if __name__ == "__main__":
    for d in (CASES, INVALID):
        shutil.rmtree(d, ignore_errors=True)
    gen_spmv()
    gen_spgemm()
    gen_invalid()
    print(f"Przypadki poprawności: {len(os.listdir(CASES))} -> {CASES}")
    print(f"Niepoprawne dane:      {len(os.listdir(INVALID))} -> {INVALID}")
