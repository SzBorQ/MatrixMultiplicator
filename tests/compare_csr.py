#!/usr/bin/env python3
"""Porównuje dwie macierze CSR .txt: expected i got.

Brakujący element = 0, więc jawne zera (np. po zniesieniu się iloczynów) mogą
być w wyniku albo nie. Element jest zgodny, gdy
  |got - exp| <= REL_TOL * |exp|   albo   |got - exp| <= ABS_TOL.
Kod wyjścia 0 = zgodne, 1 = różne (z opisem pierwszej różnicy).

Użycie: python3 tests/compare_csr.py expected.txt got.txt
"""
import sys

REL_TOL = 1e-9
ABS_TOL = 1e-12


def read_csr(path):
    with open(path) as f:
        lines = f.read().split("\n")
    rows, cols = map(int, lines[0].split())
    values = [float(v) for v in lines[1].split()]
    row_ptr = [int(v) for v in lines[2].split()]
    col_ind = [int(v) for v in lines[3].split()]
    if len(row_ptr) != rows + 1 or len(col_ind) != len(values) or row_ptr[-1] != len(values):
        raise ValueError(f"{path}: niespójny plik CSR")
    entries = {}
    for i in range(rows):
        for p in range(row_ptr[i], row_ptr[i + 1]):
            key = (i, col_ind[p])
            if key in entries:
                raise ValueError(f"{path}: powtórzony element {key}")
            entries[key] = values[p]
    return rows, cols, entries


def main():
    exp_path, got_path = sys.argv[1], sys.argv[2]
    try:
        er, ec, exp = read_csr(exp_path)
        gr, gc, got = read_csr(got_path)
    except (OSError, ValueError, IndexError) as e:
        print(f"błąd odczytu: {e}")
        return 1
    if (er, ec) != (gr, gc):
        print(f"wymiary {gr}x{gc}, oczekiwano {er}x{ec}")
        return 1
    worst = 0.0
    for key in exp.keys() | got.keys():
        e = exp.get(key, 0.0)
        g = got.get(key, 0.0)
        diff = abs(g - e)
        if diff > REL_TOL * abs(e) and diff > ABS_TOL:
            print(f"element {key}: {g!r}, oczekiwano {e!r}")
            return 1
        if e != 0.0:
            worst = max(worst, diff / abs(e))
    print(f"zgodne (maks. błąd względny {worst:.1e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
