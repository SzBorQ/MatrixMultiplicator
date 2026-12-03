#!/bin/bash
# Pomiary wydajności: CPU vs własne kernele GPU vs cuSPARSE dla macierzy losowych
# (różna gęstość) i wstęgowych (różna szerokość pasma). Każde uruchomienie ma --verify,
# więc przy okazji sprawdzana jest poprawność na dużych danych.
# Wszystkie wyniki trafiają do jednego pliku CSV, pełne wyjście do pliku .log.
#
# Użycie: tests/run_perf.sh [ścieżka/do/matrix_mult] [wyniki.csv]
#   QUICK=1   mniejsze rozmiary (szybki test, czy wszystko działa)
#   REPS=10   liczba powtórzeń pomiaru

set -o pipefail

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$(realpath "${1:-${TESTS_DIR}/../build/matrix_mult}")"
CSV="${2:-wyniki_$(date +%Y%m%d_%H%M%S).csv}"
LOG="${CSV%.csv}.log"
REPS="${REPS:-10}"

if [ ! -x "$BIN" ]; then
    echo "Nie znaleziono programu: $BIN (najpierw skompiluj projekt)"
    exit 2
fi

if [ "${QUICK:-0}" = "1" ]; then
    SPMV_N=100000;   SPMV_DENSITIES="0.00001 0.0001";  SPMV_BANDS="1 8"
    SPGEMM_N=20000;  SPGEMM_DENSITIES="0.0001 0.0005"; SPGEMM_BANDS="1 4"
    SMALL_N=1000;    SMALL_DENSITIES="0.01"
else
    # SpMV: 1M x 1M, nnz od 1M do 50M
    SPMV_N=1000000;  SPMV_DENSITIES="0.000001 0.00001 0.00005"; SPMV_BANDS="0 1 4 16 32"
    # SpGEMM: 100k x 100k losowe i 1M x 1M wstęgowe
    SPGEMM_N=100000; SPGEMM_DENSITIES="0.00001 0.0001 0.0003"
    SPGEMM_BANDED_N=1000000; SPGEMM_BANDS="1 4 16"
    # Macierze 1k x 1k (wymaganie z treści projektu), coraz gęstsze
    SMALL_N=1000;    SMALL_DENSITIES="0.001 0.01 0.05 0.1"
fi
SPGEMM_BANDED_N="${SPGEMM_BANDED_N:-$SPGEMM_N}"

failures=0
run() {
    echo "### $*" | tee -a "$LOG"
    if ! "$BIN" "$@" --reps "$REPS" --verify --csv "$CSV" 2>&1 | tee -a "$LOG"; then
        echo "!!! program zakończył się błędem" | tee -a "$LOG"
        failures=$((failures + 1))
    fi
    echo | tee -a "$LOG"
}

echo "Wyniki: $CSV, pełne wyjście: $LOG"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null \
    | sed 's/^/GPU: /' | tee -a "$LOG"

# --- SpMV ---
for d in $SPMV_DENSITIES; do run --op spmv --matrix random --n "$SPMV_N" --density "$d"; done
for b in $SPMV_BANDS;     do run --op spmv --matrix banded --n "$SPMV_N" --bandwidth "$b"; done

# --- SpGEMM ---
for d in $SPGEMM_DENSITIES; do run --op spgemm --matrix random --n "$SPGEMM_N" --density "$d"; done
for b in $SPGEMM_BANDS;     do run --op spgemm --matrix banded --n "$SPGEMM_BANDED_N" --bandwidth "$b"; done

# --- Macierze 1k x 1k ---
for d in $SMALL_DENSITIES; do
    run --op spmv   --matrix random --n "$SMALL_N" --density "$d"
    run --op spgemm --matrix random --n "$SMALL_N" --density "$d"
done

errors=$(grep -c "BŁĄD\|inna struktura" "$LOG")
echo "=== Koniec: $failures uruchomień z błędem, $errors niezgodnych wyników (szczegóły w $LOG) ==="
[ "$failures" -eq 0 ] && [ "$errors" -eq 0 ]
