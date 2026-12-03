# MatrixMultiplicator (CUDA SpMV & SpGEMM, format CSR)

Mnożenie macierzy rzadkich na kartach NVIDIA (CUDA). Cały program działa na formacie **CSR**:
- Typy: indeksy `int` (`index_t`), wartości `double` (`value_t`); macierz `CsrMatrix` (RAII, Host/Device).
- **SpMV**: $y = A \cdot x$ — kernel warp-per-row.
- **SpGEMM**: $C = A \cdot B$ — algorytm Gustavsona (faza symboliczna i numeryczna); jeden warp na wiersz C; tablica haszująca wiersza w pamięci współdzielonej, a dla dużych wierszy w pamięci globalnej.
- Porównanie z sekwencyjną wersją CPU i z cuSPARSE.

---

## Struktura plików projektu

```text
MatrixMultiplicator/
├── CMakeLists.txt
├── main.cu                     # Program: obliczenie wybrane flagami (+ porównanie z CPU / cuSPARSE)
├── include/
│   ├── types.h                 # index_t, value_t, MemorySpace, widok CsrView
│   ├── cuda_utils.h            # CHECK_CUDA, CudaTimer, HostTimer, StageTimer
│   ├── csr_matrix.h            # Klasa RAII CsrMatrix
│   ├── spmv.h                  # SpMV CSR na GPU
│   ├── spgemm.h                # SpGEMM CSR na GPU (+ czasy etapów)
│   ├── cpu_reference.h         # Sekwencyjne SpMV / SpGEMM na CPU
│   ├── cusparse_wrappers.h     # SpMV / SpGEMM przez cuSPARSE
│   ├── matrix_generator.h      # Macierze losowe i wstęgowe
│   └── matrix_io.h             # Odczyt / zapis CSR .txt, czytelne wypisywanie
└── src/                        # Implementacje powyższych modułów
```

---

## Jak skompilować i uruchomić

### Kompilacja (CMake + nvcc, karta NVIDIA)
```bash
mkdir -p build
cd build
cmake ..
cmake --build .
./matrix_mult --help   # wszystkie opcje
```

### Użycie (`matrix_mult`)
Brak predefiniowanych testów. Jedno uruchomienie = jeden przypadek wybrany flagami:
generowanie lub wczytanie macierzy → wybrane implementacje → czasy. Uruchamiane jest tylko to, co podano we flagach.
- Implementacje: `cpu` (sekwencyjnie), `gpu` (własne kernele), `cusparse`.
- Osobno mierzone: generowanie / wczytanie danych, kopiowanie CPU↔GPU,
  etapy SpGEMM oraz samo mnożenie. `--verify` porównuje wyniki z CPU.

```bash
./matrix_mult --op spmv --matrix random --n 50000 --density 0.001 --verify
./matrix_mult --op spmv --matrix banded --n 500000 --bandwidth 4 --impl gpu,cusparse
./matrix_mult --op spgemm --matrix random --n 4096 --density 0.005 --verify --csv wyniki.csv
```

Wczytywanie / zapis macierzy CSR (`.txt`, 4 linie):
```
<ilość wierszy> <ilość kolumn>
<values>
<row_ptr>
<col_ind>
```
- `--input A.txt` zamiast generowania (wyklucza `--matrix/--n/--density/--bandwidth`),
  `--input-b B.txt` dla SpGEMM (bez niego B = A).
- `--output wynik.txt` zapisuje wynik w tym formacie (dla SpMV wektor y jako macierz n x 1).
- `--print -` wypisuje wynik czytelnie na stdout, `--print plik.txt` do pliku
  (tabela dla macierzy do 32x32, większe wierszami: `wiersz i:  [kolumna] wartość ...`).
- Zapisywany jest wynik CPU, a bez `--impl cpu` wynik pierwszej implementacji GPU.

```bash
./matrix_mult --op spgemm --input A.txt --input-b B.txt --verify --output C.txt --print -
```

### Testy (`tests/`)
```bash
tests/run_correctness.sh              # poprawność: przypadki brzegowe + niepoprawne dane
IMPLS=cpu tests/run_correctness.sh    # tylko wybrane implementacje (np. bez karty NVIDIA)
QUICK=1 tests/run_perf.sh             # szybki przebieg pomiarów
tests/run_perf.sh build/matrix_mult wyniki.csv   # pełne pomiary (CSV + log)
```
- `gen_cases.py` generuje przypadki do `tests/cases/` wraz z oczekiwanymi wynikami
  policzonymi niezależnie w Pythonie; `compare_csr.py` porównuje wynik z oczekiwanym.
- Każda implementacja (`cpu`, `gpu`, `cusparse`) jest sprawdzana osobno, a dodatkowo
  wszystkie naraz z `--verify`.
