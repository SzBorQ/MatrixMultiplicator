#!/bin/bash
# Testy poprawności: każdy przypadek z tests/cases jest liczony osobno przez każdą
# implementację, a wynik porównywany z wynikiem policzonym niezależnie w Pythonie.
# Dodatkowo: wszystkie implementacje naraz z --verify oraz niepoprawne dane wejściowe
# (program musi zakończyć się czytelnym błędem, a nie np. segfaultem).
#
# Użycie: tests/run_correctness.sh [ścieżka/do/matrix_mult]
#   IMPLS="cpu gpu cusparse"   implementacje do sprawdzenia (domyślnie wszystkie)
#   np. bez karty NVIDIA:  IMPLS=cpu tests/run_correctness.sh

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$(realpath "${1:-${TESTS_DIR}/../build/matrix_mult}")"
IMPLS="${IMPLS:-cpu gpu cusparse}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [ ! -x "$BIN" ]; then
    echo "Nie znaleziono programu: $BIN (najpierw skompiluj projekt)"
    exit 2
fi

echo "Generowanie przypadków testowych..."
python3 "${TESTS_DIR}/gen_cases.py" "$TESTS_DIR" || exit 2

pass=0
fail=0
failed=()

ok()   { echo "  [PASS] $1"; pass=$((pass + 1)); }
bad()  { echo "  [FAIL] $1: $2"; fail=$((fail + 1)); failed+=("$1"); }

echo
echo "=== Wyniki porównane z oczekiwanymi (implementacje: $IMPLS) ==="
for dir in "${TESTS_DIR}"/cases/*/; do
    name="$(basename "$dir")"
    op="$(cat "$dir/op")"
    args=(--op "$op" --input "$dir/A.txt" --reps 1)
    [ -f "$dir/B.txt" ] && args+=(--input-b "$dir/B.txt")
    [ -f "$dir/x.txt" ] && args+=(--input-x "$dir/x.txt")

    for impl in $IMPLS; do
        out="$TMP/out.txt"
        rm -f "$out"
        if ! "$BIN" "${args[@]}" --impl "$impl" --output "$out" > "$TMP/log" 2>&1; then
            bad "$name [$impl]" "program zakończył się błędem: $(tail -1 "$TMP/log")"
            continue
        fi
        if msg="$(python3 "${TESTS_DIR}/compare_csr.py" "$dir/expected.txt" "$out")"; then
            ok "$name [$impl] $msg"
        else
            bad "$name [$impl]" "$msg"
        fi
    done

    # Wszystkie implementacje naraz: --verify porównuje GPU / cuSPARSE z CPU
    if [ "$(echo $IMPLS | wc -w)" -gt 1 ]; then
        if ! "$BIN" "${args[@]}" --impl "$(echo $IMPLS | tr ' ' ',')" --verify > "$TMP/log" 2>&1; then
            bad "$name [--verify]" "program zakończył się błędem: $(tail -1 "$TMP/log")"
        elif grep -q "BŁĄD\|inna struktura" "$TMP/log"; then
            bad "$name [--verify]" "$(grep "BŁĄD\|inna struktura" "$TMP/log" | head -1)"
        else
            ok "$name [--verify]"
        fi
    fi
done

echo
echo "=== Niepoprawne dane wejściowe (oczekiwany błąd) ==="
for dir in "${TESTS_DIR}"/cases_invalid/*/; do
    name="$(basename "$dir")"
    read -r -a args < "$dir/args"
    (cd "$dir" && "$BIN" "${args[@]}" > "$TMP/log" 2>&1)
    rc=$?
    if [ $rc -eq 0 ]; then
        bad "$name" "program zakończył się sukcesem"
    elif [ $rc -ge 128 ]; then
        bad "$name" "program przerwany sygnałem (kod $rc)"
    else
        ok "$name: $(grep -m1 "Błąd" "$TMP/log")"
    fi
done

echo
echo "=== Podsumowanie: $pass OK, $fail błędów ==="
for f in "${failed[@]}"; do echo "  - $f"; done
[ $fail -eq 0 ]
