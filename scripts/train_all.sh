#!/usr/bin/env bash
# Reproduce every model in models/ (about 1.5 hours on an Apple M2; faster on a GPU).
set -euo pipefail
configs=(sudoku6_trm sudoku6_hrm sudoku6_looped sudoku6_transformer sudoku6_trm_ssd sudoku6_trm_hybrid maze11_trm sudoku9_trm_mlp)
for c in "${configs[@]}"; do
  if [[ -n "${SKIP_EXISTING:-}" && -f "runs/${c//_/-}/eval.json" ]]; then continue; fi
  recursa train "configs/$c.yaml" "$@"
done
recursa compare runs/*/
