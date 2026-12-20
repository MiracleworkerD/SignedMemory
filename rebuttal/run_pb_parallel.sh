#!/bin/bash
# One process per (model, subset); single-threaded BLAS so the jobs share the 24 cores.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
for m in $1; do for s in all gsm8k math olympiadbench omnimath; do
  python processbench_eval.py ${2:-2000} $m $s pb_parts/${m}_${s}.json > pb_parts/${m}_${s}.log 2>&1 &
done; done; wait; echo ALLDONE
