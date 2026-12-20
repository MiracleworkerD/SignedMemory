# Analyses added during the discussion

| Script | Purpose | Paper |
|:--|:--|:--|
| `score_processbench.py --model qwen|ms` | Score every ProcessBench step with Qwen2.5-Math-PRM-7B or the Math-Shepherd PRM from the full prefix (GPU, bfloat16) | App. O.1 |
| `score_processbench_local.py` | Same Qwen checkpoint as a local verifier (problem + current step only) | App. O.1 |
| `processbench_eval.py B MODEL SUBSET OUT` | Error-state and first-error targets; current-only, tuned EWMA, nonnegative and signed Fisher rules from measured moments; paired problem bootstrap | §5.4, App. O.1 |
| `run_pb_parallel.sh "qwen local ms" 2000` | Runs the evaluation for every model and subset in parallel | App. O.1 |
| `render_processbench.py` | Figure 6 | §5.4 |
| `classical_differencing.py 2000` | Tuned classical differencing filter versus the signed Fisher rule on the first-error target | App. O.5 |
| `empirical_fisher.py 10000` | Fisher rule from measured training moments on the six original streams (uses `results/`) | §5.3, App. O.2 |
| `finite_kernel_signs.py` | Signs of fitted finite-start kernels at every supported position | App. O.3 |
| `contrast_table.py` | All prespecified colored-kernel SNR contrasts from `results/snr/contrasts.csv` | App. O.4 |

ProcessBench is `Qwen/ProcessBench`. Model checkpoints: `Qwen/Qwen2.5-Math-PRM-7B`, `peiyi9979/math-shepherd-mistral-7b-prm`.
Scoring took under 5 minutes per model on one RTX 5090. The evaluation uses five problem folds with a fixed seed; every choice is made on training folds.

Included outputs: `scores/` (per-step verifier scores for every ProcessBench step, three streams), `pb_parts/` (evaluation results with paired bootstrap), `empirical_fisher.json`, `finite_kernel_signs.json`. With these, `processbench_eval.py`, `render_processbench.py` and the tables can be checked on CPU without downloading models.
