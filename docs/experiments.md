# Reproducing the experiments

[← Overview](../README.md) · [Data](data.md) · [GPU extraction](gpu.md)

Run these commands from the repository root after `uv sync --locked`. Commands write to the matching `results/` paths; use a separate extracted copy if you want to preserve the supplied outputs for comparison. Random seeds, selected parameters, fold details and uncertainty definitions are stored with the results.

## Numerical theory

```bash
uv run --locked python scripts/verify_strengthened_theory.py
uv run --locked python scripts/verify_correlated_theory.py
uv run --locked python scripts/verify_general_weight_filters.py
uv run --locked python scripts/verify_kernel_structure.py
uv run --locked python scripts/finite_colored.py
uv run --locked python scripts/verify_colored_cone.py
```

These check algebraic formulas, dense covariance solutions, the signed-kernel structure, finite-start moments, nonnegative optimality, and simulated correlated observations. Numerical checks complement the analytic proofs; the seven Lean certificates have a separate scope described in [Lean](lean.md).

## Figures

```bash
uv run --locked python scripts/render_concept_overview.py
uv run --locked python scripts/render_finite_bridge.py
uv run --locked python scripts/render_theory.py
uv run --locked python scripts/render_results.py
```

Vector PDF and editable SVG files are written to `paper/figures/`. The first two commands regenerate the conceptual overview and finite-start validation figure using included results. No GPU or TeX installation is required for these plots.

## SNR evaluation

The included `results/auroc/raw_*_fold*.npz` files contain training out-of-fold scores and held-out scores. They allow the matched-SNR study to run without extracting embeddings or refitting probes.

**One setting, full uncertainty:**

```bash
uv run --locked python scripts/evaluate_snr_bridge.py --name general7b --bootstrap 20000
```

**All six settings:**

```bash
uv run --locked python scripts/evaluate_snr_bridge.py --bootstrap 20000
```

The script fits the SNR-selected EWMAs and finite-start Fisher score using training information, evaluates 27 methods and writes predictions, metrics and uncertainty to `results/snr/`. CPU BLAS parallelism is limited to four threads. This is a substantive bootstrap run, not an instant test.

Setting names:

| Argument | Task | Observation model |
|:--|:--|:--|
| `general7b` | MATH | Qwen2.5-7B-Instruct local probe |
| `math1p5b` | MATH | Qwen2.5-Math-1.5B-Instruct local probe |
| `gsm_general7b` | GSM8K | Qwen2.5-7B-Instruct local probe |
| `gsm_math1p5b` | GSM8K | Qwen2.5-Math-1.5B-Instruct local probe |
| `prefix_prm_math` | MATH | Qwen2.5-Math-PRM-7B |
| `prefix_prm_gsm` | GSM8K | Qwen2.5-Math-PRM-7B |

Balanced SNR uses the signed error-minus-clean mean gap divided by the square root of the mean of the two unbiased class variances. Position SNR averages position-specific SNRs using positive-negative pair counts. Positions require at least 80 observations per class in outer training; eligibility is fixed during resampling. Scores are never flipped using test labels. A constant nondiscriminating score has SNR zero; insufficient class support is undefined.

The five paired contrasts cover colored versus current, colored versus white, colored versus metric-matched EWMA, finite versus colored, and finite versus metric-matched EWMA. The max-t calculation covers ten contrasts within a setting; Bonferroni accounts for six settings. The AUROC family is separate.

## Full model evaluation

For local probes, first obtain `results/probes/features_<setting>.npz` by following [GPU extraction](gpu.md). Then, for each of the four local-probe setting names:

```bash
uv run --locked python scripts/evaluate_probes.py --name general7b --bootstrap 2000
uv run --locked python scripts/evaluate_auroc.py --name general7b --bootstrap 2000
```

The probe evaluation produces the reference predictions required by the AUROC evaluator's numerical consistency check. Both use five outer problem folds, inner cross-fitting and training-only parameter selection. Repeat both commands for `math1p5b`, `gsm_general7b`, and `gsm_math1p5b`.

For the pretrained PRM, scalar inputs are already included:

```bash
uv run --locked python scripts/evaluate_auroc.py --name prefix_prm_math --raw-input results/auroc/prefix_prm_math.npz --bootstrap 2000
uv run --locked python scripts/evaluate_auroc.py --name prefix_prm_gsm --raw-input results/auroc/prefix_prm_gsm.npz --bootstrap 2000
```

The AUROC evaluator saves scalar fold caches alongside predictions. Its intervals use 2,000 paired whole-problem draws and condition on fitted models. The 27-method SNR study does not enlarge the 24-method AUROC uncertainty family.

## Diagnostics and simulations

```bash
uv run --locked python scripts/diagnose_markov_assumptions.py --bootstrap 2000
uv run --locked python scripts/diagnose_fisher_directions.py
uv run --locked python scripts/check_bootstrap_stability.py
uv run --locked python scripts/scan_kernel_gap.py
uv run --locked python scripts/simulate_memory_law.py
uv run --locked python scripts/simulate_weighted_colored.py
```

The bootstrap stability command performs a separate 10,000-draw check for GSM8K PRM. Label-dynamics diagnostics use the included fixed sample. Full-dataset transition measurements require downloading the upstream files:

```bash
uv run --locked python scripts/measurement_utils.py --n-boot 2000
```

See [Data](data.md) for the exact files. Full simulations, parameter grids and bootstrap families can take longer than the unit tests. Floating-point reductions and library/platform differences can affect final digits; compare metrics and numerical tolerances, not file bytes.
