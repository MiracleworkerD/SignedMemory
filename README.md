<div align="center">

# From Smoothing to Noise Cancellation
### Memory in Sequential Error Detection

**Theory · Causal filters · Nested evaluation · Lean certificates**

[Quick start](#quick-start) · [Experiments](docs/experiments.md) · [GPU extraction](docs/gpu.md) · [Lean proofs](docs/lean.md) · [Data](docs/data.md)

</div>

<p align="center"><img src="assets/overview.svg" width="960" alt="Verifier scores feed a causal linear discriminator; relative state and residual persistence determine the sign and amount of history."></p>

This repository accompanies the paper **From Smoothing to Noise Cancellation: Memory in Sequential Error Detection**. It provides causal filter implementations, numerical theorem checks, fixed evaluation inputs and predictions, publication figures, and seven Lean certificates.

The central question is whether a sequential detector should **add, subtract, or discard earlier verifier scores**. The theory characterizes stationary signed memory, its innovation robustness, and the different cancellation boundary induced by finite initialization.

## Choose a starting point

| Goal | Start here | GPU / downloads |
|:--|:--|:--|
| Inspect reported metrics | `uv run --locked python scripts/show_results.py` | None after setup |
| Check numerical implementations | `uv run --locked pytest -q` | None after setup |
| Verify finite-start moments and solver | `uv run --locked python scripts/finite_colored.py` | None after setup |
| Regenerate the two main figures | [Figure commands](docs/experiments.md#figures) | None after setup |
| Recompute SNR comparisons from fixed scores | [Cached-score evaluation](docs/experiments.md#snr-evaluation) | CPU; inputs included |
| Refit all score aggregators and probes | [Full evaluation](docs/experiments.md#full-model-evaluation) | Embeddings or GPU extraction |
| Check the formal certificates | [Lean setup](docs/lean.md) | Separate Lean/Mathlib download |

**Recommended first run:** install uv, synchronize the CPU environment, run the tests, and print the result table. Model weights and embeddings are unnecessary for this route.

## Quick start

### 1. Open a terminal in the repository

Download and extract the repository archive, or clone this repository using its hosting page's **Clone** address. Open the extracted folder in a terminal. You are in the right directory when you can see `pyproject.toml`, `uv.lock`, `scripts/`, and `results/`.

The commands below run from this directory. They do not require activating a Python environment manually.

### 2. Install uv

[uv](https://docs.astral.sh/uv/getting-started/installation/) manages Python and creates an isolated environment for this repository.

**Linux or macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen the terminal, then run:

```bash
uv --version
```

**Windows PowerShell:**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Reopen PowerShell and run `uv --version`. For GPU extraction, use Linux or WSL2 with NVIDIA GPU support; the provided CUDA environments target Linux x86-64.

### 3. Create the project environment

```bash
uv python install 3.12
uv sync --locked
```

`uv sync` installs the exact versions recorded in `uv.lock` into a local `.venv/` directory. `--locked` prevents dependency re-resolution. Your system Python and other projects remain separate. The default environment contains numerical libraries and tests, **not PyTorch or model weights**.

### 4. Run checks and inspect results

```bash
uv run --locked pytest -q
uv run --locked python scripts/show_results.py
uv run --locked python scripts/finite_colored.py
```

The tests cover moments, covariance inverses, filter equivalences, data parsing, and SNR calculations. The result command reads the supplied evaluation files and prints six observation settings; it does not run inference. The finite-start check enumerates 720 configurations and checks 180 nonnegative-QP cases, raising an error if a check fails.

## What is included

```text
.
├── pyproject.toml / uv.lock    CPU dependencies and exact resolution
├── environments/
│   ├── encoder/               Isolated local-encoder inference environment
│   └── prm/                   Isolated prefix-PRM inference environment
├── scripts/                   Filters, estimators, diagnostics, figures
├── tests/                     Executable numerical and parser checks
├── results/
│   ├── probes/                Fixed samples and local-probe reference results
│   ├── auroc/                 24-method AUROC study and fitted-score caches
│   ├── snr/                   27-method matched-SNR study and diagnostics
│   └── theory/                Structural numerical checks
├── rebuttal/                  Expert-label (ProcessBench) study and added analyses
├── formal/                    Lean source and pinned Lake/Mathlib project
├── assets/                    Editable conceptual overview
├── paper/figures/              Destination for regenerated vector figures
└── docs/                      Experiment, data, GPU and Lean instructions
```

The fixed sample contains 1,000 MATH and 1,000 GSM8K problems, with one Math-Shepherd trajectory per problem. The six settings combine two tasks with two local encoders and one prefix-aware PRM. They share problems within each task. Problem-grouped folds, fitted scalar scores, predictions and bootstrap arrays are included. Model weights, large embeddings and full upstream datasets must be downloaded separately when needed.

## Reading the results

The paper reports both pooled and within-position AUROC, and a separate signed balanced-SNR evaluation. Within-position metrics control for the step index. **SNR is not AUROC**, and the SNR study's training-supported position set differs from the full AUROC comparison.

- `results/auroc/evaluation_*.json`: method definitions, fold results, and paired uncertainty for 24 methods.
- `results/snr/evaluation_*.json`: 27-method SNR results, model-predicted separation, and simultaneous contrasts.
- `results/snr/contrasts.csv`: paired SNR comparisons, including finite versus stationary memory.
- `results/snr/diagnostics_*.json`: conditional score moments and residual dependence.

The SNR bootstrap uses 20,000 attempted draws. Each GSM8K setting has 19,999 jointly defined draws because one resample lacks sufficient class support; this is documented in each result file. Intervals condition on fitted models, fixed folds and selected hyperparameters. They do not include refitting uncertainty. [Protocol and commands →](docs/experiments.md)

## Environments and hardware

| Environment | Purpose | Main components |
|:--|:--|:--|
| Repository `.venv/` | Theory, metrics, bootstrap, figures, tests | Python 3.12, NumPy, SciPy, scikit-learn, Matplotlib |
| `environments/encoder/.venv/` | Local-step encoder features | PyTorch 2.10 / CUDA 12.8, Transformers 5.14.1 |
| `environments/prm/.venv/` | Prefix-aware Qwen PRM scores | PyTorch 2.10 / CUDA 12.8, Transformers 4.44.2 |
| `formal/.lake/` | Formal certificates | Lean 4.34.0-rc2 and pinned Mathlib |

GPU inference was run with a single RTX 5090 (32 GB), using frozen models and bfloat16. Evaluation and plotting run on CPU. The two inference environments are separate because the PRM's checkpoint code requires a different Transformers interface. [GPU setup →](docs/gpu.md)

## Troubleshooting

| Symptom | What to do |
|:--|:--|
| `uv: command not found` | Reopen the terminal after installation. See the installer's PATH message. |
| `ModuleNotFoundError` | Run through `uv run --locked`, from the repository root. |
| Dependency lock mismatch | Use the supplied `pyproject.toml` and `uv.lock` together; run `uv sync --locked`. |
| Missing `features_*.npz` | Use the included cached-score route, or extract embeddings as described in the GPU guide. |
| CUDA unavailable / out of memory | Check `nvidia-smi`; follow the GPU guide and reduce encoder batch size. |
| Lean cannot find `Mathlib` | Run the dependency/cache commands in `formal/` before checking the file. |
| A long-running command seems quiet | Full bootstrap and simulation runs can take several minutes or longer; outputs are written on completion. |

## Data and dependencies

Dataset text and pretrained models retain their upstream licenses and conditions. The included mathematical trajectories derive from Math-Shepherd. Source links, download commands and label semantics are documented in [Data](docs/data.md). Third-party libraries are installed by uv; Lean and Mathlib are managed separately by elan and Lake.
