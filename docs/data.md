# Data and labels

[← Overview](../README.md) · [Experiment commands](experiments.md)

## Included evaluation inputs

`results/probes/sample.json` and `sample_gsm8k.json` contain one Math-Shepherd trajectory for each of 1,000 MATH and 1,000 GSM8K problems. Each record contains the question, generated steps and binary labels; `1` denotes the negative/error label. Keep these manifests to reproduce the fixed sample.

Scalar score caches and problem/step/fold identifiers are included under `results/auroc/`. Model weights, encoder embeddings and complete upstream datasets are not included. NumPy archives contain arrays; read them with `numpy.load` without enabling pickle.

Math-Shepherd labels describe rollout-derived solvability, not expert verification of logical validity. A negative-to-positive transition is therefore not by itself evidence of logical self-correction.

## Full-dataset transition measurements

These downloads are needed for `scripts/measurement_utils.py`, not for the cached-score quick start. Commands below use Linux/macOS/WSL and run from the repository root.

### Math-Shepherd

Source: [peiyi9979/Math-Shepherd](https://huggingface.co/datasets/peiyi9979/Math-Shepherd). The measurement uses the first converted training parquet shard, 329,763 rows; it does not represent the second shard or the complete release.

```bash
mkdir -p data/math_shepherd
curl -L --fail 'https://huggingface.co/datasets/peiyi9979/Math-Shepherd/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet' -o data/math_shepherd/shard0.parquet
```

The loader validates numbering, label counts, problem text and step-marker alignment. The measured file contains both MATH and GSM8K; their transition rates are reported separately. Hugging Face's [parquet listing](https://datasets-server.huggingface.co/parquet?dataset=peiyi9979%2FMath-Shepherd) describes the converted files. Generated parquet files may be refreshed upstream; the included fixed manifests preserve the evaluation sample independently of those downloads.

### PRM800K

Source and schema: [OpenAI PRM800K](https://github.com/openai/prm800k). The measurement uses phase-two training annotations:

```bash
mkdir -p data/prm800k
curl -L --fail https://raw.githubusercontent.com/openai/prm800k/main/prm800k/data/phase2_train.jsonl -o data/prm800k/phase2_train.jsonl
```

The parser matches annotated completions against `question.pre_generated_steps`, retaining a negatively rated generated step even when the chosen-completion pointer is null. QC/screening rows and ambiguous continuations are excluded. The primary label map is `-1 → 1`, `{0,+1} → 0`; neutral-label sensitivities are reported separately.

Annotations stop at errors or branch to alternatives. Consequently, natural recovery is not identifiable from these observed prefixes. The measurements describe adjacent-label hazards in selected annotated trajectories, not an unconditional model error rate.

### Run the measurements

```bash
uv run --locked python scripts/measurement_utils.py --n-boot 2000
```

The result is `results/measurements.json`, containing counts, parser exclusions, source-stratified estimates and problem-cluster intervals. The included result file allows inspection without downloading the full datasets.

## Upstream terms

Dataset records, benchmark questions and pretrained models retain their respective upstream licenses and usage conditions. See the linked dataset repositories and the Qwen model cards. This repository does not relicense those materials. No account credential is included or required for reading the bundled evaluation artifacts.
