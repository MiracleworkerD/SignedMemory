# Optional GPU score extraction

[← Overview](../README.md) · [Evaluation commands](experiments.md)

The supplied scalar caches are enough for the matched-SNR evaluation. Follow this guide only to regenerate encoder embeddings or PRM scores. Commands below run from the repository root on **Linux x86-64**, including GPU-enabled WSL2.

## Hardware and environments

The reported extraction used an RTX 5090 with 32 GB VRAM, frozen weights, bfloat16 and SDPA attention. No model training is required. Install a compatible NVIDIA driver, then check the GPU before starting:

```bash
nvidia-smi
```

Avoid starting inference when another workload occupies the available memory. Model downloads also require tens of GB of disk space. The uv environments use PyTorch's CUDA 12.8 wheels; a separate CUDA compiler toolkit is not required for these inference scripts.

Create the two independent environments:

```bash
uv sync --locked --project environments/encoder
uv sync --locked --project environments/prm
```

Each project gets its own `.venv/`; neither changes the CPU environment. The PRM checkpoint uses Transformers 4.44.2, whereas encoder extraction uses Transformers 5.14.1. Do not combine the two environments.

Check CUDA in each:

```bash
uv run --locked --project environments/encoder python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run --locked --project environments/prm python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The final value should be `True` before running extraction.

## Download the models

The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) is supplied by the encoder environment. These commands download into explicit repository-local folders:

```bash
uv run --locked --project environments/encoder hf download Qwen/Qwen2.5-7B-Instruct --local-dir models/general7b
uv run --locked --project environments/encoder hf download Qwen/Qwen2.5-Math-1.5B-Instruct --local-dir models/math1p5b
uv run --locked --project environments/encoder hf download Qwen/Qwen2.5-Math-PRM-7B --local-dir models/qwen-prm-7b
```

Extraction reads these local checkpoints. Model weights are not stored in this repository. The PRM uses its upstream checkpoint's custom code through `trust_remote_code=True`.

## Local-step encoder features

The fixed sample manifests in `results/probes/sample*.json` already contain the exact questions, steps and labels. Keep them in place to preserve the sampled problems. They avoid a full-dataset download for extraction.

```bash
uv run --locked --project environments/encoder python scripts/extract_encoder_features.py --model models/general7b --name general7b --task MATH --batch-size 4
uv run --locked --project environments/encoder python scripts/extract_encoder_features.py --model models/math1p5b --name math1p5b --task MATH --batch-size 12
uv run --locked --project environments/encoder python scripts/extract_encoder_features.py --model models/general7b --name gsm_general7b --task GSM8K --batch-size 4
uv run --locked --project environments/encoder python scripts/extract_encoder_features.py --model models/math1p5b --name gsm_math1p5b --task GSM8K --batch-size 12
```

Outputs are `results/probes/features_<name>.npz` and metadata JSON. If memory is insufficient, reduce `--batch-size` to 1. The model remains frozen and the sample unchanged. The encoder input is the problem plus the current step; the aggregator supplies historical score information.

## Prefix-aware PRM scores

```bash
uv run --locked --project environments/prm python scripts/extract_prefix_prm.py --model models/qwen-prm-7b
```

The script reads both fixed manifests, applies the checkpoint's chat format and step separator, and writes `results/auroc/prefix_prm_math.npz` and `prefix_prm_gsm.npz`. Scores use the full causal reasoning prefix. It records context-length exclusions, timing, peak allocation, and a prefix-causality check in the accompanying protocol JSON. It uses batch size one.

Proceed to [Full model evaluation](experiments.md#full-model-evaluation) in the CPU environment. Floating-point differences across GPU architectures and checkpoint updates may change final digits; the bundled scalar caches define the supplied evaluation inputs.
