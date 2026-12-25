# TensorFlow Equivalent — Nepali Codec TTS (`≤ 5 GB VRAM`)

> **Important note:** `nepalgetonline/ngo-nepali-tts-v1` and `bitsandbytes` 4-bit NF4 QLoRA are **PyTorch-only** (there is no official TensorFlow port of `Qwen3-TTS`). This folder provides a **TensorFlow / Keras equivalent** that reuses your **exact same pre-encoded OpenSLR 43 dataset** (`data/ngo_openslr43_codes.jsonl`).

## What's included
- `train_tf_tts.py` — Keras causal Transformer (`NepaliCodecTransformer`) with:
  - Hard GPU VRAM cap (`--max_vram_mb 4800`) + `mixed_float16`
  - **LoRA-style low-rank adapter layers** (`LoRADense`, `rank=16`, `alpha=32`)
  - Gradient accumulation (`--grad_accum 8`) and `AdamW`
  - Primary + 15 auxiliary codebook losses (`primary + 0.3 * aux`), matching the PyTorch setup
  - Optional **dynamic-range INT8 TFLite export** (`--export_tflite`) for low-end / mobile devices
- `requirements_tf.txt` — minimal TensorFlow dependencies (install into a **separate venv** so TensorFlow doesn't conflict with your PyTorch `.venv`)

## Usage
```bash
cd /home/surya/Desktop/nepali-tts-finetune/tensorflow

# Create a separate venv for TensorFlow
uv venv --python 3.12 .venv-tf
uv pip install --python .venv-tf/bin/python -r requirements_tf.txt

# 1. Dry-run build check
.venv-tf/bin/python train_tf_tts.py --dry_run

# 2. Train on the same OpenSLR 43 pre-encoded JSONL and export INT8 TFLite
.venv-tf/bin/python train_tf_tts.py \
  --train_jsonl ../data/ngo_openslr43_codes.jsonl \
  --output_dir ../outputs/tf-nepali-tts \
  --max_vram_mb 4800 \
  --epochs 3 \
  --grad_accum 8 \
  --export_tflite
```
