# Nepali TTS QLoRA Fine-Tuning (`nepalgetonline/ngo-nepali-tts-v1`)

Fine-tune **`nepalgetonline/ngo-nepali-tts-v1`** (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, 24 kHz) on the **unseen OpenSLR 43 (`ne_np_female`)** dataset within a **≤ 5 GB VRAM** budget using **4-bit NF4 QLoRA**.

## Project Files
- `prepare_openslr43.py` — builds `data/metadata.csv` from extracted OpenSLR 43 files.
- `prepare_ngo_openslr43.py` — resamples OpenSLR 43 to **24 kHz** and pre-encodes 12 Hz audio codes (`data/ngo_openslr43_codes.jsonl`).
- `train_ngo_qlora.py` — 4-bit NF4 QLoRA fine-tuning (`bf16` compute, LoRA `r=16, alpha=32`, `adamw_bnb_8bit`, hard-capped at `--max_vram_gb 5.0`), with `--dry_run` and `--merge_and_save`.
- `test_ngo_tts.py` — quick inference test for `nepalgetonline/ngo-nepali-tts-v1` (or your merged checkpoint).
- `verify_setup.py` — checks installed packages and CUDA/VRAM status.

## Workflow
```bash
cd /home/surya/Desktop/nepali-tts-finetune

# 1. Verify NVIDIA driver & GPU
nvidia-smi
.venv/bin/python verify_setup.py

# 2. Install qwen-tts if not yet installed
uv pip install --python .venv/bin/python qwen-tts

# 3. Quick base model test
.venv/bin/python test_ngo_tts.py

# 4. Pre-encode unseen OpenSLR 43 at 24 kHz
.venv/bin/python prepare_ngo_openslr43.py --max_duration_sec 8.0

# 5. Dry-run QLoRA VRAM check (<= 5 GB)
.venv/bin/python train_ngo_qlora.py --dry_run --max_vram_gb 5.0

# 6. Train QLoRA and merge BF16 checkpoint for GGUF Q8_0 / Q4_K_M quantization
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python train_ngo_qlora.py \
  --max_vram_gb 5.0 \
  --lr 1e-5 \
  --epochs 3 \
  --merge_and_save outputs/ngo-nepali-merged-bf16
```
