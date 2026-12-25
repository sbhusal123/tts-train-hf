# Google Colab Guide — Nepali TTS QLoRA (`nepalgetonline/ngo-nepali-tts-v1`)

Run **4-bit NF4 QLoRA** fine-tuning of **`nepalgetonline/ngo-nepali-tts-v1`** (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, 24 kHz) on the **unseen OpenSLR 43 (`ne_np_female`)** dataset in Google Colab.

> **Before starting:** In Colab, go to `Runtime → Change runtime type → T4 GPU` (uses ~2.3–3.0 GB VRAM).

---

## 1. Check GPU
```bash
!nvidia-smi
```

## 2. Clone this repo
```bash
!git clone https://github.com/sbhusal123/tts-train-hf.git
%cd tts-train-hf/colab
```

## 3. Install dependencies
```bash
!pip install -q -r requirements_colab.txt
!pip uninstall -y -q datasets || true
```
*(Removing Colab's preinstalled `datasets` prevents a `BucketNotFoundError` version conflict with `huggingface-hub==0.36.2` pinned by `qwen-tts`.)*

## 4. Download & prepare OpenSLR 43 (unseen dataset)
```bash
!mkdir -p data/openslr43
!curl -L -C - -o data/openslr43/ne_np_female.zip https://www.openslr.org/resources/43/ne_np_female.zip
!unzip -o -q data/openslr43/ne_np_female.zip -d data/openslr43/extracted
!python prepare_openslr43.py
!head -n 5 data/metadata.csv
```

## 5. Pre-encode audio to 24 kHz / 12 Hz codes
```bash
# Use --max_samples 200 for a quick test, or 0 for all ~1,855 clips
!python prepare_ngo_openslr43.py --max_duration_sec 8.0 --max_samples 0
```

## 6. Dry-run QLoRA VRAM check
```bash
!python train_ngo_qlora.py --dry_run --max_vram_gb 14.0
```

## 7. Train QLoRA & merge BF16 checkpoint
```bash
!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_ngo_qlora.py \
  --model nepalgetonline/ngo-nepali-tts-v1 \
  --train_jsonl data/ngo_openslr43_codes.jsonl \
  --output_dir outputs/ngo-nepali-qlora \
  --max_vram_gb 14.0 \
  --lr 1e-5 \
  --epochs 3 \
  --batch_size 1 \
  --grad_accum 8 \
  --merge_and_save outputs/ngo-nepali-merged-bf16
```

## 8. Generate & listen to Nepali audio
```python
from IPython.display import Audio, display

!python test_ngo_tts.py --model nepalgetonline/ngo-nepali-tts-v1 --speaker nepal_female --out outputs/base_nepali.wav
display(Audio("outputs/base_nepali.wav"))

!python test_ngo_tts.py --model outputs/ngo-nepali-merged-bf16 --speaker nepal_female --out outputs/ft_nepali.wav
display(Audio("outputs/ft_nepali.wav"))
```

## 9. Download the trained LoRA adapter (~40–80 MB)
```python
!zip -r outputs/ngo_nepali_lora_adapter.zip outputs/ngo-nepali-qlora/lora_adapter
from google.colab import files
files.download("outputs/ngo_nepali_lora_adapter.zip")
```

---

## Files in `colab/`
- `nepali_tts_qlora_colab.ipynb` — notebook version of these exact steps
- `prepare_openslr43.py` — builds `data/metadata.csv`
- `prepare_ngo_openslr43.py` — resamples to 24 kHz & encodes 12 Hz audio codes
- `train_ngo_qlora.py` — 4-bit NF4 QLoRA trainer + BF16 merge
- `test_ngo_tts.py` — quick 24 kHz inference test
- `requirements_colab.txt` — pinned Colab dependencies
