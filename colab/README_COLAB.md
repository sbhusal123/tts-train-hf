# Google Colab Setup — Nepali TTS QLoRA (`nepalgetonline/ngo-nepali-tts-v1`)

Self-contained folder for testing QLoRA fine-tuning of **`nepalgetonline/ngo-nepali-tts-v1`** on the unseen **OpenSLR 43 (`ne_np_female`)** dataset in Google Colab (T4 / L4 / A100 GPU).

## Files in this folder
- `nepali_tts_qlora_colab.ipynb` — ready-to-run Colab notebook
- `prepare_openslr43.py` — downloads/extracts OpenSLR 43 and builds `data/metadata.csv`
- `prepare_ngo_openslr43.py` — resamples to 24 kHz & pre-encodes 12 Hz audio codes
- `train_ngo_qlora.py` — 4-bit NF4 QLoRA trainer (`~2.3 GB` peak VRAM, well within T4 15 GB!)
- `test_ngo_tts.py` — generates a 24 kHz Nepali test clip
- `requirements_colab.txt` — pinned Colab dependencies

## Quick Start
1. Open [Google Colab](https://colab.research.google.com/) and upload `nepali_tts_qlora_colab.ipynb`.
2. Switch runtime to **GPU**: `Runtime → Change runtime type → T4 GPU`.
3. Upload the 4 `.py` scripts and `requirements_colab.txt` into `/content/` (or mount Google Drive and point to this folder).
4. Run the notebook cells top to bottom!
