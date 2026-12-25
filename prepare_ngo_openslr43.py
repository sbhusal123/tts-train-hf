"""Pre-encode OpenSLR 43 (unseen by ngo-nepali-tts-v1) into 24 kHz / 12 Hz audio codes.

Pre-computing discrete audio codes once keeps the QLoRA training loop well under 5 GB VRAM
because the speech tokenizer doesn't need to stay resident on the GPU during training.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

TARGET_SR = 24000
DEFAULT_MODEL = "nepalgetonline/ngo-nepali-tts-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-encode OpenSLR 43 for ngo-nepali-tts-v1 QLoRA")
    parser.add_argument("--csv", type=str, default="data/metadata.csv")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out_jsonl", type=str, default="data/ngo_openslr43_codes.jsonl")
    parser.add_argument("--out_wav_dir", type=str, default="data/openslr43_24k")
    parser.add_argument("--max_duration_sec", type=float, default=8.0)
    parser.add_argument("--max_samples", type=int, default=0, help="0 = encode all valid clips")
    return parser.parse_args()


def load_24k_mono(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    return audio


def main() -> None:
    args = parse_args()
    out_wav_dir = Path(args.out_wav_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str]] = []
    with open(args.csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            audio_p = (row.get("audio") or "").strip()
            text = (row.get("text") or "").strip()
            if not audio_p or not text or not os.path.exists(audio_p):
                continue
            info = sf.info(audio_p)
            dur = info.frames / info.samplerate
            if 0.5 <= dur <= args.max_duration_sec:
                rows.append((audio_p, text))

    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    print(f"Prepared {len(rows)} OpenSLR 43 clips (0.5s–{args.max_duration_sec}s) for 24 kHz encoding.")

    # Download only the bundled speech_tokenizer subfolder so Qwen3TTSTokenizer
    # reads speech_tokenizer/config.json rather than the root qwen3_tts config.json.
    from huggingface_hub import snapshot_download
    from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Downloading/loading speech tokenizer from {args.model}/speech_tokenizer on {device}...")
    local_repo = snapshot_download(args.model, allow_patterns=["speech_tokenizer/*"])
    tok_dir = str(Path(local_repo) / "speech_tokenizer")
    tokenizer = Qwen3TTSTokenizer.from_pretrained(
        tok_dir,
        device_map=device,
    )

    written = 0
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for idx, (src_path, text) in enumerate(rows, start=1):
            wav_24k = load_24k_mono(src_path)
            dst_wav = out_wav_dir / Path(src_path).name
            if not dst_wav.exists():
                sf.write(dst_wav, wav_24k, TARGET_SR)

            with torch.no_grad():
                enc = tokenizer.encode(str(dst_wav))
            # Handle both tensor and object outputs across qwen-tts versions
            codes = getattr(enc, "audio_codes", enc)
            if isinstance(codes, list):
                codes = codes[0]
            if hasattr(codes, "detach"):
                codes = codes.detach().cpu().tolist()

            record = {
                "audio": str(dst_wav),
                "text": text,
                "speaker": "nepal_female",
                "audio_codes": codes,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if idx % 50 == 0 or idx == len(rows):
                print(f"  Encoded {idx}/{len(rows)}")

    print(f"Saved {written} pre-encoded examples to {out_jsonl}")


if __name__ == "__main__":
    main()
