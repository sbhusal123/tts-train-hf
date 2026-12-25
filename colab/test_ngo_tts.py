"""Quick inference test for nepalgetonline/ngo-nepali-tts-v1 (or a merged fine-tuned checkpoint)."""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Test nepalgetonline/ngo-nepali-tts-v1 inference")
    parser.add_argument("--model", type=str, default="nepalgetonline/ngo-nepali-tts-v1")
    parser.add_argument("--speaker", type=str, default="nepal_female", choices=["nepal_female", "nepal_male"])
    parser.add_argument("--text", type=str, default="नमस्ते, पोखराको हाम्रो होटलमा तपाईंलाई हार्दिक स्वागत छ।")
    parser.add_argument("--out", type=str, default="outputs/ngo_nepali_test.wav")
    args = parser.parse_args()

    device_map = "auto" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    print(f"Loading {args.model} (device_map={device_map}, dtype={dtype})...")

    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map=device_map,
        dtype=dtype,
    )

    wavs, sr = model.generate_custom_voice(
        text=args.text,
        speaker=args.speaker,
        language="Auto",
        temperature=0.7,
        top_p=0.9,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, wavs[0], sr)
    print(f"Saved 24 kHz Nepali audio to {out_path} ({sr} Hz)")


if __name__ == "__main__":
    main()
