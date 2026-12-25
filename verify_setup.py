"""Quick environment check for Nepali TTS fine-tuning under a 5 GB VRAM budget."""

import importlib
import sys


def check_package(name: str) -> bool:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "ok")
        print(f"  [OK] {name:<24} {ver}")
        return True
    except Exception as exc:
        print(f"  [FAIL] {name:<22} {exc}")
        return False


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print("\nChecking required packages:")
    pkgs = [
        "torch",
        "torchaudio",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "qwen_tts",
        "soundfile",
        "librosa",
    ]
    results = [check_package(p) for p in pkgs]

    print("\nChecking GPU / CUDA:")
    import torch

    print(f"  torch.version.cuda      : {torch.version.cuda}")
    print(f"  torch.cuda.is_available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"  Device                  : {props.name}")
        print(f"  Total VRAM              : {vram_gb:.2f} GB")
        print(f"  Compute capability      : {props.major}.{props.minor}")
    else:
        print("  WARNING: CUDA GPU not detected.")
        print("  Ensure the NVIDIA driver is installed and loaded (test with `nvidia-smi`).")

    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
