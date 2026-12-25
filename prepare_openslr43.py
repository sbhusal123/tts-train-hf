"""Download, extract, and prepare OpenSLR 43 (Nepali female TTS) into data/metadata.csv."""

from __future__ import annotations

import csv
import os
import urllib.request
import zipfile
from pathlib import Path

SLR43_URL = "https://www.openslr.org/resources/43/ne_np_female.zip"
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "openslr43"
ZIP_PATH = RAW_DIR / "ne_np_female.zip"
EXTRACT_DIR = RAW_DIR / "extracted"
METADATA_CSV = DATA_DIR / "metadata.csv"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"Already downloaded: {dest} ({dest.stat().st_size / (1024**2):.1f} MiB)")
        return

    print(f"Downloading {url} -> {dest} ...")

    def reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        pct = min(100.0, downloaded * 100.0 / total_size)
        if block_num % 1000 == 0 or downloaded >= total_size:
            print(
                f"\r  {pct:5.1f}% ({downloaded / (1024**2):.1f} / {total_size / (1024**2):.1f} MiB)",
                end="",
                flush=True,
            )

    urllib.request.urlretrieve(url, dest, reporthook=reporthook)
    print("\nDownload complete.")


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.rglob("line_index.tsv")):
        print(f"Already extracted in: {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} -> {out_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print("Extraction complete.")


def build_metadata(extract_dir: Path, metadata_csv: Path) -> None:
    index_files = list(extract_dir.rglob("line_index.tsv"))
    if not index_files:
        raise FileNotFoundError(f"Could not find line_index.tsv under {extract_dir}")

    index_path = index_files[0]
    base_dir = index_path.parent
    wav_dir = base_dir / "wavs"
    if not wav_dir.exists():
        wav_dir = base_dir

    rows: list[tuple[str, str]] = []
    missing = 0
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            utt_id, text = parts[0].strip(), parts[1].strip()
            if not utt_id or not text:
                continue
            wav_path = wav_dir / f"{utt_id}.wav"
            if not wav_path.exists():
                missing += 1
                continue
            rows.append((str(wav_path), text))

    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with metadata_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["audio", "text"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} entries to {metadata_csv} (missing wavs: {missing})")
    if rows:
        print("Sample rows:")
        for audio_p, txt in rows[:3]:
            print(f"  {os.path.basename(audio_p)} | {txt}")


def main() -> None:
    download_file(SLR43_URL, ZIP_PATH)
    extract_zip(ZIP_PATH, EXTRACT_DIR)
    build_metadata(EXTRACT_DIR, METADATA_CSV)


if __name__ == "__main__":
    main()
