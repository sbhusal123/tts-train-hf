"""QLoRA fine-tuning of nepalgetonline/ngo-nepali-tts-v1 (Qwen3-TTS 0.6B) on OpenSLR 43 (<= 5 GB VRAM).

Pipeline:
  1. Loads Qwen3-TTS Talker + Code Predictor quantized in 4-bit NF4 (double quant, bf16 compute).
  2. Attaches LoRA adapters (r=16, alpha=32) to attention & MLP projections.
  3. Trains with 8-bit AdamW (adamw_bnb_8bit), batch_size=1, grad_accum=8, lr=1e-5.
  4. Saves the lightweight LoRA adapter (~40-80 MB) and optionally merges back into BF16
     for post-training GGUF Q8_0 / Q4_K_M quantization (keep speech_tokenizer in FP16).

Requirements:
  - CUDA GPU driver loaded (`nvidia-smi` must show your RTX 3060).
  - Pre-encoded JSONL from: `python prepare_ngo_openslr43.py`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

DEFAULT_MODEL = "nepalgetonline/ngo-nepali-tts-v1"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class EncodedNepaliTTSDataset(Dataset):
    """Loads pre-encoded (text, 12 Hz audio_codes) examples from JSONL."""

    def __init__(self, jsonl_path: str, text_tokenizer: Any, max_tokens: int = 512) -> None:
        self.samples: list[dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        self.text_tokenizer = text_tokenizer
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.samples[idx]
        text = item["text"]
        text_ids = self.text_tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )["input_ids"].squeeze(0)

        # Keep full [T, num_code_groups] (e.g. [51, 16]) for both Talker and Code Predictor loss
        codes = torch.tensor(item["audio_codes"], dtype=torch.long)
        if codes.ndim == 2 and codes.shape[0] <= 32 and codes.shape[1] > codes.shape[0]:
            codes = codes.transpose(0, 1)

        return {
            "input_ids": text_ids,
            "audio_codes": codes[: self.max_tokens],
        }


class Qwen3TTSQLoRATrainer(Trainer):
    """Custom Trainer driving Qwen3-TTS Talker + Code Predictor (since root model has no forward())."""

    def compute_loss(self, model: Any, inputs: dict[str, torch.Tensor], return_outputs: bool = False, **kwargs: Any):
        # Unwrap PEFT wrapper to access .talker while keeping LoRA layers active
        root = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
        talker = root.talker
        device = next(talker.parameters()).device

        text_ids = inputs["input_ids"].to(device)        # [1, L_text]
        codec_ids = inputs["audio_codes"].to(device)     # [1, T, 16] or [T, 16]
        if codec_ids.ndim == 3:
            codec_ids = codec_ids.squeeze(0)             # [T, 16]

        # 1. Text embeddings projected into Talker hidden space
        text_emb = talker.text_projection(talker.get_text_embeddings()(text_ids))  # [1, L_text, H]
        l_text = text_emb.shape[1]

        # 2. Summed 16-group acoustic codec embeddings (matches Qwen3-TTS 12 Hz structure)
        codec_emb = talker.get_input_embeddings()(codec_ids[:, 0:1].unsqueeze(0)).squeeze(2)  # [1, T, H]
        cp_embs = talker.code_predictor.get_input_embeddings()
        for i in range(1, codec_ids.shape[1]):
            codec_emb = codec_emb + cp_embs[i - 1](codec_ids[:, i : i + 1].unsqueeze(0)).squeeze(2)
        codec_emb = codec_emb.to(text_emb.dtype)
        t_audio = codec_emb.shape[1]

        # 3. Concatenate [text, audio] and compute causal Talker loss on primary codec stream
        # requires_grad_(True) ensures gradient checkpointing preserves autograd graph for LoRA adapters
        inputs_embeds = torch.cat([text_emb, codec_emb], dim=1)  # [1, L_text + T, H]
        if model.training and not inputs_embeds.requires_grad:
            inputs_embeds.requires_grad_(True)
        labels = torch.full(
            (1, l_text + t_audio),
            fill_value=-100,
            dtype=torch.long,
            device=device,
        )
        labels[0, l_text:] = codec_ids[:, 0]

        talker_out = talker(
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=False,
            output_hidden_states=True,
        )
        talker_loss = talker_out.loss

        # 4. Auxiliary Code Predictor loss across all 16 codebook groups
        # qwen3_tts returns hidden_states as (tuple_of_layer_states, ...) or (tensor, None)
        hidden = None
        if talker_out.hidden_states is not None:
            for item in reversed(talker_out.hidden_states):
                if torch.is_tensor(item):
                    hidden = item
                    break
                if isinstance(item, (tuple, list)):
                    for sub in reversed(item):
                        if torch.is_tensor(sub):
                            hidden = sub
                            break
                    if hidden is not None:
                        break
        if hidden is not None:
            # Shift by 1: hidden at position (l_text - 1 .. l_text + T - 2) predicts audio frame 0 .. T-1
            audio_hidden = hidden[0, l_text - 1 : l_text - 1 + t_audio, :]  # [T, H]
            if audio_hidden.shape[0] == codec_ids.shape[0]:
                _, sub_loss = talker.forward_sub_talker_finetune(codec_ids, audio_hidden)
                loss = talker_loss + 0.3 * sub_loss
            else:
                loss = talker_loss
        else:
            loss = talker_loss

        return (loss, talker_out) if return_outputs else loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune ngo-nepali-tts-v1 (<= 5 GB VRAM)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--train_jsonl", type=str, default="data/ngo_openslr43_codes.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs/ngo-nepali-qlora")
    parser.add_argument("--max_vram_gb", type=float, default=5.0)
    parser.add_argument("--lr", type=float, default=1e-5, help="Safe Qwen3-TTS range: 2e-6 to 2e-5")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--merge_and_save", type=str, default="", help="Optional path to save merged BF16 model")
    parser.add_argument("--dry_run", action="store_true", help="Load QLoRA model & print VRAM + trainable params, then exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        print(
            "ERROR: CUDA GPU is not available (torch.cuda.is_available() == False).\n"
            "QLoRA 4-bit NF4 training requires your NVIDIA GPU.\n"
            "Fix the kernel module first:\n"
            "  sudo apt install -y linux-modules-nvidia-595-open-$(uname -r) && sudo modprobe nvidia && nvidia-smi",
            file=sys.stderr,
        )
        sys.exit(1)

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    fraction = min(1.0, args.max_vram_gb / total_vram_gb)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    print(f"Capped PyTorch CUDA memory to {min(args.max_vram_gb, total_vram_gb):.2f} GB ({fraction:.1%} of {total_vram_gb:.2f} GB)")

    import transformers.integrations.bitsandbytes as _hf_bnb
    import transformers.quantizers.base as _hf_qbase
    from qwen_tts.core.models import Qwen3TTSForConditionalGeneration
    from transformers import AutoTokenizer

    # Workaround for qwen3_tts storing a non-deepcopyable dict_keys attribute:
    # transformers' default get_keys_to_not_convert() calls deepcopy(model) and crashes.
    _orig_get_keys = _hf_bnb.get_keys_to_not_convert

    def _safe_get_keys_to_not_convert(m: Any) -> list[str]:
        try:
            return _orig_get_keys(m)
        except TypeError:
            return ["lm_head", "codec_head", "speaker_encoder"]

    _hf_bnb.get_keys_to_not_convert = _safe_get_keys_to_not_convert
    _hf_qbase.get_keys_to_not_convert = _safe_get_keys_to_not_convert

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["lm_head", "codec_head", "speaker_encoder"],
    )

    print(f"Loading {args.model} in 4-bit NF4 (QLoRA)...")
    model = Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # Target the talker + code predictor attention/MLP projections
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    allocated_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
    print(f"GPU VRAM allocated after QLoRA setup: {allocated_gb:.2f} GB")

    if args.dry_run:
        print("Dry run complete.")
        return

    if not Path(args.train_jsonl).exists():
        print(
            f"ERROR: {args.train_jsonl} not found.\n"
            "Run `python prepare_ngo_openslr43.py` first to pre-encode OpenSLR 43.",
            file=sys.stderr,
        )
        sys.exit(1)

    text_tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_ds = EncodedNepaliTTSDataset(args.train_jsonl, text_tokenizer)
    print(f"Loaded {len(train_ds)} pre-encoded OpenSLR 43 training examples.")

    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        # batch_size=1 recommended for 5 GB VRAM
        return {
            "input_ids": batch[0]["input_ids"].unsqueeze(0),
            "audio_codes": batch[0]["audio_codes"].unsqueeze(0),
        }

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        bf16=True,
        optim="adamw_bnb_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = Qwen3TTSQLoRATrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collate_fn,
    )
    trainer.train()

    adapter_dir = Path(args.output_dir) / "lora_adapter"
    model.save_pretrained(adapter_dir)
    text_tokenizer.save_pretrained(adapter_dir)
    print(f"Saved QLoRA adapter to {adapter_dir}")

    if args.merge_and_save:
        print(f"Merging LoRA into BF16 checkpoint at {args.merge_and_save} ...")
        merged = model.merge_and_unload()
        merged.save_pretrained(args.merge_and_save)
        text_tokenizer.save_pretrained(args.merge_and_save)
        print(f"Merged checkpoint saved to {args.merge_and_save}")
        print("Next: quantize Talker/CP to GGUF Q8_0 (~993 MB) or Q4_K_M (~629 MB) and keep speech_tokenizer in FP16.")


if __name__ == "__main__":
    main()
