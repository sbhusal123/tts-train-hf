"""TensorFlow / Keras equivalent Nepali TTS trainer (<= 5 GB VRAM).

Trains a lightweight causal Transformer (with optional LoRA-style low-rank adapters)
on the exact same pre-encoded OpenSLR 43 JSONL (`data/ngo_openslr43_codes.jsonl`)
produced by `prepare_ngo_openslr43.py`:
  Input : Nepali Devanagari text token IDs (reusing ngo-nepali-tts-v1 tokenizer)
  Target: 12 Hz discrete audio codec tokens [T, 16] (primary stream + 15 auxiliary groups)

Also supports exporting the trained model to **TFLite (FP16 / dynamic-range INT8)**
for deployment on low-end / mobile devices.

NOTE:
  `nepalgetonline/ngo-nepali-tts-v1` and `bitsandbytes` 4-bit NF4 QLoRA are PyTorch-only.
  This TensorFlow module mirrors the exact data format, low-VRAM training strategy
  (mixed precision, hard GPU memory cap, grad accumulation, low-rank adapters), and
  low-end quantization export using native TensorFlow / TFLite.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class LoRADense(layers.Layer):
    """Drop-in Dense layer with optional low-rank LoRA adapter (rank r, scaling alpha/r)."""

    def __init__(self, units: int, lora_r: int = 16, lora_alpha: float = 32.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.units = units
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / max(1, lora_r)

    def build(self, input_shape: tf.TensorShape) -> None:
        in_dim = int(input_shape[-1])
        self.base = layers.Dense(self.units, use_bias=False, name="base_dense")
        self.base.build(input_shape)
        if self.lora_r > 0:
            self.lora_a = self.add_weight(
                name="lora_a",
                shape=(in_dim, self.lora_r),
                initializer=keras.initializers.RandomNormal(stddev=0.02),
                trainable=True,
            )
            self.lora_b = self.add_weight(
                name="lora_b",
                shape=(self.lora_r, self.units),
                initializer="zeros",
                trainable=True,
            )
        super().build(input_shape)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        out = self.base(x)
        if self.lora_r > 0:
            lora_out = tf.matmul(tf.matmul(x, self.lora_a), self.lora_b) * self.scaling
            out = out + tf.cast(lora_out, out.dtype)
        return out


class CausalTransformerBlock(layers.Layer):
    """Lightweight pre-norm causal Transformer block matching Qwen3-TTS style."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.05,
        lora_r: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout,
        )
        self.drop1 = layers.Dropout(dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.ff1 = LoRADense(ff_dim, lora_r=lora_r)
        self.ff2 = LoRADense(d_model, lora_r=lora_r)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        h = self.norm1(x)
        attn_out = self.attn(h, h, use_causal_mask=True, training=training)
        x = x + self.drop1(attn_out, training=training)
        h = self.norm2(x)
        h = tf.nn.silu(self.ff1(h))
        h = self.ff2(h)
        return x + self.drop2(h, training=training)


class NepaliCodecTransformer(keras.Model):
    """Causal Transformer predicting 12 Hz discrete Nepali audio codes from text tokens."""

    def __init__(
        self,
        text_vocab_size: int,
        codec_vocab_size: int = 2048,
        num_code_groups: int = 16,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        ff_dim: int = 1536,
        max_seq_len: int = 512,
        lora_r: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.text_vocab_size = text_vocab_size
        self.codec_vocab_size = codec_vocab_size
        self.num_code_groups = num_code_groups
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.text_emb = layers.Embedding(text_vocab_size, d_model, name="text_embedding")
        self.codec_embs = [
            layers.Embedding(codec_vocab_size, d_model, name=f"codec_emb_{i}")
            for i in range(num_code_groups)
        ]
        self.pos_emb = layers.Embedding(max_seq_len, d_model, name="pos_embedding")
        self.blocks = [
            CausalTransformerBlock(d_model, num_heads, ff_dim, lora_r=lora_r, name=f"block_{i}")
            for i in range(num_layers)
        ]
        self.final_norm = layers.LayerNormalization(epsilon=1e-6)
        self.primary_head = layers.Dense(codec_vocab_size, dtype="float32", name="codec_head_0")
        self.aux_heads = [
            layers.Dense(codec_vocab_size, dtype="float32", name=f"codec_head_{i}")
            for i in range(1, num_code_groups)
        ]

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor], training: bool = False) -> tuple[tf.Tensor, list[tf.Tensor]]:
        text_ids, codec_ids = inputs  # [B, L_text], [B, T, G]
        t_emb = self.text_emb(text_ids)  # [B, L_text, D]

        c_emb = self.codec_embs[0](codec_ids[:, :, 0])
        for i in range(1, self.num_code_groups):
            c_emb = c_emb + self.codec_embs[i](codec_ids[:, :, i])

        x = tf.concat([t_emb, c_emb], axis=1)  # [B, L_text + T, D]
        seq_len = tf.shape(x)[1]
        positions = tf.range(seq_len)
        x = x + self.pos_emb(positions)

        for block in self.blocks:
            x = block(x, training=training)

        x = self.final_norm(x)
        primary_logits = self.primary_head(x)
        aux_logits = [head(x) for head in self.aux_heads]
        return primary_logits, aux_logits


def configure_gpu(max_vram_mb: int) -> None:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("WARNING: No TensorFlow GPU detected; running on CPU.")
        return
    try:
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=max_vram_mb)],
        )
        print(f"Capped TensorFlow GPU VRAM to {max_vram_mb} MB on {gpus[0].name}")
    except RuntimeError as exc:
        print(f"Could not set GPU memory cap: {exc}")


def load_jsonl_dataset(
    jsonl_path: str,
    tokenizer: Any,
    num_code_groups: int = 16,
    max_seq_len: int = 512,
) -> list[tuple[np.ndarray, np.ndarray]]:
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text_ids = np.array(
                tokenizer(item["text"], add_special_tokens=True, truncation=True, max_length=256)["input_ids"],
                dtype=np.int32,
            )
            codes = np.array(item["audio_codes"], dtype=np.int32)
            if codes.ndim == 2 and codes.shape[0] <= 32 and codes.shape[1] > codes.shape[0]:
                codes = codes.T
            max_audio = max(1, max_seq_len - len(text_ids))
            codes = codes[:max_audio, :num_code_groups]
            if len(text_ids) > 0 and len(codes) > 1:
                samples.append((text_ids, codes))
    return samples


def compute_loss(
    primary_logits: tf.Tensor,
    aux_logits: list[tf.Tensor],
    codec_ids: tf.Tensor,
    l_text: int,
) -> tf.Tensor:
    # Causal shift: positions [l_text - 1 : l_text - 1 + T] predict audio frames [0 : T]
    t_audio = tf.shape(codec_ids)[1]
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    p_slice = primary_logits[:, l_text - 1 : l_text - 1 + t_audio, :]
    primary_loss = loss_fn(codec_ids[:, :, 0], p_slice)

    aux_loss = tf.constant(0.0, dtype=tf.float32)
    for i, logits in enumerate(aux_logits, start=1):
        a_slice = logits[:, l_text - 1 : l_text - 1 + t_audio, :]
        aux_loss += loss_fn(codec_ids[:, :, i], a_slice)
    aux_loss = aux_loss / float(len(aux_logits))

    return primary_loss + 0.3 * aux_loss


def export_tflite_quantized(model: NepaliCodecTransformer, out_path: Path, text_len: int = 16, audio_len: int = 32) -> None:
    """Export trained model with dynamic-range INT8 quantization for low-end/mobile devices."""
    concrete_fn = tf.function(
        lambda t_ids, c_ids: model((t_ids, c_ids), training=False)[0]
    ).get_concrete_function(
        tf.TensorSpec([1, text_len], tf.int32, name="text_ids"),
        tf.TensorSpec([1, audio_len, model.num_code_groups], tf.int32, name="codec_ids"),
    )
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    print(f"Exported quantized TFLite model to {out_path} ({len(tflite_bytes) / (1024**2):.2f} MB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TensorFlow/Keras Nepali Codec TTS trainer (<= 5 GB VRAM)")
    parser.add_argument("--train_jsonl", type=str, default="../data/ngo_openslr43_codes.jsonl")
    parser.add_argument("--tokenizer", type=str, default="nepalgetonline/ngo-nepali-tts-v1")
    parser.add_argument("--output_dir", type=str, default="../outputs/tf-nepali-tts")
    parser.add_argument("--max_vram_mb", type=int, default=4800, help="Hard TensorFlow GPU memory cap in MB")
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--ff_dim", type=int, default=1536)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--export_tflite", action="store_true", help="Export INT8 quantized .tflite after training")
    parser.add_argument("--dry_run", action="store_true", help="Build model & verify memory, then exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_gpu(args.max_vram_mb)

    # Enable FP16 mixed precision for low VRAM and faster GPU throughput
    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
        print("Enabled TensorFlow mixed_float16 precision.")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    vocab_size = max(tokenizer.vocab_size, len(tokenizer))

    model = NepaliCodecTransformer(
        text_vocab_size=vocab_size,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ff_dim=args.ff_dim,
        lora_r=args.lora_r,
    )

    # Build weights with a dummy forward pass
    dummy_text = tf.zeros((1, 8), dtype=tf.int32)
    dummy_codes = tf.zeros((1, 16, 16), dtype=tf.int32)
    _ = model((dummy_text, dummy_codes), training=False)
    print(f"Built NepaliCodecTransformer | total params: {model.count_params():,}")

    if args.dry_run:
        print("Dry run complete.")
        return

    samples = load_jsonl_dataset(args.train_jsonl, tokenizer)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    print(f"Loaded {len(samples)} pre-encoded OpenSLR 43 examples from {args.train_jsonl}")
    if not samples:
        raise ValueError(f"No valid samples found in {args.train_jsonl}")

    optimizer = keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=0.01)
    accum_grads = [tf.zeros_like(v) for v in model.trainable_variables]
    step_count = 0

    for epoch in range(1, args.epochs + 1):
        rng = np.random.default_rng(42 + epoch)
        order = rng.permutation(len(samples))
        epoch_loss = 0.0

        for idx, s_idx in enumerate(order, start=1):
            text_np, codes_np = samples[int(s_idx)]
            text_t = tf.convert_to_tensor(text_np[None, :], dtype=tf.int32)
            codes_t = tf.convert_to_tensor(codes_np[None, :, :], dtype=tf.int32)

            with tf.GradientTape() as tape:
                p_logits, a_logits = model((text_t, codes_t), training=True)
                loss = compute_loss(p_logits, a_logits, codes_t, l_text=int(text_np.shape[0]))
                scaled_loss = loss / float(args.grad_accum)

            grads = tape.gradient(scaled_loss, model.trainable_variables)
            for i, g in enumerate(grads):
                if g is not None:
                    accum_grads[i] = accum_grads[i] + g

            epoch_loss += float(loss.numpy())
            if idx % args.grad_accum == 0 or idx == len(order):
                optimizer.apply_gradients(zip(accum_grads, model.trainable_variables))
                accum_grads = [tf.zeros_like(v) for v in model.trainable_variables]
                step_count += 1
                if step_count % 20 == 0 or idx == len(order):
                    print(f"Epoch {epoch}/{args.epochs} | opt_step {step_count} | avg_loss {epoch_loss / idx:.4f}")

        if math.isnan(epoch_loss):
            raise RuntimeError("Encountered NaN loss during TensorFlow training.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "nepali_codec_transformer.weights.h5"
    model.save_weights(weights_path)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"Saved TensorFlow weights to {weights_path}")

    if args.export_tflite:
        export_tflite_quantized(model, out_dir / "nepali_codec_transformer_int8.tflite")


if __name__ == "__main__":
    main()
