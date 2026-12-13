"""Prepare WikiText-103 (train + val) with a clean 8,192-vocab BPE tokenizer
(matching Whistle's vocabulary scale) saved as memory-mapped uint16 arrays.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "wikitext103_8k"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = OUT_DIR / "tokenizer.json"
    train_bin = OUT_DIR / "train.bin"
    val_bin = OUT_DIR / "val.bin"

    if train_bin.exists() and val_bin.exists() and tok_path.exists():
        print("[Data] Already prepared at", OUT_DIR)
        return

    print("[Data] Downloading Salesforce/wikitext (wikitext-103-raw-v1)...", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    train_texts = [t for t in ds["train"]["text"] if t.strip()]
    val_texts = [t for t in ds["validation"]["text"] if t.strip()]
    print(f"[Data] Non-empty lines: train={len(train_texts):,}, val={len(val_texts):,}", flush=True)

    # Train 8,192-vocab ByteLevel BPE tokenizer on first 150k lines (super fast!)
    print("[Data] Training 8,192-vocab ByteLevel BPE tokenizer...", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=8192,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
    )
    tok.train_from_iterator(train_texts[:150000], trainer=trainer)
    tok.save(str(tok_path))
    eos_id = tok.token_to_id("<|endoftext|>")
    print(f"[Data] Tokenizer saved ({tok.get_vocab_size()} tokens, eos={eos_id})", flush=True)

    def encode_split(texts: list[str], out_path: Path, max_tokens: int | None = None) -> int:
        chunks: list[np.ndarray] = []
        total = 0
        batch_size = 4096
        for i in range(0, len(texts), batch_size):
            batch = [t + "\n" for t in texts[i : i + batch_size]]
            encs = tok.encode_batch(batch)
            ids = []
            for e in encs:
                ids.extend(e.ids)
            arr = np.array(ids, dtype=np.uint16)
            chunks.append(arr)
            total += len(arr)
            if max_tokens and total >= max_tokens:
                break
        full = np.concatenate(chunks)
        if max_tokens:
            full = full[:max_tokens]
        full.tofile(str(out_path))
        print(f"[Data] Wrote {out_path.name}: {len(full):,} tokens ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        return int(len(full))

    # 40M train tokens is plenty for 20+ fast multi-epoch / single-epoch 10M-param micro-LM experiments!
    n_train = encode_split(train_texts, train_bin, max_tokens=40_000_000)
    n_val = encode_split(val_texts, val_bin, max_tokens=None)

    meta = {
        "dataset": "Salesforce/wikitext:wikitext-103-raw-v1",
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "train_tokens": n_train,
        "val_tokens": n_val,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[Data] Done!", meta, flush=True)


if __name__ == "__main__":
    main()
