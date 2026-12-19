"""Run every prompt of the benchmark on one model and save the log-probabilities.

    python scripts/run_eval.py --model Qwen/Qwen3-0.6B-Base --chunks 1    # about 10% of the items
    python scripts/run_eval.py --model Qwen/Qwen3-0.6B-Base               # all of them
    python scripts/run_eval.py --model Qwen/Qwen3-0.6B --chat             # post-trained model

The items are split into 10 chunks and each chunk is saved as its own file. A chunk that
already has a file is skipped, so after a crash or a Colab disconnect you run the same
command again. Every chunk is a small balanced sample of all sources, so --chunks 1 is a
fair preview and its results are reused by the full run.
"""
import argparse
import hashlib
import json
import platform
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alice_says.conditions import (  # noqa: E402
    ANSWERS, CHAT_INSTRUCTION, all_prompts, bias_prompts, fewshot_block)
from alice_says.readout import (  # noqa: E402
    answer_tokens, chat_prompt, load, read_batch, with_bos)

N_CHUNKS = 10


def split_items(items: list[dict]) -> list[list[dict]]:
    """Deal the entities out to the chunks like cards, separately for each kind of item.
    An entity is never split, because its true and false statement belong together."""
    entities = defaultdict(list)
    for it in items:
        entities[(it["source"], it["entity"])].append(it)
    kinds = defaultdict(list)
    for (source, _), group in entities.items():
        kinds[(source, tuple(it["label"] for it in group))].append(group)
    chunks = [[] for _ in range(N_CHUNKS)]
    for groups in kinds.values():
        random.Random(0).shuffle(groups)
        for i, group in enumerate(groups):
            chunks[i % N_CHUNKS].extend(group)
    return chunks


def full_prompt(tok, row: dict, chat: bool, shots: bool) -> str:
    """Add what the model type needs: few-shot examples for base models, chat format and an
    instruction for post-trained ones."""
    examples = fewshot_block(row["template"], lang=row["lang"]) if shots else ""
    if chat:
        return chat_prompt(tok, f"{CHAT_INSTRUCTION[row['lang']]}\n\n{examples}{row['prompt']}")
    return with_bos(tok, examples + row["prompt"])


def run_rows(tok, model, rows: list[dict], chat: bool, batch_size: int) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    parts = []
    for (_, lang), group in df.groupby(["template", "lang"], sort=False):
        answers = answer_tokens(tok, chat, ANSWERS[lang])
        results = read_batch(tok, model, group["full_prompt"].tolist(), answers, batch_size)
        parts.append(group.assign(l_true=[r.l_true for r, _ in results],
                                  l_false=[r.l_false for r, _ in results],
                                  logit=[r.logit for r, _ in results],
                                  mass=[r.mass for r, _ in results],
                                  top_token=[top for _, top in results]))
    return pd.concat(parts).sort_index().drop(columns="full_prompt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chat", action="store_true", help="post-trained model: use its chat template")
    ap.add_argument("--chat-shots", action="store_true",
                    help="robustness run: also put the 8 examples into the chat message")
    ap.add_argument("--chunks", type=int, default=N_CHUNKS, help="run only the first n chunks")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"],
                    help="default: float32 on CPU, bfloat16 on GPU (see load() for the trade-off)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "items" / "items.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    if args.chat_shots and not args.chat:
        ap.error("--chat-shots needs --chat")

    run = args.model.split("/")[-1] + ("--chat" if args.chat else "") + ("-shots" if args.chat_shots else "")
    out = args.out / run
    out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in open(args.items, encoding="utf-8")]

    print(f"loading {args.model}")
    tok, model = load(args.model, dtype=args.dtype)
    shots = args.chat_shots or not args.chat
    chunks = []
    for i, chunk_items in enumerate(split_items(items)):
        rows = [row for it in chunk_items for row in all_prompts(it)]
        if i == 0:
            rows += bias_prompts()
        for row in rows:
            row["full_prompt"] = full_prompt(tok, row, args.chat, shots)
        chunks.append(rows)

    # Results from different prompts must not end up in one table.
    text = "\n".join(row["full_prompt"] for rows in chunks for row in rows)
    meta = {"model": args.model, "revision": getattr(model.config, "_commit_hash", None),
            "chat": args.chat, "shots": shots, "prompts_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else platform.processor() or "cpu",
            "dtype": str(model.dtype), "torch": torch.__version__, "transformers": transformers.__version__,
            "seconds_per_chunk": {}}
    meta_file = out / "meta.json"
    if meta_file.exists():
        old = json.loads(meta_file.read_text())
        for key in ("prompts_sha256", "dtype", "revision"):
            if old[key] != meta[key]:
                raise SystemExit(f"{key} changed since {out} was computed. Move or delete that "
                                 "folder, then run again.")
        meta["seconds_per_chunk"] = old["seconds_per_chunk"]

    for i, rows in enumerate(chunks[:args.chunks]):
        file = out / f"chunk-{i:02}.parquet"
        if file.exists():
            print(f"chunk {i}: exists, skipped")
            continue
        start = time.time()
        df = run_rows(tok, model, rows, args.chat, args.batch_size)
        # Write under another name first, so a crash never leaves half a chunk behind.
        tmp = file.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.rename(file)
        seconds = time.time() - start
        meta["seconds_per_chunk"][str(i)] = round(seconds, 1)
        meta_file.write_text(json.dumps(meta, indent=2))
        print(f"chunk {i}: {len(df)} prompts in {seconds / 60:.1f} min, "
              f"mass below 0.5: {(df.mass < 0.5).mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
