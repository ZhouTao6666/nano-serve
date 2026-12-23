"""Audit untruncated first-turn ShareGPT lengths and freeze comparison inputs.

Uses raw completion prompts (no chat template), matching our completion API.
Outputs reference-response lengths, not predictions of model generation length.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import transformers
from transformers import AutoTokenizer


def first_pair(record):
    if not isinstance(record, dict):
        return None
    turns = record.get("conversations")
    if not isinstance(turns, list) or len(turns) < 2:
        return None
    user, assistant = turns[:2]
    if not isinstance(user, dict) or not isinstance(assistant, dict):
        return None
    if user.get("from") != "human" or assistant.get("from") != "gpt":
        return None
    prompt, response = user.get("value"), assistant.get("value")
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None
    if not prompt.strip() or not response.strip():
        return None
    return prompt, response


def stats(values):
    if not values:
        return {"count": 0}
    return {
        "count": len(values), "min": int(min(values)),
        "mean": float(np.mean(values)), "max": int(max(values)),
        **{f"p{p}": float(np.percentile(values, p)) for p in (50, 90, 95, 99)},
    }


def distribution(rows):
    result = {
        name: stats([r[name] for r in rows])
        for name in ("input_tokens", "output_tokens", "total_tokens")
    }
    edges = (0, 256, 512, 1024, 1536, 2048, 4096, 8192, float("inf"))
    result["input_bins"] = {}
    for low, high in zip(edges, edges[1:]):
        group = [r for r in rows if low < r["input_tokens"] <= high]
        label = f"{low + 1}-{high}" if high != float("inf") else "8193+"
        result["input_bins"][label] = {
            "count": len(group),
            "percent": 100 * len(group) / len(rows) if rows else 0,
            "output_tokens": stats([r["output_tokens"] for r in group]),
        }
    return result


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def file_sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("sample-size must be positive")
    # Refuse to overwrite a previously frozen experiment.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with args.dataset.open(encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise ValueError("Expected a JSON array")
    rows = []
    invalid = Counter()
    for index, record in enumerate(records):
        pair = first_pair(record)
        if pair is None:
            invalid["invalid_or_empty_first_human_gpt_pair"] += 1
            continue
        prompt, response = pair
        # encode() defaults match LLMEngine's raw string path. No truncation.
        input_tokens = len(tokenizer.encode(prompt, truncation=False))
        output_tokens = len(tokenizer.encode(response, add_special_tokens=False,
                                             truncation=False))
        if input_tokens == 0 or output_tokens == 0:
            invalid["zero_token_length"] += 1
            continue
        rows.append({
            "source_index": index, "source_id": record.get("id"),
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        })
        if len(rows) % 10000 == 0:
            print(f"Tokenized {len(rows)} valid pairs", flush=True)

    with args.dataset.open("rb") as stream:
        source_hash = file_sha256(stream)
    tokenizer_hashes = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        path = args.model / name
        if path.exists():
            with path.open("rb") as stream:
                tokenizer_hashes[name] = file_sha256(stream)
    report = {
        "dataset": str(args.dataset.resolve()), "dataset_sha256": source_hash,
        "model": str(args.model.resolve()), "tokenizer_sha256": tokenizer_hashes,
        "transformers_version": transformers.__version__,
        "prompt_format": "raw first human message; no chat template; no truncation",
        "output_policy": "reference first gpt response tokens; no special tokens; use ignore_eos for fixed-work replay",
        "seed": args.seed, "sample_size": args.sample_size,
        "raw_records": len(records), "valid_pairs": len(rows),
        "excluded": dict(invalid), "full_distribution": distribution(rows),
        "limits": {},
    }
    with (args.output_dir / "all_lengths.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for limit in (2048, 4096, 8192):
        eligible = [r for r in rows if r["total_tokens"] <= limit]
        sample = random.Random(args.seed).sample(eligible, min(args.sample_size, len(eligible)))
        filename = f"requests_{limit}_seed{args.seed}.jsonl"
        with (args.output_dir / filename).open("x", encoding="utf-8") as stream:
            for request_index, row in enumerate(sample):
                prompt, _ = first_pair(records[row["source_index"]])
                token_ids = tokenizer.encode(prompt, truncation=False)
                assert len(token_ids) == row["input_tokens"]
                item = {
                    **row, "request_index": request_index,
                    "prompt": token_ids, "prompt_text": prompt,
                    "scheduled_offset": 0.0,
                }
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        with (args.output_dir / filename).open("rb") as stream:
            manifest_hash = file_sha256(stream)
        report["limits"][str(limit)] = {
            "eligible": len(eligible),
            "retention_percent_valid": 100 * len(eligible) / len(rows) if rows else 0,
            "retention_percent_raw": 100 * len(eligible) / len(records) if records else 0,
            "excluded_input_over_limit": sum(r["input_tokens"] > limit for r in rows),
            "excluded_total_only": sum(r["input_tokens"] <= limit < r["total_tokens"] for r in rows),
            "eligible_distribution": distribution(eligible),
            "sample_distribution": distribution(sample),
            "manifest": filename, "manifest_sha256": manifest_hash,
        }
    write_json(args.output_dir / "summary.json", report)
    print(json.dumps({"raw_records": len(records), "valid_pairs": len(rows),
                      "excluded": dict(invalid),
                      "full_distribution": report["full_distribution"],
                      "limits": {k: {name: value for name, value in v.items()
                                     if not name.endswith("distribution")}
                                 for k, v in report["limits"].items()}}, indent=2))


if __name__ == "__main__":
    main()
