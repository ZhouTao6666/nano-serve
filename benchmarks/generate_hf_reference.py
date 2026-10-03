import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
OUTPUT_PATH = "benchmarks/results/hf_reference.json"


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype="auto",
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()

    prompts = [
        "The capital of France is",
        "1 + 1 =",
        "CUDA is a programming platform developed by",
    ]

    records = []

    for prompt in prompts:
        input_ids = tokenizer.encode(
            prompt,
            return_tensors="pt",
        ).cuda()

        attention_mask = torch.ones_like(input_ids)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                max_new_tokens=16,
            )

        completion_ids = output_ids[0, input_ids.shape[1]:].tolist()

        records.append({
            "prompt": prompt,
            "prompt_token_ids": input_ids[0].tolist(),
            "completion_token_ids": completion_ids,
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
