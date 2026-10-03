import json
import os

from nanovllm import LLM, SamplingParams


MODEL_PATH = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
REFERENCE_PATH = "benchmarks/results/hf_reference.json"


def main():
    with open(REFERENCE_PATH, encoding="utf-8") as f:
        records = json.load(f)

    prompt_token_ids = [
        record["prompt_token_ids"]
        for record in records
    ]

    llm = LLM(
        MODEL_PATH,
        enforce_eager=True,
        tensor_parallel_size=1,
    )

    params = SamplingParams(
        temperature=0,
        max_tokens=16,
        ignore_eos=False,
    )

    outputs = llm.generate(
        prompt_token_ids,
        params,
        use_tqdm=False,
    )

    failed = False

    for record, output in zip(records, outputs):
        expected = record["completion_token_ids"]
        actual = output["token_ids"]

        if actual != expected:
            failed = True

            mismatch_index = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(actual, expected))
                    if a != b
                ),
                min(len(actual), len(expected)),
            )

            print(f"FAIL: {record['prompt']!r}")
            print(f"first mismatch: {mismatch_index}")
            print(f"expected: {expected}")
            print(f"actual:   {actual}")
        else:
            print(f"PASS: {record['prompt']!r}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
