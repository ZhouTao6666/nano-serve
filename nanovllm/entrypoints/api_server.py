import argparse
import json
import os
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from nanovllm.engine.async_llm_engine import AsyncLLMEngine
from nanovllm.sampling_params import SamplingParams
from time import perf_counter

class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str | list[int]
    max_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=1.0, ge=0)
    ignore_eos: bool = False
    stream: bool = False


def create_app(
    model_path: str,
    **engine_kwargs,
) -> FastAPI:
    max_model_len = engine_kwargs.get("max_model_len", 4096)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
    )
    tokenizer_length = len(tokenizer)

    engine = AsyncLLMEngine(
        model_path,
        **engine_kwargs,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await engine.start()
        app.state.engine = engine
        yield
        await engine.close()

    app = FastAPI(
        title="NanoServe",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health():
        if not engine.is_running:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "engine_error": engine.failure_message,
                },
            )

        return {
            "status": "ok",
            "engine_running": True,
        }

    @app.get("/metrics")
    async def metrics():
        return await engine.get_metrics()

    async def create_non_streaming_response(
        request_id: int,
        body: CompletionRequest,
        prompt_tokens: int,
    ):
        final_text = ""
        completion_tokens = 0
        finish_reason = None
        server_timing = None

        async for output in engine.stream(request_id):
            if output.error is not None:
                raise RuntimeError(output.error)

            if output.token_id is not None:
                completion_tokens += 1

            final_text = output.full_text
            finish_reason = output.finish_reason
            server_timing = output.server_timing

        return {
            "id": f"cmpl-{request_id}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": body.model or model_path,
            "choices": [
                {
                    "text": final_text,
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "nanovllm": {
                "request_id": request_id,
                "server_timing": server_timing,
            },
        }

    async def create_streaming_response(
        request_id: int,
        body: CompletionRequest,
    ):
        try:
            async for output in engine.stream(request_id):
                if output.error is not None:
                    error_data = {
                        "error": {
                            "message": output.error,
                            "type": "engine_error",
                        }
                    }
                    yield f"data: {json.dumps(error_data)}\n\n"
                    return

                chunk = {
                    "id": f"cmpl-{request_id}",
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": body.model or model_path,
                    "choices": [
                        {
                            "text": output.text,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": output.finish_reason,
                        }
                    ],
                    "nanovllm": {
                        "request_id": output.request_id,
                        "token_id": output.token_id,
                        "server_timing": output.server_timing,
                    },
                }

                yield (
                    "data: "
                    + json.dumps(chunk, ensure_ascii=False)
                    + "\n\n"
                )

            yield "data: [DONE]\n\n"

        finally:
            await engine.abort_request(request_id)

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest):
        server_arrival_time = perf_counter()

        if isinstance(body.prompt, str):
            prompt_token_ids = tokenizer.encode(body.prompt)
        else:
            prompt_token_ids = body.prompt

            invalid_token_ids = [
                token_id
                for token_id in prompt_token_ids
                if token_id < 0 or token_id >= tokenizer_length
            ]

            if invalid_token_ids:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "prompt contains invalid token IDs; "
                        f"first invalid token ID: {invalid_token_ids[0]}"
                    ),
                )

        if not prompt_token_ids:
            raise HTTPException(
                status_code=400,
                detail="prompt must contain at least one token",
            )

        requested_tokens = len(prompt_token_ids) + body.max_tokens
        if requested_tokens > max_model_len:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"prompt tokens ({len(prompt_token_ids)}) + "
                    f"max_tokens ({body.max_tokens}) exceeds "
                    f"max_model_len ({max_model_len})"
                ),
            )

        sampling_params = SamplingParams(
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            ignore_eos=body.ignore_eos,
        )

        try:
            request_id = await engine.add_request(
                body.prompt,
                sampling_params,
                arrival_time=server_arrival_time,
            )
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
            ) from exc

        if body.stream:
            return StreamingResponse(
                create_streaming_response(
                    request_id,
                    body,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )

        try:
            response = await create_non_streaming_response(
                request_id,
                body,
                prompt_tokens=len(prompt_token_ids),
            )
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
            ) from exc

        return JSONResponse(response)

    return app


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--num-kv-cache-blocks",
        type=int,
        default=-1,
        help="Fix KV capacity for reproducible comparisons (-1: auto).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
    )

    parser.add_argument(
        "--enable-nvtx",
        action="store_true",
    )

    parser.add_argument(
        "--enable-chunked-prefill",
        action="store_true",
        help=(
            "Enable decode-first scheduling with token-budgeted "
            "chunked prefill."
        ),
    )
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=256,
        help=(
            "Maximum number of prompt tokens assigned to one "
            "request in a prefill chunk."
        ),
    )

    parser.add_argument(
        "--chunked-prefill-version", choices=["v2", "v3"], default="v2",
        help="v2: split graph decode/eager prefill; v3: mixed eager + incremental KV",
    )
    parser.add_argument(
        "--moe-backend", choices=("eager", "fused", "fused-host"),
        default=os.environ.get("NANOSERVE_MOE_BACKEND", "eager"),
        help="Qwen3 MoE expert implementation (default: eager)",
    )
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    args = parser.parse_args()

    if args.prefill_chunk_size <= 0:
        parser.error(
            "--prefill-chunk-size must be greater than 0"
        )
    if args.max_num_seqs <= 0:
        parser.error("--max-num-seqs must be greater than 0")
    if args.num_kv_cache_blocks != -1 and args.num_kv_cache_blocks <= 0:
        parser.error("--num-kv-cache-blocks must be positive or -1")

    app = create_app(
        model_path=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        num_kvcache_blocks=args.num_kv_cache_blocks,
        enforce_eager=args.enforce_eager,
        moe_backend=args.moe_backend,
        enable_expert_parallel=args.enable_expert_parallel,
        enable_nvtx=args.enable_nvtx,
        enable_chunked_prefill=(
            args.enable_chunked_prefill
        ),
        prefill_chunk_size=args.prefill_chunk_size,
        chunked_prefill_version=args.chunked_prefill_version,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=1,
    )


if __name__ == "__main__":
    main()
