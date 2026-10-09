import atexit
import gc
from dataclasses import dataclass, fields
from time import perf_counter

import torch
import torch.multiprocessing as mp
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner

@dataclass(frozen=True)
class TokenEvent:
    seq_id: int
    token_id: int
    finished: bool
    finish_reason: str | None

    arrival_time: float
    admitted_time: float
    first_scheduled_time: float | None
    first_token_time: float | None
    token_time: float
    finished_time: float | None
    
class LLMEngine:

    def __init__(self, model, **kwargs):
        self._closed = False
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.block_size=config.kvcache_block_size
        self.enable_nvtx = config.enable_nvtx
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        if self._closed:
            return

        self._closed = True

        model_runner = getattr(self, "model_runner", None)
        if model_runner is not None:
            model_runner.call("exit")
            del self.model_runner
            del model_runner

        for process in self.ps:
            process.join()

        # Repeated engine construction happens in tests and can also happen
        # during an in-process service restart. Deleting the runner releases
        # its tensors, while empty_cache returns cached allocations to CUDA so
        # the next engine can size and allocate its KV cache correctly.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        atexit.unregister(self.exit)

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams,arrival_time: float | None = None) -> int:
        if arrival_time is None:
            arrival_time = perf_counter()

        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)

        admitted_time = perf_counter()
        seq = Sequence(prompt, sampling_params,block_size=self.block_size,arrival_time=arrival_time,admitted_time=admitted_time)
        self.scheduler.add(seq)
        return seq.seq_id

    def abort_request(self, seq_id: int) -> bool:
        return self.scheduler.abort(seq_id)

    def step_with_events(self):
        # Mark scheduler execution for Nsight Systems.
        if self.enable_nvtx:
            torch.cuda.nvtx.range_push("scheduler.schedule")

        try:
            scheduler_output = self.scheduler.schedule()
        finally:
            if self.enable_nvtx:
                torch.cuda.nvtx.range_pop()

        if scheduler_output.prefill_work:
            # The legacy scheduler still returns either prefill
            # work or decode work, never both in the same step.
            assert not scheduler_output.decode_seqs

            seqs = [
                work.seq
                for work in scheduler_output.prefill_work
            ]
            is_prefill = True
        else:
            assert scheduler_output.decode_seqs

            seqs = scheduler_output.decode_seqs
            is_prefill = False

        # Distinguish prefill and decode model execution.
        model_label = (
            f"model.prefill:batch={len(seqs)}"
            if is_prefill
            else f"model.decode:batch={len(seqs)}"
        )

        if self.enable_nvtx:
            torch.cuda.nvtx.range_push(model_label)

        try:
            token_ids = self.model_runner.call(
                "run",
                seqs,
                is_prefill,
            )
        finally:
            if self.enable_nvtx:
                torch.cuda.nvtx.range_pop()

        # Mark token postprocessing, completion checks, and KV release.
        if self.enable_nvtx:
            torch.cuda.nvtx.range_push("scheduler.postprocess")

        try:
            self.scheduler.postprocess(seqs, token_ids)
        finally:
            if self.enable_nvtx:
                torch.cuda.nvtx.range_pop()

        # Build output events after postprocessing.
        events = []
        for seq, token_id in zip(seqs, token_ids):
            finish_reason = None
            if seq.is_finished:
                finish_reason = (
                    "stop"
                    if not seq.ignore_eos and token_id == self.scheduler.eos
                    else "length"
                )
            events.append(
                TokenEvent(
                    seq_id=seq.seq_id,
                    token_id=token_id,
                    finished=seq.is_finished,
                    finish_reason=finish_reason,
                    arrival_time=seq.arrival_time,
                    admitted_time=seq.admitted_time,
                    first_scheduled_time=seq.first_scheduled_time,
                    first_token_time=seq.first_token_time,
                    token_time=seq.token_timestamps[-1],
                    finished_time=seq.finished_time,
                )
            )

        outputs = [
            (seq.seq_id, seq.completion_token_ids)
            for seq in seqs if seq.is_finished
        ]
        num_tokens = (
            sum(len(seq) for seq in seqs)
            if is_prefill else -len(seqs)
        )
        return events, outputs, num_tokens

    def step(self):
        _, outputs, num_tokens = self.step_with_events()
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if use_tqdm:
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()
        return outputs
