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
from nanovllm.engine.scheduler import (
    Scheduler,
    PrefillWork,
)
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
        if config.enable_chunked_prefill and config.chunked_prefill_version == "v3":
            from nanovllm.engine.mixed_scheduler import MixedScheduler
            self.scheduler = MixedScheduler(config)
        else:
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

    def _run_model_micro_batch(
        self,
        method_name: str,
        payload,
        model_label: str,
    ):
        if self.enable_nvtx:
            torch.cuda.nvtx.range_push(
                model_label
            )

        try:
            return self.model_runner.call(
                method_name,
                payload,
            )
        finally:
            if self.enable_nvtx:
                torch.cuda.nvtx.range_pop()

    def _postprocess_batch(
        self,
        seqs: list[Sequence],
        token_ids: list[int],
    ):
        if not seqs:
            return [], []

        assert len(seqs) == len(token_ids)

        if self.enable_nvtx:
            torch.cuda.nvtx.range_push(
                "scheduler.postprocess"
            )

        try:
            self.scheduler.postprocess(
                seqs,
                token_ids,
            )
        finally:
            if self.enable_nvtx:
                torch.cuda.nvtx.range_pop()

        events = []

        for seq, token_id in zip(
            seqs,
            token_ids,
        ):
            finish_reason = None

            if seq.is_finished:
                finish_reason = (
                    "stop"
                    if (
                        not seq.ignore_eos
                        and token_id
                        == self.scheduler.eos
                    )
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
                    first_scheduled_time=(
                        seq.first_scheduled_time
                    ),
                    first_token_time=(
                        seq.first_token_time
                    ),
                    token_time=(
                        seq.token_timestamps[-1]
                    ),
                    finished_time=(
                        seq.finished_time
                    ),
                )
            )

        outputs = [
            (
                seq.seq_id,
                seq.completion_token_ids,
            )
            for seq in seqs
            if seq.is_finished
        ]

        return events, outputs


    def _execute_decode(
        self,
        seqs: list[Sequence],
    ):
        assert seqs

        for seq in seqs:
            # 已采样但尚未计算的 token 正好有一个。
            assert (
                seq.num_computed_tokens
                == len(seq) - 1
            )

        token_ids = self._run_model_micro_batch(
            "run_decode",
            seqs,
            f"model.decode:batch={len(seqs)}",
        )

        assert token_ids is not None
        assert len(token_ids) == len(seqs)

        # forward 成功后才能提交进度。
        # 必须在 postprocess append 下一个 token 前完成。
        for seq in seqs:
            seq.advance_computed_tokens(1)

            self.scheduler.block_manager \
                .publish_computed_blocks(seq)

        return self._postprocess_batch(
            seqs,
            token_ids,
        )

    def _execute_prefill(
        self,
        prefill_work: list[PrefillWork],
    ):
        assert prefill_work

        for work in prefill_work:
            assert (
                work.seq.num_computed_tokens
                == work.token_start
            )

        sampled_results = (
            self._run_model_micro_batch(
                "run_prefill",
                prefill_work,
                (
                    "model.prefill:"
                    f"batch={len(prefill_work)}:"
                    f"tokens={sum(work.num_tokens for work in prefill_work)}"
                ),
            )
        )

        assert sampled_results is not None
        assert (
            len(sampled_results)
            == len(prefill_work)
        )

        # 先为所有成功执行的 chunk 提交进度。
        for work in prefill_work:
            seq = work.seq

            assert (
                seq.num_computed_tokens
                == work.token_start
            )

            seq.advance_computed_tokens(
                work.num_tokens
            )

            assert (
                seq.num_computed_tokens
                == work.token_end
            )

            self.scheduler.block_manager \
                .publish_computed_blocks(seq)

        final_seqs = []
        final_token_ids = []

        for work, token_id in zip(
            prefill_work,
            sampled_results,
        ):
            if token_id is None:
                # 中间 chunk 或 decode 抢占后的 KV 重放不采样。
                assert (
                    work.token_end < work.seq.num_prompt_tokens
                    or work.seq.num_completion_tokens > 0
                )
                continue

            # 只有最终 chunk 才能产生采样 token。
            assert (
                work.token_end
                == work.seq.num_prompt_tokens
            )
            assert (
                work.seq.num_computed_tokens
                == work.seq.num_prompt_tokens
            )

            final_seqs.append(work.seq)
            final_token_ids.append(token_id)

        # 全部都是中间 chunk 时，不调用 postprocess。
        if not final_seqs:
            return [], []

        return self._postprocess_batch(
            final_seqs,
            final_token_ids,
        )

    def step_with_event_batches(self):
        if getattr(self.scheduler, "mixed_execution", False):
            plan = self.scheduler.schedule()
            if not plan.prefill_work:
                # Preserve specialized CUDA Graph decode when there is no
                # prefill to mix. Mixed/prefill batches use one eager forward.
                events, outputs = self._execute_decode(plan.decode_seqs)
                yield events, outputs, -len(plan.decode_seqs)
                return
            work = [PrefillWork(seq, seq.num_computed_tokens, len(seq))
                    for seq in plan.decode_seqs] + plan.prefill_work
            results = self._run_model_micro_batch(
                "run_mixed", work, f"model.mixed:tokens={plan.num_scheduled_tokens}",
            )
            assert results is not None and len(results) == len(work)
            sampled_seqs, token_ids = [], []
            for item, token_id in zip(work, results):
                assert item.seq.num_computed_tokens == item.token_start
                item.seq.advance_computed_tokens(item.num_tokens)
                self.scheduler.block_manager.publish_computed_blocks(item.seq)
                if token_id is not None:
                    sampled_seqs.append(item.seq)
                    token_ids.append(token_id)
            events, outputs = self._postprocess_batch(sampled_seqs, token_ids)
            yield events, outputs, plan.num_scheduled_tokens
            return
        if self.scheduler.enable_chunked_prefill:
            # Complete graph-backed decode before admitting prefill, so
            # finished decodes release KV blocks in this same step.
            decode_seqs = (
                self.scheduler.schedule_chunked_decode()
            )

            if decode_seqs:
                events, outputs = self._execute_decode(
                    decode_seqs
                )
                yield events, outputs, -len(decode_seqs)

            prefill_work = (
                self.scheduler.schedule_chunked_prefill(
                    len(decode_seqs)
                )
            )

            if prefill_work:
                events, outputs = self._execute_prefill(
                    prefill_work
                )
                yield (
                    events,
                    outputs,
                    sum(work.num_tokens for work in prefill_work),
                )

            assert decode_seqs or prefill_work
            return

        if self.enable_nvtx:
            torch.cuda.nvtx.range_push(
                "scheduler.schedule"
            )

        try:
            scheduler_output = (
                self.scheduler.schedule()
            )
        finally:
            if self.enable_nvtx:
                torch.cuda.nvtx.range_pop()

        assert (
            scheduler_output.decode_seqs
            or scheduler_output.prefill_work
        )

        # 生成器在这里执行 decode，然后暂停。
        # 调用方处理完 decode events 后，才会继续
        # 执行后面的 prefill micro-batch。
        if scheduler_output.decode_seqs:
            events, outputs = (
                self._execute_decode(
                    scheduler_output.decode_seqs
                )
            )

            yield (
                events,
                outputs,
                -scheduler_output.num_decode_tokens,
            )

        if scheduler_output.prefill_work:
            events, outputs = (
                self._execute_prefill(
                    scheduler_output.prefill_work
                )
            )

            yield (
                events,
                outputs,
                scheduler_output.num_prefill_tokens,
            )

    def step_with_events(self):
        all_events = []
        all_outputs = []

        num_prefill_tokens = 0
        num_decode_tokens = 0

        for events, outputs, num_tokens in (
            self.step_with_event_batches()
        ):
            all_events.extend(events)
            all_outputs.extend(outputs)

            if num_tokens > 0:
                num_prefill_tokens += num_tokens
            else:
                num_decode_tokens += -num_tokens

        # mixed step 仍沿用原来的显示语义：
        # 只要执行了 prefill，就返回 prefill token 数；
        # 否则返回负的 decode token 数。
        if num_prefill_tokens > 0:
            reported_num_tokens = (
                num_prefill_tokens
            )
        else:
            reported_num_tokens = (
                -num_decode_tokens
            )

        return (
            all_events,
            all_outputs,
            reported_num_tokens,
        )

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
