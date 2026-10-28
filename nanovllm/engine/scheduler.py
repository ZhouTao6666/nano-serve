from collections import deque
from dataclasses import dataclass

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from time import perf_counter

@dataclass(frozen=True)
class PrefillWork:
    seq:Sequence
    token_start: int
    token_end: int

    @property
    def num_tokens(self) -> int:
        return self.token_end-self.token_start

@dataclass
class SchedulerOutput:
    decode_seqs: list[Sequence]
    prefill_work: list[PrefillWork]
    num_decode_tokens: int
    num_prefill_tokens: int

    @property
    def num_scheduled_tokens(self) -> int:
        return (
            self.num_decode_tokens
            + self.num_prefill_tokens
        )



class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.enable_chunked_prefill = (
            config.enable_chunked_prefill
        )
        self.prefill_chunk_size = config.prefill_chunk_size
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

        self.total_requests = 0
        self.completed_requests = 0
        self.total_aborts = 0
        self.total_preemptions = 0

        self.prefix_cache_hit_tokens = 0
        self.prefix_cache_prompt_tokens = 0

        self.peak_waiting_requests = 0
        self.peak_running_requests = 0
        self.peak_used_kv_blocks = 0

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)
        self.total_requests += 1
        self._update_peaks()

    def _update_peaks(self):
        self.peak_waiting_requests = max(
            self.peak_waiting_requests,
            len(self.waiting),
        )
        self.peak_running_requests = max(
            self.peak_running_requests,
            len(self.running),
        )
        self.peak_used_kv_blocks = max(
            self.peak_used_kv_blocks,
            len(self.block_manager.used_block_ids),
        )

    def abort(self, seq_id: int) -> bool:
        # Waiting requests have not allocated KV cache yet.
        for seq in self.waiting:
            if seq.seq_id == seq_id:
                self.waiting.remove(seq)
                seq.status = SequenceStatus.ABORTED

                self.total_aborts += 1
                self._update_peaks()
                return True

        # Running requests must release their KV cache blocks.
        for seq in self.running:
            if seq.seq_id == seq_id:
                self.running.remove(seq)
                self.block_manager.deallocate(seq)

                # The request no longer owns valid KV entries after
                # deallocation.
                seq.num_computed_tokens = 0
                seq.status = SequenceStatus.ABORTED

                self.total_aborts += 1
                self._update_peaks()
                return True

        # Do not count an abort when no matching request exists.
        return False

    def schedule(self) -> SchedulerOutput:
        if self.enable_chunked_prefill:
            return self._schedule_chunked()

        return self._schedule_legacy()

    def _schedule_legacy(self) -> SchedulerOutput:
        # Preserve the legacy prefill-first policy for now.
        scheduled_seqs: list[Sequence] = []
        num_seqs = 0
        num_batched_tokens = 0

        while (
            self.waiting
            and num_seqs < self.max_num_seqs
        ):
            seq = self.waiting[0]

            if (
                num_batched_tokens + len(seq)
                > self.max_num_batched_tokens
                or not self.block_manager.can_allocate(seq)
            ):
                break

            if seq.first_scheduled_time is None:
                seq.first_scheduled_time = perf_counter()

            num_seqs += 1
            self.block_manager.allocate(
                seq,
                publish_new_blocks=(seq.num_completion_tokens == 0),
            )

            if seq.num_cached_tokens > 0:
                seq.advance_computed_tokens(
                    seq.num_cached_tokens
                )

            # num_cached_tokens is valid only after allocate().
            # Account for each request once to avoid double
            # counting after preemption.
            if not seq.prefix_cache_accounted:
                self.prefix_cache_hit_tokens += (
                    seq.num_cached_tokens
                )
                self.prefix_cache_prompt_tokens += (
                    seq.num_prompt_tokens
                )
                seq.prefix_cache_accounted = True

            num_batched_tokens += (
                len(seq) - seq.num_cached_tokens
            )

            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)
            self._update_peaks()

        if scheduled_seqs:
            prefill_work = [
                PrefillWork(
                    seq=seq,
                    token_start=seq.num_computed_tokens,
                    token_end=seq.replay_target,
                )
                for seq in scheduled_seqs
            ]

            return SchedulerOutput(
                decode_seqs=[],
                prefill_work=prefill_work,
                num_decode_tokens=0,
                num_prefill_tokens=sum(
                    work.num_tokens
                    for work in prefill_work
                ),
            )

        # Preserve the legacy decode path.
        while (
            self.running
            and num_seqs < self.max_num_seqs
        ):
            seq = self.running.popleft()

            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

                # may_append() may allocate a new block for
                # decode.
                self._update_peaks()

        assert scheduled_seqs

        self.running.extendleft(
            reversed(scheduled_seqs)
        )

        return SchedulerOutput(
            decode_seqs=scheduled_seqs,
            prefill_work=[],
            num_decode_tokens=len(scheduled_seqs),
            num_prefill_tokens=0,
        )

    def _schedule_chunked_decode(
        self,
    ) -> list[Sequence]:
        scheduled: list[Sequence] = []

        # Iterate over a snapshot because preemption may modify
        # the running deque.
        for seq in list(self.running):
            if len(scheduled) >= self.max_num_seqs:
                break

            if seq not in self.running:
                continue

            if not seq.is_decoding:
                continue

            # A sampled token must exist before a decode forward.
            if seq.num_computed_tokens >= len(seq):
                continue

            while not self.block_manager.can_append(seq):
                victim = next(
                    (
                        candidate
                        for candidate in reversed(
                            self.running
                        )
                        if candidate is not seq
                        and candidate not in scheduled
                    ),
                    None,
                )

                if victim is None:
                    self.preempt(seq)
                    break

                self.preempt(victim)
            else:
                self.block_manager.may_append(
                    seq,
                    publish_completed_block=False,
                )
                scheduled.append(seq)
                self._update_peaks()

        return scheduled

    def _make_prefill_work(
        self,
        seq: Sequence,
        token_budget: int,
    ) -> PrefillWork | None:
        if token_budget <= 0:
            return None

        if not seq.is_prefilling:
            return None

        num_tokens = min(
            seq.remaining_prefill_tokens,
            self.prefill_chunk_size,
            token_budget,
        )

        if num_tokens <= 0:
            return None

        return PrefillWork(
            seq=seq,
            token_start=seq.num_computed_tokens,
            token_end=(
                seq.num_computed_tokens
                + num_tokens
            ),
        )

    def _admit_waiting_for_chunked_prefill(
        self,
        seq: Sequence,
    ) -> None:
        assert self.waiting
        assert self.waiting[0] is seq
        assert seq.num_computed_tokens == 0
        assert not seq.block_table

        if seq.first_scheduled_time is None:
            seq.first_scheduled_time = perf_counter()

        # Correctness MVP: reserve the complete prompt KV
        # capacity even though only one chunk is computed.
        self.block_manager.allocate(
            seq,
            publish_new_blocks=False,
        )

        # Prefix cache hits already have valid KV entries.
        if seq.num_cached_tokens > 0:
            seq.advance_computed_tokens(
                seq.num_cached_tokens
            )

        if not seq.prefix_cache_accounted:
            self.prefix_cache_hit_tokens += (
                seq.num_cached_tokens
            )
            self.prefix_cache_prompt_tokens += (
                seq.num_prompt_tokens
            )
            seq.prefix_cache_accounted = True

        # BlockManager must preserve at least one uncached prompt
        # token so the final prompt logits can be produced.
        assert seq.num_computed_tokens < seq.replay_target

        seq.status = SequenceStatus.RUNNING
        self.waiting.popleft()
        self.running.append(seq)
        self._update_peaks()

    def _schedule_chunked(self) -> SchedulerOutput:
        # Retain the combined plan for direct Scheduler users. The online
        # engine schedules prefill only after executing this decode plan,
        # so blocks released by finished decodes can be reused immediately.
        decode_seqs = self.schedule_chunked_decode()
        prefill_work = self.schedule_chunked_prefill(
            len(decode_seqs)
        )

        assert decode_seqs or prefill_work

        output = SchedulerOutput(
            decode_seqs=decode_seqs,
            prefill_work=prefill_work,
            num_decode_tokens=len(decode_seqs),
            num_prefill_tokens=sum(
                work.num_tokens
                for work in prefill_work
            ),
        )

        assert (
            output.num_scheduled_tokens
            <= self.max_num_batched_tokens
        )

        return output

    def schedule_chunked_decode(self) -> list[Sequence]:
        assert self.enable_chunked_prefill
        return self._schedule_chunked_decode()

    def schedule_chunked_prefill(
        self,
        num_decode_tokens: int,
    ) -> list[PrefillWork]:
        assert self.enable_chunked_prefill
        token_budget = (
            self.max_num_batched_tokens
            - num_decode_tokens
        )
        assert token_budget >= 0

        prefill_work: list[PrefillWork] = []

        # Continue already-admitted partial prefills before
        # admitting new requests.
        for seq in list(self.running):
            if token_budget <= 0:
                break

            if (
                len(prefill_work)
                >= self.max_num_seqs
            ):
                break

            work = self._make_prefill_work(
                seq,
                token_budget,
            )

            if work is None:
                continue

            prefill_work.append(work)
            token_budget -= work.num_tokens

        # Admit new requests in FCFS order. Because decode and
        # prefill are separate micro-batches, max_num_seqs is
        # applied independently to each list.
        while (
            self.waiting
            and token_budget > 0
            and len(prefill_work) < self.max_num_seqs
            and len(self.running) < self.max_num_seqs
        ):
            seq = self.waiting[0]

            if not self.block_manager.can_allocate(seq):
                break

            self._admit_waiting_for_chunked_prefill(
                seq
            )

            work = self._make_prefill_work(
                seq,
                token_budget,
            )

            assert work is not None

            prefill_work.append(work)
            token_budget -= work.num_tokens

        return prefill_work

    def preempt(self, seq: Sequence):
        if seq in self.running:
            self.running.remove(seq)
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)

        # All request-owned KV entries are invalid after
        # deallocation. Prefix hits will be discovered again
        # when the request is admitted later.
        seq.num_computed_tokens = 0

        self.waiting.appendleft(seq)

        self.total_preemptions += 1
        self._update_peaks()

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None:
        for seq, token_id in zip(seqs, token_ids):
            token_time = perf_counter()

            seq.append_token(token_id)
            seq.token_timestamps.append(token_time)

            if seq.first_token_time is None:
                seq.first_token_time = token_time

            if (
                (not seq.ignore_eos and token_id == self.eos)
                or seq.num_completion_tokens == seq.max_tokens
            ):
                seq.finished_time = token_time
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)

                self.completed_requests += 1
                self._update_peaks()
