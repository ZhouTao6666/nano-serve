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
                seq.status = SequenceStatus.ABORTED

                self.total_aborts += 1
                self._update_peaks()
                return True

        # Do not count an abort when no matching request exists.
        return False

    def schedule(self) -> SchedulerOutput:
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
            self.block_manager.allocate(seq)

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
                    token_start=seq.num_cached_tokens,
                    token_end=seq.num_prompt_tokens,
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

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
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
