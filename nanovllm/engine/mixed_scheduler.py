"""V3: decode-first mixed batches with incremental KV allocation.

Keep the v2 scheduler untouched. Only published, computed blocks are reusable.
Plans own their blocks until execution commits; preemption never touches a
request already selected for the current batch.
"""
from time import perf_counter

from nanovllm.engine.scheduler import PrefillWork, Scheduler, SchedulerOutput
from nanovllm.engine.sequence import SequenceStatus


class MixedScheduler(Scheduler):
    mixed_execution = True

    def _reserve(self, seq, token_end, protected):
        while not self.block_manager.reserve_through(seq, token_end):
            victim = next((s for s in reversed(self.running)
                           if s is not seq and s not in protected), None)
            if victim is None:
                return False
            self.preempt(victim)
        return True

    def _schedule_chunked(self):
        budget = self.max_num_batched_tokens
        decode, prefill, protected = [], [], set()
        # Pending decode tokens have strict priority over partial/new prefills.
        for seq in list(self.running):
            if budget == 0 or len(protected) >= self.max_num_seqs:
                break
            if seq not in self.running or not seq.is_decoding:
                continue
            assert seq.num_computed_tokens == len(seq) - 1
            if not self._reserve(seq, len(seq), protected):
                # Let already planned requests execute and release capacity.
                if protected:
                    continue
                raise RuntimeError("Request decode cannot fit in the KV pool")
            decode.append(seq)
            protected.add(seq)
            budget -= 1

        # Continue partial prefills before admitting waiting requests.
        for seq in list(self.running):
            if budget == 0 or len(protected) >= self.max_num_seqs:
                break
            if seq not in self.running or not seq.is_prefilling:
                continue
            work = self._make_prefill_work(seq, budget)
            if not self._reserve(seq, work.token_end, protected):
                capacity = (len(seq.block_table) + len(self.block_manager.free_block_ids)) * self.block_manager.block_size
                if capacity <= seq.num_computed_tokens:
                    continue
                work = PrefillWork(seq, work.token_start, min(work.token_end, capacity))
                assert self.block_manager.reserve_through(seq, work.token_end)
            prefill.append(work)
            protected.add(seq)
            budget -= work.num_tokens

        while (self.waiting and budget > 0 and len(self.running) < self.max_num_seqs
               and len(protected) < self.max_num_seqs):
            seq = self.waiting[0]
            bm = self.block_manager
            if seq.replay_target > len(bm.blocks) * bm.block_size:
                raise RuntimeError("Request prefill cannot fit in the KV pool")
            bm.acquire_computed_prefix(seq)
            work = self._make_prefill_work(seq, budget)
            capacity = (len(seq.block_table) + len(bm.free_block_ids)) * bm.block_size
            if capacity <= work.token_start:
                bm.deallocate(seq)
                seq.num_computed_tokens = 0
                break
            work = PrefillWork(seq, work.token_start, min(work.token_end, capacity))
            assert bm.reserve_through(seq, work.token_end)
            if seq.first_scheduled_time is None:
                seq.first_scheduled_time = perf_counter()
            if not seq.prefix_cache_accounted:
                self.prefix_cache_hit_tokens += seq.num_cached_tokens
                self.prefix_cache_prompt_tokens += seq.num_prompt_tokens
                seq.prefix_cache_accounted = True
            self.waiting.popleft()
            self.running.append(seq)
            seq.status = SequenceStatus.RUNNING
            protected.add(seq)
            prefill.append(work)
            budget -= work.num_tokens

        self._update_peaks()
        if not protected:
            raise RuntimeError("No progress possible with current KV capacity")
        return SchedulerOutput(decode, prefill, len(decode), sum(w.num_tokens for w in prefill))
