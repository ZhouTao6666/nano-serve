from types import SimpleNamespace

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.mixed_scheduler import MixedScheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def scheduler(blocks=16, budget=8, chunk=3):
    return MixedScheduler(SimpleNamespace(
        max_num_seqs=4, max_num_batched_tokens=budget,
        enable_chunked_prefill=True, prefill_chunk_size=chunk, eos=-1,
        num_kvcache_blocks=blocks, kvcache_block_size=4,
    ))


def commit(s, plan):
    for seq in plan.decode_seqs:
        seq.advance_computed_tokens(1)
        s.block_manager.publish_computed_blocks(seq)
        s.postprocess([seq], [42])
    for w in plan.prefill_work:
        w.seq.advance_computed_tokens(w.num_tokens)
        s.block_manager.publish_computed_blocks(w.seq)
        if w.seq.num_completion_tokens == 0 and w.token_end == w.seq.num_prompt_tokens:
            s.postprocess([w.seq], [42])


def test_incremental_non_aligned_chunks_and_abort():
    s = scheduler()
    seq = Sequence(list(range(10)), block_size=4)
    s.add(seq)
    plan = s.schedule()
    assert len(seq.block_table) == 1  # not ceil(10/4) == 3
    commit(s, plan)
    plan = s.schedule()
    assert len(seq.block_table) == 2
    assert seq.num_computed_tokens == 3
    commit(s, plan)
    assert s.abort(seq.seq_id)
    assert len(s.block_manager.free_block_ids) == 16


def test_mixed_decode_first_and_budget():
    s = scheduler(budget=4)
    a = Sequence([1, 2], block_size=4)
    s.add(a)
    commit(s, s.schedule())
    b = Sequence(list(range(20)), block_size=4)
    s.add(b)
    plan = s.schedule()
    assert plan.decode_seqs == [a]
    assert plan.prefill_work[0].seq is b
    assert plan.num_scheduled_tokens == 4
    assert len(b.block_table) == 1


def test_published_prefix_reuse_and_last_token_recompute():
    bm = BlockManager(4, 4)
    a = Sequence(list(range(8)), block_size=4)
    assert bm.reserve_through(a, 8)
    a.advance_computed_tokens(8)
    bm.publish_computed_blocks(a)
    bm.deallocate(a)
    b = Sequence(list(range(8)), block_size=4)
    bm.acquire_computed_prefix(b)
    assert b.num_computed_tokens == 4
    assert len(b.block_table) == 1
    assert bm.reserve_through(b, 7)
    assert len(b.block_table) == 2


def test_uncomputed_kv_is_never_a_prefix_hit():
    bm = BlockManager(4, 4)
    a = Sequence(list(range(8)), block_size=4)
    assert bm.reserve_through(a, 8)
    b = Sequence(list(range(8)), block_size=4)
    bm.acquire_computed_prefix(b)
    assert b.num_computed_tokens == 0
    assert not b.block_table


def test_pressure_preemption_replay_makes_progress_without_duplicate_tokens():
    s = scheduler(blocks=4, chunk=3)
    seqs = [Sequence(list(range(i, i+9)), SamplingParams(max_tokens=3, ignore_eos=True), block_size=4)
            for i in (0, 20, 40)]
    for seq in seqs:
        s.add(seq)
    for _ in range(100):
        if s.is_finished():
            break
        plan = s.schedule()
        planned = plan.decode_seqs + [w.seq for w in plan.prefill_work]
        assert len(set(planned)) == len(planned)
        assert all(seq in s.running for seq in planned)
        commit(s, plan)
    assert s.is_finished()
    assert s.total_preemptions > 0
    assert all(seq.num_completion_tokens == 3 for seq in seqs)
    assert len(s.block_manager.free_block_ids) == 4
