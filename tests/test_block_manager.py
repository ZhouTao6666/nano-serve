from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
# Run with: python -m pytest tests/test_block_manager.py -v
# Test block allocation and deallocation.
def test_allocate_blocks():
    manager=BlockManager(
        num_blocks=8,
        block_size=4,
    )
    seq=Sequence(
        [1,2,3,4,5,6],
        block_size=4,
    )

    assert manager.can_allocate(seq)

    manager.allocate(seq)

    assert len(seq.block_table)==2
    assert len(manager.used_block_ids)==2
    assert len(manager.free_block_ids)==6

    for block_id in seq.block_table:
        assert manager.blocks[block_id].ref_count==1

def test_deallocate_blocks():
    manager=BlockManager(
        num_blocks=8,
        block_size=4,
    )
    seq=Sequence(
        [1,2,3,4,5,6],
        block_size=4,
    )

    manager.allocate(seq)
    allocated_ids=list(seq.block_table)

    manager.deallocate(seq)

    assert seq.block_table==[]
    assert seq.num_cached_tokens==0
    assert len(manager.used_block_ids)==0
    assert len(manager.free_block_ids)==8

    for block_id in allocated_ids:
        assert manager.blocks[block_id].ref_count==0

# may_append() allocates a new block after the existing block becomes full.
def test_append_allocates_new_block():
    manager=BlockManager(
        num_blocks=8,
        block_size=4,
    )
    seq=Sequence(
        [1,2,3,4],
        block_size=4,
    )

    manager.allocate(seq)

    assert len(seq.block_table)==1
    assert len(manager.free_block_ids)==7

    # Simulate generation of the fifth token during decode.
    seq.append_token(5)

    assert manager.can_append(seq)
    manager.may_append(seq)

    assert len(seq.block_table)==2
    assert len(manager.free_block_ids)==6
    assert seq.last_block_num_tokens==1

# A partially filled block must not trigger another allocation.
def test_append_reuses_partial_block():
    manager = BlockManager(
        num_blocks=8,
        block_size=4,
    )
    seq = Sequence(
        [1, 2, 3, 4],
        block_size=4,
    )

    manager.allocate(seq)

    seq.append_token(5)
    manager.may_append(seq)
    num_blocks_after_first_append = len(seq.block_table)

    seq.append_token(6)
    manager.may_append(seq)

    assert len(seq.block_table) == num_blocks_after_first_append
    assert seq.last_block_num_tokens == 2

# Test a prefix-cache hit.
def test_prefix_cache_hit():
    manager = BlockManager(
        num_blocks=8,
        block_size=4,
    )

    first = Sequence(
        [1, 2, 3, 4, 5, 6],
        block_size=4,
    )

    manager.allocate(first)
    first_prefix_block_id = first.block_table[0]
    manager.deallocate(first)

    second = Sequence(
        [1, 2, 3, 4, 9, 10],
        block_size=4,
    )

    manager.allocate(second)

    assert second.block_table[0] == first_prefix_block_id
    assert second.num_cached_tokens == 4
    assert second.num_cached_blocks == 1

def test_prefix_cache_miss():
    manager = BlockManager(
        num_blocks=8,
        block_size=4,
    )

    first = Sequence(
        [1, 2, 3, 4, 5],
        block_size=4,
    )
    manager.allocate(first)
    manager.deallocate(first)

    second = Sequence(
        [1, 2, 3, 99, 5],
        block_size=4,
    )
    manager.allocate(second)

    assert second.num_cached_tokens == 0


def test_full_prompt_cache_hit_recomputes_last_block():
    manager = BlockManager(
        num_blocks=8,
        block_size=4,
    )

    first = Sequence(
        [1, 2, 3, 4, 5, 6, 7, 8],
        block_size=4,
    )
    manager.allocate(first)
    first_prefix_block_id = first.block_table[0]
    first_last_block_id = first.block_table[1]
    manager.deallocate(first)

    second = Sequence(
        [1, 2, 3, 4, 5, 6, 7, 8],
        block_size=4,
    )
    manager.allocate(second)

    assert second.num_cached_tokens == 4
    assert second.block_table[0] == first_prefix_block_id
    assert second.block_table[1] != first_last_block_id
    assert second.num_cached_tokens < second.num_prompt_tokens
