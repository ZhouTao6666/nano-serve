from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
#测试命令 python -m pytest tests/test_block_manager.py -v
#测试 block allocate 和 deallocate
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

#测试 append block,may_append() 应该在已有 block 填满、sequence 加入下一个 token 时分配新 block。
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

    #模拟 decode 生成第5个token
    seq.append_token(5)

    assert manager.can_append(seq)
    manager.may_append(seq)

    assert len(seq.block_table)==2
    assert len(manager.free_block_ids)==6
    assert seq.last_block_num_tokens==1

#再验证 block 没填满时不会重复分配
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

#测试Prefix Cache,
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
