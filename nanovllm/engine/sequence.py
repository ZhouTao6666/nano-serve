from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams
from time import perf_counter

class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    ABORTED=auto()


class Sequence:
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams(),block_size:int=256,arrival_time: float | None = None,admitted_time: float | None = None):
        assert block_size>0
        now = perf_counter()

        self.arrival_time = (
            arrival_time
            if arrival_time is not None
            else now
        )
        self.admitted_time = (
            admitted_time
            if admitted_time is not None
            else now
        )

        self.first_scheduled_time: float | None = None
        self.first_token_time: float | None = None
        self.finished_time: float | None = None
        self.token_timestamps: list[float] = []

        self.block_size=block_size
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        # Number of tokens that have completed a model forward and whose
        # KV cache entries are valid.
        self.num_computed_tokens = 0
        self.block_table = []
        # Track whether prefix-cache metrics were already counted. A
        # preempted sequence may be allocated again but must not be recounted.
        self.prefix_cache_accounted = False
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]
    
    @property
    def remaining_prefill_tokens(self) -> int:
        return max(
            self.replay_target-self.num_computed_tokens,
            0,
        )

    @property
    def replay_target(self) -> int:
        # A preempted decode rebuilds the KV for emitted tokens except
        # the final sampled token, which the next decode step computes.
        if self.num_completion_tokens:
            return len(self) - 1
        return self.num_prompt_tokens

    @property
    def is_prefilling(self) -> bool:
        return(
            self.num_computed_tokens
            < self.replay_target
        )

    @property
    def is_decoding(self) -> bool:
        return not self.is_prefilling

    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    @property
    def is_terminal(self):
        return self.status in{
            SequenceStatus.FINISHED,
            SequenceStatus.ABORTED,
        }

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def advance_computed_tokens(self, num_tokens: int) -> None:
        if num_tokens <= 0:
            raise ValueError(
                "num_tokens must be greater than 0"
            )

        new_num_computed_tokens = (
            self.num_computed_tokens + num_tokens
        )

        if new_num_computed_tokens > self.num_tokens:
            raise ValueError(
                "num_computed_tokens cannot exceed "
                f"num_tokens: {new_num_computed_tokens} "
                f"> {self.num_tokens}"
            )

        self.num_computed_tokens = new_num_computed_tokens

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        token_state = (
            self.token_ids
            if self.num_completion_tokens == 0 or self.is_prefilling
            else self.last_token
        )

        return (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_computed_tokens,
            self.block_table,
            self.block_size,
            token_state,
        )

    def __setstate__(self, state):
        (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_computed_tokens,
            self.block_table,
            self.block_size,
            token_state,
        ) = state

        if isinstance(token_state, list):
            self.token_ids = token_state
            self.last_token = token_state[-1]
        else:
            self.last_token = token_state
