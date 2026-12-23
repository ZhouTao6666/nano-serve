import os
from dataclasses import dataclass, field
from transformers import AutoConfig
from uuid import uuid4


@dataclass
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    enable_nvtx: bool = False
    enable_chunked_prefill: bool = False
    chunked_prefill_version: str = "v2"
    prefill_chunk_size: int = 256
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    ipc_name: str = field(default_factory=lambda: "nanovllm_" + uuid4().hex)
    moe_backend: str = "eager"
    enable_expert_parallel: bool = False

    def __post_init__(self):
        assert self.chunked_prefill_version in ("v2", "v3")
        assert self.prefill_chunk_size > 0
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        if getattr(self.hf_config, "model_type", None) == "qwen3_moe":
            if self.moe_backend not in ("eager", "fused", "fused-host"):
                raise ValueError(f"Unknown MoE backend {self.moe_backend}")
            self.hf_config.moe_backend = self.moe_backend
            self.hf_config.enable_expert_parallel = self.enable_expert_parallel
            if self.enable_expert_parallel:
                if self.moe_backend != "fused":
                    raise ValueError("Expert parallelism requires moe_backend='fused'")
                if self.hf_config.num_experts % self.tensor_parallel_size:
                    raise ValueError("num_experts must be divisible by tensor_parallel_size")
            if getattr(self.hf_config, "quantization_config", None):
                raise ValueError("Qwen3 MoE requires unquantized weights")
            if not self.enforce_eager and self.moe_backend != "fused":
                raise ValueError("Qwen3 MoE graphs require moe_backend='fused'")
        elif self.enable_expert_parallel:
            raise ValueError("Expert parallelism requires a Qwen3 MoE model")
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len
