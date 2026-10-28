from benchmarks.serving.benchmark_serving import request_client_limits
from benchmarks.serving.client import RequestResult
from benchmarks.serving.gpu_memory_sampler import parse_memory_sample
from benchmarks.serving.metrics import _request_record


def test_request_client_pool_supports_256_concurrent_requests():
    limits = request_client_limits(256)

    assert limits.max_connections >= 256
    assert limits.max_keepalive_connections >= 256


def test_gpu_memory_sampler_parses_nvidia_smi_output():
    assert parse_memory_sample("2026/10/28 01:24:12.836, 4096\n") == (
        "2026/10/28 01:24:12.836",
        4096,
    )
    assert parse_memory_sample("timestamp, memory.used [MiB]") is None
    assert parse_memory_sample("N/A") is None


def test_request_record_preserves_generated_ids_for_mode_comparison():
    result = RequestResult(
        request_index=0,
        input_tokens=3,
        requested_output_tokens=2,
        output_tokens=2,
        token_ids=[17, 29],
    )
    assert _request_record(result, None)["token_ids"] == [17, 29]
