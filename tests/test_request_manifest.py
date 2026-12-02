import hashlib
import json

import pytest

from benchmarks.serving.workloads import load_request_manifest


def row():
    return dict(request_index=0, prompt=[1, 2], input_tokens=2,
                output_tokens=3, total_tokens=5, source_id="sample",
                prompt_text="text\u2028with separator")


def write_manifest(tmp_path, rows):
    path = tmp_path / "requests.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return path


def test_manifest_preserves_order_ids_and_hash(tmp_path):
    second = {**row(), "request_index": 1, "prompt": [4, 5], "scheduled_offset": 0.5}
    path = write_manifest(tmp_path, [row(), second])
    specs, metadata = load_request_manifest(path, 5, 10)
    assert [s.prompt for s in specs] == [[1, 2], [4, 5]]
    assert [s.output_tokens for s in specs] == [3, 3]
    assert specs[1].scheduled_offset == 0.5
    assert metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert metadata["sources"][0]["source_id"] == "sample"


@pytest.mark.parametrize("change", [
    {"request_index": 1}, {"prompt": "text"}, {"prompt": [True, 2]},
    {"prompt": [-1, 2]}, {"prompt": [10, 2]}, {"input_tokens": 3},
    {"output_tokens": 0}, {"output_tokens": 4}, {"output_tokens": 3.0},
    {"total_tokens": 4}, {"scheduled_offset": -1},
    {"scheduled_offset": float("nan")},
])
def test_manifest_rejects_invalid_rows_before_sending(tmp_path, change):
    path = write_manifest(tmp_path, [{**row(), **change}])
    with pytest.raises(ValueError, match="line 1"):
        load_request_manifest(path, 5, 10)


def test_empty_manifest(tmp_path):
    path = write_manifest(tmp_path, [])
    with pytest.raises(ValueError, match="no requests"):
        load_request_manifest(path, 5, 10)


def test_duplicate_index(tmp_path):
    path = write_manifest(tmp_path, [row(), row()])
    with pytest.raises(ValueError, match="line 2"):
        load_request_manifest(path, 5, 10)
