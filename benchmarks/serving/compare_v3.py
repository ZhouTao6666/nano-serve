"""Controlled fresh-server ShareGPT runs; never overwrite old runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


def stop(process):
    if process is not None and process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=30)


def metrics(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/metrics", timeout=2) as r:
        return json.load(r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--versions", nargs="+", choices=["v3", "off"], default=["v3", "off"])
    parser.add_argument("--server-root", type=Path,
                        help="Repository used to start the server and benchmark client")
    parser.add_argument("--port", type=int, default=8013)
    args = parser.parse_args()
    root = args.server_root.resolve() if args.server_root else Path(__file__).resolve().parents[2]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "server_root.txt").write_text(str(root) + "\n")
    model = "/home/zhouziye/huggingface/Qwen3-0.6B"
    source_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (root / "nanovllm").rglob("*.py")}
    (args.output / "source_hashes.json").write_text(json.dumps(source_hashes, indent=2))
    for context in args.contexts:
        for version in args.versions:
            run = args.output / f"{version}_{context}"
            run.mkdir()
            command = [sys.executable, "-m", "nanovllm.entrypoints.api_server",
                       "--model", model, "--port", str(args.port),
                       "--max-model-len", str(context), "--max-num-batched-tokens", str(context),
                       "--max-num-seqs", "16", "--num-kv-cache-blocks", "80",
                       "--gpu-memory-utilization", "0.8"]
            if version == "v3":
                command += ["--enable-chunked-prefill", "--chunked-prefill-version", "v3",
                            "--prefill-chunk-size", "512"]
            (run / "server_command.json").write_text(json.dumps(command, indent=2))
            server = sampler = None
            with (run / "server.log").open("w") as server_log:
                try:
                    print(f"START {version} context={context}", flush=True)
                    server = subprocess.Popen(command, cwd=root, stdout=server_log, stderr=subprocess.STDOUT)
                    deadline = time.monotonic() + 300
                    while True:
                        if server.poll() is not None:
                            raise RuntimeError(f"Server exited: {run / 'server.log'}")
                        try:
                            state = metrics(args.port)
                            if state.get("engine_running"):
                                break
                        except (OSError, ValueError):
                            pass
                        if time.monotonic() > deadline:
                            raise RuntimeError("Server readiness timed out")
                        time.sleep(1)
                    assert state["enable_chunked_prefill"] == (version == "v3")
                    assert state["total_kv_blocks"] == 80
                    if version == "v3":
                        assert state["chunked_prefill_version"] == "v3"
                    bench = [sys.executable, "-m", "benchmarks.serving.benchmark_serving",
                             "--model", model, "--mode", "fixed-concurrency", "--concurrency", "16",
                             "--max-model-len", str(context), "--ignore-eos", "--metrics-interval", "0.1",
                             "--url", f"http://127.0.0.1:{args.port}/v1/completions",
                             "--metrics-url", f"http://127.0.0.1:{args.port}/metrics",
                             "--server-args", " ".join(command[3:])]
                    with (run / "warmup.log").open("w") as log:
                        subprocess.run(bench + ["--workload", "mixed", "--num-requests", "32",
                                               "--seed", "1001", "--output-dir", str(run / "warmup")],
                                       cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
                    # Both servers idle before formal measurement; use the same temperature gate.
                    deadline = time.monotonic() + 60
                    while True:
                        temperature = int(subprocess.check_output([
                            "nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"
                        ], text=True).strip())
                        if temperature <= 70 or time.monotonic() >= deadline:
                            break
                        time.sleep(2)
                    (run / "formal_start.json").write_text(json.dumps({"temperature_c": temperature,
                                                                                     "metrics": metrics(args.port)}, indent=2))
                    print(f"FORMAL {version} {context}, temperature={temperature}C", flush=True)
                    with (run / "gpu.csv").open("w") as gpu_log:
                        sampler = subprocess.Popen([
                            "nvidia-smi", "--query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,power.draw,utilization.gpu",
                            "--format=csv,noheader,nounits", "--loop-ms=200"
                        ], stdout=gpu_log, stderr=subprocess.STDOUT)
                        with (run / "formal.log").open("w") as log:
                            manifest = f"/home/zhouziye/datasets/sharegpt_qwen3_first_turn_seed0/requests_{context}_seed0.jsonl"
                            subprocess.run(bench + ["--request-manifest", manifest, "--seed", "0",
                                                   "--output-dir", str(run / "formal")],
                                           cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
                        stop(sampler)
                    (run / "formal_end.json").write_text(json.dumps(metrics(args.port), indent=2))
                    print(f"DONE {version} {context}", flush=True)
                finally:
                    stop(sampler)
                    stop(server)


if __name__ == "__main__":
    main()
