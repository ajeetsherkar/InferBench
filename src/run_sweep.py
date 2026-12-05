import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import psutil
import requests

PHRASE = "The system processes data and generates a response. "

FIELDS = [
    "timestamp_utc", "run_id", "quantization", "target_prompt_tokens",
    "repeat_index", "status", "error", "prompt_tokens_evaluated",
    "generated_tokens", "max_tokens", "ttft_client_ms", "total_request_ms",
    "server_prompt_ms", "server_generation_ms",
    "decode_latency_ms_per_token", "generation_tokens_per_sec",
    "server_pid", "peak_rss_bytes", "mean_cpu_percent", "max_cpu_percent",
    "cpu_threads", "context_size", "gpu_layers", "model_path",
    "model_sha256", "llama_cpp_version", "environment_json",
    "server_timings_json"
]


def post_json(session, url, payload):
    response = session.post(url, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def make_prompt(session, server, target):
    source = PHRASE * 600

    tokens = post_json(
        session, server + "/tokenize",
        {"content": source, "add_special": False}
    )["tokens"][:target]

    if len(tokens) != target:
        raise RuntimeError(f"Expected {target} tokens; got {len(tokens)}")

    prompt = post_json(
        session, server + "/detokenize", {"tokens": tokens}
    )["content"]

    verified = post_json(
        session, server + "/tokenize",
        {"content": prompt, "add_special": False}
    )["tokens"]

    if len(verified) != target:
        raise RuntimeError(f"Round-trip count incorrect: {len(verified)}")

    return prompt


def monitor_process(pid, stop_event, samples):
    process = psutil.Process(pid)
    process.cpu_percent(interval=None)

    while not stop_event.wait(0.1):
        try:
            samples.append((
                process.memory_info().rss,
                process.cpu_percent(interval=None)
            ))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break


def measure_one(session, server, prompt, args, pid, run_id, target, repeat):
    samples = []
    stop_event = threading.Event()
    process = psutil.Process(pid)

    process.cpu_percent(interval=None)

    monitor = threading.Thread(
        target=monitor_process,
        args=(pid, stop_event, samples),
        daemon=True
    )
    monitor.start()

    started = time.perf_counter()
    first_token = None
    timings = {}
    status = "success"
    error = ""

    try:
        with session.post(
            server + "/completion",
            json={
                "prompt": prompt,
                "n_predict": args.max_tokens,
                "temperature": 0.0,
                "stream": True,
                "cache_prompt": False
            },
            stream=True,
            timeout=(10, 600)
        ) as response:
            response.raise_for_status()

            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue

                data = line[5:].strip()

                if data == "[DONE]":
                    break

                event = json.loads(data)

                if event.get("content"):
                    if first_token is None:
                        first_token = time.perf_counter()

                if event.get("timings"):
                    timings = event["timings"]

        finished = time.perf_counter()

        if first_token is None or not timings:
            raise RuntimeError("Missing generated content or timing metadata")

    except Exception as exc:
        finished = time.perf_counter()
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"

    finally:
        stop_event.set()
        monitor.join(timeout=2)

        try:
            samples.append((
                process.memory_info().rss,
                process.cpu_percent(interval=None)
            ))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    rss = [sample[0] for sample in samples]
    cpu = [sample[1] for sample in samples]

    env = {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu_cores": subprocess.run(
            ["sysctl", "-n", "hw.ncpu"],
            capture_output=True, text=True
        ).stdout.strip(),
        "total_ram_bytes": int(subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True, text=True
        ).stdout.strip()),
        "python_version": platform.python_version(),
        "psutil_version": psutil.__version__,
        "server_url": server,
        "server_pid": pid
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "quantization": args.quantization,
        "target_prompt_tokens": target,
        "repeat_index": repeat,
        "status": status,
        "error": error,
        "prompt_tokens_evaluated": int(timings.get("prompt_n", 0)),
        "generated_tokens": int(timings.get("predicted_n", 0)),
        "max_tokens": args.max_tokens,
        "ttft_client_ms": round(
            (first_token - started) * 1000, 3
        ) if first_token else "",
        "total_request_ms": round((finished - started) * 1000, 3),
        "server_prompt_ms": round(
            float(timings.get("prompt_ms", 0)), 3
        ),
        "server_generation_ms": round(
            float(timings.get("predicted_ms", 0)), 3
        ),
        "decode_latency_ms_per_token": round(
            float(timings.get("predicted_per_token_ms", 0)), 3
        ),
        "generation_tokens_per_sec": round(
            float(timings.get("predicted_per_second", 0)), 3
        ),
        "server_pid": pid,
        "peak_rss_bytes": max(rss) if rss else "",
        "mean_cpu_percent": round(statistics.mean(cpu), 2) if cpu else "",
        "max_cpu_percent": round(max(cpu), 2) if cpu else "",
        "cpu_threads": args.threads,
        "context_size": args.context_size,
        "gpu_layers": args.gpu_layers,
        "model_path": args.model_path,
        "model_sha256": args.model_sha256,
        "llama_cpp_version": args.llama_version,
        "environment_json": json.dumps(env),
        "server_timings_json": json.dumps(timings)
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--server", default="http://127.0.0.1:8081"
    )
    parser.add_argument(
        "--model-path",
        default="models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    )
    parser.add_argument("--quantization", default="Q4_K_M")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--context-size", type=int, default=1024)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--targets", type=int, nargs="+", default=[32, 128, 512]
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--output", default="results/study2_sweep_raw.csv"
    )
    parser.add_argument("--run-id", default=None)

    args = parser.parse_args()

    args.model_sha256 = hashlib.sha256(
        Path(args.model_path).read_bytes()
    ).hexdigest()

    args.llama_version = subprocess.run(
        ["llama-cli", "--version"],
        capture_output=True, text=True
    ).stdout.strip()

    run_id = args.run_id or "day15-" + uuid.uuid4().hex[:8]
    server = args.server.rstrip("/")
    session = requests.Session()

    pid_result = subprocess.run(
        ["lsof", "-tiTCP:8081", "-sTCP:LISTEN"],
        capture_output=True, text=True
    )

    pids = pid_result.stdout.strip().splitlines()

    if not pids:
        raise SystemExit("No llama-server process found on port 8081")

    pid = int(pids[0])

    health = session.get(server + "/health", timeout=10)
    health.raise_for_status()

    print(
        f"Run ID: {run_id}; server PID: {pid}; output: {args.output}",
        flush=True
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists() or output.stat().st_size == 0

    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)

        if write_header:
            writer.writeheader()

        for target in args.targets:
            prompt = make_prompt(session, server, target)
            print(f"Verified prompt length: {target}", flush=True)

            for repeat in range(1, args.repeats + 1):
                row = measure_one(
                    session, server, prompt, args,
                    pid, run_id, target, repeat
                )

                writer.writerow(row)
                handle.flush()

                print(json.dumps({
                    key: row[key] for key in (
                        "target_prompt_tokens", "repeat_index", "status",
                        "ttft_client_ms", "decode_latency_ms_per_token",
                        "generation_tokens_per_sec", "peak_rss_bytes", "error"
                    )
                }), flush=True)

    print(f"Completed. Results saved to {output}")


if __name__ == "__main__":
    main()
