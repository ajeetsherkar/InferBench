import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


def command_output(command):
    try:
        result = subprocess.run(
            command, text=True, capture_output=True, timeout=10
        )
        return (result.stdout + result.stderr).strip()
    except Exception:
        return "unavailable"


def collect_environment(args):
    memory_bytes = None
    try:
        output = command_output(["sysctl", "-n", "hw" + "." + "memsize"])
        memory_bytes = int(output)
    except (ValueError, TypeError):
        pass

    return {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu_cores": command_output(["sysctl", "-n", "hw" + "." + "ncpu"]),
        "total_ram_bytes": memory_bytes,
        "python_version": sys.version.split()[0],
        "requests_version": requests.__version__,
        "llama_cpp_version": command_output(["llama-cli", "--version"]),
        "model_label": args.model_label,
        "model_path": args.model_path,
        "quantization": args.quantization,
        "cpu_threads": args.threads,
        "context_size": args.context_size,
        "gpu_layers": args.gpu_layers,
        "server_url": args.server.rstrip("/"),
    }


def measure(args):
    url = args.server.rstrip("/") + "/completion"

    payload = {
        "prompt": args.prompt,
        "n_predict": args.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "cache_prompt": False,
    }

    environment = collect_environment(args)
    started = time.perf_counter()
    first_token_time = None
    generated_text = ""
    final_timings = {}

    with requests.post(
        url, json=payload, stream=True, timeout=(10, 600)
    ) as response:
        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                break

            event = json.loads(data)
            content = event.get("content", "")

            if content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                generated_text += content

            if event.get("timings"):
                final_timings = event["timings"]

    finished = time.perf_counter()

    if first_token_time is None or not final_timings:
        raise RuntimeError("Missing generated content or timing metadata.")

    predicted_n = int(final_timings.get("predicted_n", 0))
    predicted_ms = float(final_timings.get("predicted_ms", 0))
    prompt_n = int(final_timings.get("prompt_n", 0))

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_label": args.model_label,
        "quantization": args.quantization,
        "prompt_tokens_evaluated": prompt_n,
        "generated_tokens": predicted_n,
        "max_tokens": args.max_tokens,
        "ttft_client_ms": round(
            (first_token_time - started) * 1000, 3
        ),
        "total_request_ms": round(
            (finished - started) * 1000, 3
        ),
        "server_prompt_ms": round(
            float(final_timings.get("prompt_ms", 0)), 3
        ),
        "server_generation_ms": round(predicted_ms, 3),
        "decode_latency_ms_per_token": round(
            float(final_timings["predicted_per_token_ms"]), 3
        ),
        "generation_tokens_per_sec": round(
            float(final_timings.get("predicted_per_second", 0)), 3
        ),
        "cpu_threads": args.threads,
        "context_size": args.context_size,
        "gpu_layers": args.gpu_layers,
        "environment_json": json.dumps(environment),
        "server_timings_json": json.dumps(final_timings),
        "generated_text": generated_text,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists()

    with output.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=result.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(result)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nSaved measurement to: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http:" + "/" + "/127.0.0.1:8081")
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--quantization", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--context-size", type=int, default=512)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--output", default="results/measurements.csv")

    measure(parser.parse_args())
