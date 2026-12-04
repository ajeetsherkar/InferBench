# InferBench

CPU-Based LLM Inference Performance Research

InferBench is a reproducible benchmarking project for studying prompt
processing, time to first token (TTFT), token-generation latency,
generation throughput, and memory requirements on resource-constrained
hardware.

## Current Study

- Model: Qwen2.5-0.5B-Instruct (GGUF)
- Runtime: llama.cpp 1.1.0
- Hardware: Apple M2, 8-core CPU, 8 GB unified memory
- Execution: CPU-only
- Quantization: Q4_K_M (required); Q8_0 (optional)
- CPU threads: 4
- Context size: 512
- GPU layers: 0

## Repository Structure

- `models/` — local model files (not tracked)
- `src/` — measurement scripts
- `scripts/` — experiment utilities
- `results/` — raw benchmark outputs (not tracked)
- `logs/` — runtime logs (not tracked)
- `figures/` — generated figures (not tracked)

## Measurement Script

The current measurement script records client-observed TTFT,
total request time, server prompt-processing time, server generation
time, per-token decode latency, throughput, and environment metadata.

## Initial Pilot

The first Q4 pilot used 32 prompt tokens and generated 32 tokens.

- Client TTFT: 164.613 ms
- Decode latency: 8.204 ms/token
- Generation throughput: 121.887 tokens/s

These are preliminary measurements, not final benchmark conclusions.

## Reproducibility

Record the exact model, quantization, runtime version, prompt token
count, CPU configuration, context size, and environment metadata for
each experiment.

Model weights and generated result files are intentionally excluded
from Git. Their provenance and checksums should be documented separately.
