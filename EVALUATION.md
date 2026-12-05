# Study 2 — Experimental Evaluation

## 1. Research Question

How do Q4_K_M and Q8_0 quantization configurations affect prompt
processing, time to first token (TTFT), token-generation latency,
generation throughput, and measured memory usage for
Qwen2.5-0.5B-Instruct on an Apple M2 CPU?

## 2. Experimental Setup

- **Model:** Qwen2.5-0.5B-Instruct (GGUF).
- **Hardware:** Apple MacBook Air, Apple M2, 8-core CPU, 8 GB unified memory.
- **Operating system:** macOS 26.5.2, arm64.
- **Runtime:** llama.cpp 1.1.0, build 12774, commit 171527522.
  This version was verified during the later environment audit; the
  per-run CSV version field is empty, so it cannot independently establish
  the runtime version for every historical measurement.
- **Execution:** CPU-only, 4 threads, 0 GPU layers.
- **Context size:** 1024 tokens, as recorded in all 35 Study 2 measurements.
  The README currently says 512; this documentation discrepancy should
  be corrected separately.
- **Maximum generated tokens:** 32.
- **Prompt lengths:** 32, 128 and 512 tokens.
- **Quantizations:** Q4_K_M and Q8_0.

The recorded model SHA256 checksums are:

| Quantization | Model file | SHA256 |
|---|---|---|
| Q4_K_M | qwen2.5-0.5b-instruct-q4_k_m.gguf | 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db |
| Q8_0 | qwen2.5-0.5b-instruct-q8_0.gguf | ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e |

## 3. Methodology

The `src/run_sweep.py` runner constructs prompts from a repeated source
phrase. It uses the server tokenization endpoint to select the requested
number of tokens, detokenizes the prompt, and tokenizes it again to verify
the exact token count.

Requests use the streaming completion endpoint with temperature 0 and
prompt caching disabled. The runner records client-observed TTFT and total
request time, server prompt-processing and generation times, decode
latency, generation throughput, and process resource measurements.

The runner samples process RSS and CPU usage approximately every 100 ms.
Consequently, the reported peak RSS is the maximum sampled value, not a
continuous measurement of every memory fluctuation.

The main dataset contains 35 successful measurements:
- Q4_K_M: 5 at 32 tokens, 10 at 128 tokens, and 5 at 512 tokens.
- Q8_0: 5 at each of 32, 128, and 512 tokens.

The Q4_K_M 128-token group contains two launches; the other groups each
come from one launch. Results below are means and sample standard
deviations calculated from the recorded measurements.

## 4. Results

### 4.1 Main measurement results

TTFT and total request time are in milliseconds, decode latency is in
milliseconds per token, throughput is in tokens per second, and RSS is
in bytes.

| Quantization | Prompt | n | Mean TTFT ± SD | Decode latency ± SD | Throughput ± SD | Mean peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 32 | 5 | 114.092 ± 1.969 | 8.066 ± 0.028 | 123.976 ± 0.426 | 617,916,006 |
| Q4_K_M | 128 | 10 | 267.320 ± 18.793 | 8.380 ± 0.068 | 119.342 ± 0.966 | 640,462,029 |
| Q4_K_M | 512 | 5 | 985.538 ± 80.475 | 9.648 ± 0.050 | 103.651 ± 0.535 | 658,292,736 |
| Q8_0 | 32 | 5 | 41.257 ± 5.422 | 9.156 ± 0.058 | 109.224 ± 0.689 | 561,279,795 |
| Q8_0 | 128 | 5 | 154.537 ± 0.321 | 9.338 ± 0.073 | 107.095 ± 0.829 | 572,732,211 |
| Q8_0 | 512 | 5 | 717.376 ± 4.492 | 10.661 ± 0.135 | 93.815 ± 1.166 | 607,554,765 |

On the Apple MacBook Air with an M2 CPU, Q4_K_M achieved a mean generation throughput of 123.976 tokens/s at a 32-token prompt length (n = 5), compared with 109.224 tokens/s for Q8_0 (n = 5).

Increasing prompt length was associated with higher TTFT and lower
generation throughput for both quantizations. Q4_K_M had higher measured
throughput and lower decode latency in all three prompt groups. Q8_0 had
lower measured peak RSS and lower mean TTFT in all three groups.

These results describe this particular workload and environment; they
do not establish a universal ranking of quantization methods.

### 4.2 Prefill and decode breakdown

The existing breakdown figure uses the 32-token and 512-token groups.
It does not include the 128-token group.

![Study 2 prefill and decode breakdown][study2-figure]

*Figure 1. Mean server prompt-processing (prefill) and generation
(decode) time as percentages of combined server time for Q4_K_M and
Q8_0 at 32-token and 512-token prompt lengths. Each group contains five
measurements.*

At 512 tokens, prefill represented 76.69% of combined server time for
Q4_K_M and 68.41% for Q8_0. At 32 tokens, the corresponding shares
were 31.10% and 12.36%.

### 4.3 Additional latency percentile analysis

The following values come from the separate S4 latency analysis.
They are p50, p95 and p99 total request latency values, in milliseconds.

| Quantization | Prompt | n | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 32 | 5 | 363.607 | 367.732 | 368.188 |
| Q4_K_M | 128 | 10 | 520.229 | 562.161 | 566.518 |
| Q4_K_M | 512 | 5 | 1242.511 | 1397.819 | 1421.961 |
| Q8_0 | 32 | 5 | 323.689 | 330.972 | 332.190 |
| Q8_0 | 128 | 5 | 442.686 | 447.290 | 447.608 |
| Q8_0 | 512 | 5 | 1048.527 | 1057.037 | 1058.263 |

The Q4_K_M 128-token group has only ten observations. Its percentile
estimates and bootstrap intervals should therefore be interpreted
cautiously.

## 5. Limitations

1. **Small sample sizes:** Most groups contain only five measurements,
   limiting statistical confidence and generalizability.
2. **Unequal launch structure:** Q4_K_M at 128 tokens contains two
   launches, whereas the other groups contain one. Run-to-run variation
   is therefore not measured equally.
3. **Single hardware platform:** Results come from one Apple M2 system
   with 8 GB unified memory and cannot be assumed to generalize to other
   CPUs, memory configurations or operating systems.
4. **CPU-only execution:** No GPU or accelerator comparison was performed.
5. **Sampled resource measurements:** RSS and CPU were sampled at
   approximately 100 ms intervals, so brief peaks may have been missed.
6. **No concurrent-load experiment:** Measurements represent sequential
   requests and do not establish behavior under concurrent traffic,
   queueing or server saturation.
7. **Runtime metadata gap:** The historical CSV version field is empty.
   The installed runtime version was verified in a later audit, not
   independently recorded for each historical run.
8. **Limited figure coverage:** The breakdown figure includes only the
   shortest and longest prompt groups, not the 128-token group.

## 6. Reproduction Instructions

Run commands from the repository root. Install the Python dependencies
used by the scripts and ensure the local GGUF model files and llama.cpp
binaries are available.

First, verify the installed runtime:

```bash
llama-server --version
llama-cli --version
```

Start the Q4_K_M server in a separate terminal:

```bash
cd ~/InferBench
llama-server \
  -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8081 \
  -t 4 -c 1024 -ngl 0
```

In another terminal, run the Q4_K_M sweep:

```bash
cd ~/InferBench
python src/run_sweep.py \
  --model-path models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --quantization Q4_K_M \
  --threads 4 --context-size 1024 --gpu-layers 0 \
  --max-tokens 32 --targets 32 128 512 --repeats 5 \
  --output results/reproduced_q4.csv
```

Stop the Q4 server, start the Q8_0 server using the Q8_0 model path,
and run:

```bash
cd ~/InferBench
python src/run_sweep.py \
  --model-path models/qwen2.5-0.5b-instruct-q8_0.gguf \
  --quantization Q8_0 \
  --threads 4 --context-size 1024 --gpu-layers 0 \
  --max-tokens 32 --targets 32 128 512 --repeats 5 \
  --output results/reproduced_q8.csv
```

The runner expects a server on port 8081, checks its health endpoint,
and identifies its process using `lsof`. The commands above describe a
fresh reproduction; they do not recreate the historical launch structure
or guarantee identical measurements.

To regenerate the existing breakdown from the main Study 2 dataset:

```bash
cd ~/InferBench
python src/plot_study2_breakdown.py
```

The historical raw dataset and model weights are local artifacts and
are not tracked in Git. No separate historical runtime log files were
available in the repository during this evaluation.


## 7. Fresh-Terminal Reproduction Verification

The documented reproduction workflow was subsequently executed from a
fresh Terminal session on the same Apple M2 machine.

**Environment verification:**
- Python 3.11.13
- NumPy 2.4.6, Pandas 3.0.3, Matplotlib 3.11.1, psutil 7.0.0
- llama.cpp 1.1.0 (build 12774, commit 171527522)
- CPU-only execution, 4 threads, context size 1024, GPU layers 0
- Both model files were present and their SHA256 hashes matched the
  historical Study 2 records.

**Reproduction outcomes:**

| Quantization | Run ID | Measurements | Successful |
|---|---|---:|---:|
| Q4_K_M | day15-0a111291 | 15 | 15 |
| Q8_0 | day15-f74bec46 | 15 | 15 |

Each reproduction contained five successful measurements at each
prompt length: 32, 128 and 512 tokens. Both CSV audits passed, with
no failed rows. Combined, the two reproductions produced 30 successful
measurements (15 for Q4_K_M and 15 for Q8_0).

The reproduction outputs were saved separately:
- `results/reproduced_q4.csv`
- `results/reproduced_q8.csv`

The historical `results/study2.csv` was not overwritten or modified.
Its SHA256 remained `08dad98a848b991e4dc8301533309e968c9581a0771c7321c590ae8dc5e5e10d`
during the combined audit.

The reproduction CSV files are excluded from Git by the repository's
`results/*` ignore rule. They were validated locally but were not
committed. Both benchmark server processes were stopped after testing,
and port 8081 was confirmed free.

This reproduction verifies that the documented workflow executed
successfully in the tested environment. It does not establish identical
performance measurements across runs or different hardware.

[study2-figure]: results/study2_breakdown.png
