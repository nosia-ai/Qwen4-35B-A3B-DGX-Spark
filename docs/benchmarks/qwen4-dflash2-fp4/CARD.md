# Qwen4-35B-A3B-FP8 · SparkModelBench

1 x NVIDIA DGX Spark, NVIDIA GB10 Grace Blackwell, 128 GiB unified LPDDR5X · TensorFold Native 1.2.7 (CUDA), upstream 93a2e93ecebff8aa52b88e58c5dd222516e69c5f with the dflash2-1m patch set bd01807ab297

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `a94a8e07e3ab`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 7.40 | 906 |
| node-idempotency | True | True | 15.90 | 2073 |
| go-worker-pool | True | True | 55.10 | 1757 |
| go-transfer-ledger | True | True | 62.80 | 3854 |
| statement-redact | True | True | 29.30 | 2812 |
| stock-transfer | True | True | 4.00 | 412 |
| payment-recovery | True | True | 6.00 | 718 |
| ticket-routing | True | True | 3.30 | 331 |
| evidence-revisions | True | True | 2.40 | 263 |
| multilingual-evidence | True | True | 2.50 | 299 |
| long-context-retrieval | True | True | 4.50 | 97 |
| security-boundary | False | True | 17.00 | 2079 |

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 24,205 | 1.33301 | 3.79 | 0 | 12.14 |
| Long 32K doc | 31,466 | 0.62760 | 1.87 | 0 | 10.91 |
| Overall | 55,671 | 0.93431 | 2.55 | 0 | 23.05 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 300.48 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 19,113 | 6/6 | 24.60 |
| 32768 | 38,153 | 6/6 | 28.46 |
| 65536 | 76,233 | 6/6 | 65.29 |
| 131072 | 144,573 | 6/6 | 182.13 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 172.71 | 27.85 | 4790 | 5/5 |
| prose | 97.95 | 16.70 | 1614 | 5/5 |
| structured | 274.29 | 3.48 | 933 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 140.39 | 149.44 | 0.10 |
| 2 | 182.66 | 102.50 | 0.20 |
| 4 | 247.10 | 71.91 | 0.26 |
| 8 | 233.26 | 68.99 | 1.90 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 24.23 | 3.87, 6.72, 9.57, 12.36 | 11.55 | True |
| 1 | 23.56 | 3.60, 6.46, 9.28, 12.11 | 11.57 | True |
| 2 | 24.94 | 3.60, 6.38, 9.16, 12.01 | 11.46 | True |
| 3 | 23.06 | 3.60, 6.44, 9.28, 12.07 | 11.52 | True |

Median measured wall time **23.56 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.71 | 4,805.94 | 0.04 | 194,123.22 | zero cached tokens reported |
| 32768 | 6.49 | 5,053.14 | 0.06 | 511,776.10 | zero cached tokens reported |
| 65536 | 13.03 | 5,030.70 | 0.10 | 682,155.05 | zero cached tokens reported |
| 131072 | 26.60 | 4,927.27 | 0.15 | 898,448.80 | zero cached tokens reported |
| 262144 | 56.39 | 4,648.82 | 0.25 | 1,056,589.17 | zero cached tokens reported |
