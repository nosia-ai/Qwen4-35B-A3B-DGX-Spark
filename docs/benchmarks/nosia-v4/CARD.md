# Qwen4-35B-A3B-FP8 · SparkModelBench

1 x NVIDIA DGX Spark, NVIDIA GB10 Grace Blackwell, 128 GiB unified LPDDR5X · TensorFold Native 1.2.7 CUDA @ 93a2e93ecebff8aa52b88e58c5dd222516e69c5f, Nosia C: DFlash2 Marlin 65536 proposals only, baseline target prefill

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `a94a8e07e3ab`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 7.80 | 906 |
| node-idempotency | True | True | 16.30 | 2073 |
| go-worker-pool | True | True | 56.90 | 1793 |
| go-transfer-ledger | True | True | 62.20 | 3654 |
| statement-redact | True | True | 29.90 | 2812 |
| stock-transfer | True | True | 3.90 | 412 |
| payment-recovery | True | True | 6.40 | 718 |
| ticket-routing | True | True | 3.40 | 331 |
| evidence-revisions | True | True | 2.60 | 263 |
| multilingual-evidence | True | True | 2.70 | 299 |
| long-context-retrieval | True | True | 4.50 | 102 |
| security-boundary | False | True | 17.70 | 2079 |

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 24,205 | 1.33301 | 3.79 | 0 | 12.92 |
| Long 32K doc | 31,466 | 0.62760 | 1.87 | 0 | 10.99 |
| Overall | 55,671 | 0.93431 | 2.55 | 0 | 23.91 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 292.02 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 19,113 | 6/6 | 24.46 |
| 32768 | 38,153 | 6/6 | 21.79 |
| 65536 | 76,233 | 6/6 | 64.68 |
| 131072 | 144,573 | 6/6 | 181.09 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 177.12 | 27.09 | 4790 | 5/5 |
| prose | 100.52 | 16.45 | 1614 | 5/5 |
| structured | 280.13 | 3.40 | 933 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 137.93 | 145.30 | 0.10 |
| 2 | 180.55 | 101.52 | 0.17 |
| 4 | 239.34 | 70.51 | 0.26 |
| 8 | 232.85 | 67.68 | 1.91 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 24.61 | 3.84, 6.65, 9.42, 12.25 | 11.48 | True |
| 1 | 23.59 | 3.58, 6.38, 9.17, 11.92 | 11.41 | True |
| 2 | 24.84 | 3.56, 6.37, 9.18, 11.98 | 11.49 | True |
| 3 | 23.23 | 3.57, 6.30, 9.06, 11.81 | 11.31 | True |

Median measured wall time **23.59 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.69 | 4,846.32 | 0.04 | 190,241.75 | zero cached tokens reported |
| 32768 | 6.42 | 5,103.69 | 0.07 | 471,658.46 | zero cached tokens reported |
| 65536 | 12.91 | 5,074.33 | 0.09 | 731,477.55 | zero cached tokens reported |
| 131072 | 26.46 | 4,954.33 | 0.15 | 887,648.82 | zero cached tokens reported |
| 262144 | 55.68 | 4,708.04 | 0.26 | 1,019,952.06 | zero cached tokens reported |
