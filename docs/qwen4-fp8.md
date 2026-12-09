# Qwen4-35B-A3B-FP8 on one DGX Spark

`./start.sh` serves [Qwen’s official FP8 checkpoint at `4d35041f`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c)
with TensorFold v1.2.7. Its native CUDA kernels are compiled for the GB10 and Qwen4’s hidden size of 2,048, 40 layers and 256 experts (eight active per token).
The source weights are block-128 FP8 routed experts with FP32 scales and BF16 dense projections. With no overrides, `./start.sh` serves **Nosia v4** on `8888`: the measured local DFlash2 Marlin image, four 524,288-token windows and FP8 KV. No `.env` is required.

[Quick start](../README.md#quick-start) · [Clients, settings and profiles](serving.md) · [Verify the v4 image](#nosia-v4-image-and-verification) · [Return to v3 or two 1M windows](#return-to-v3-or-two-1m-windows) · [V4 benchmark](#nosia-v4-benchmark).

## Build and check without starting a server

For the default launch, [load the v4 image](#nosia-v4-image-and-verification), supply the [pinned drafter](#dflash2-on-the-same-nvfp4-target) and run `DRY_RUN=1 ./start.sh` from the recipe root to inspect the command and memory budget. The scripts look for the checkpoint in `~/models/hf/Qwen/Qwen4-35B-A3B-FP8`, then `~/models/hf/Qwen4-35B-A3B-FP8`. For another location, set `MODEL_DIR` to the absolute path of the download or Hub `snapshots/<revision>` directory.

**Optional source build:** `scripts/prepare.sh` prepares a base image. With no profile override it builds `fast-1m` (`tensorfold-qwen4-a3b:v1.2.7-93a2e93`); `QWEN4_PROFILE=dflash2-1m` builds the DFlash2 base used for rollback. Neither produces the measured v4 binary. `--image-only` can run while the weights download, and `BUILD_JOBS` limits the parallel Zig/CUDA compilation jobs.

```bash
QWEN4_PROFILE=fast-1m BUILD_JOBS=3 scripts/prepare.sh --image-only
QWEN4_PROFILE=fast-1m scripts/prepare.sh --verify-weights   # verify the mounted shards (~56 GiB read)
```

Ordinary preparation checks the config, index, tokenizer and chat template against the pinned release, plus all 33 shard headers, tensor names and file lengths. `--verify-weights` also compares every shard's SHA-256 with Qwen’s published Git LFS digest. Use it after a download or a disk copy; regular starts keep the quick check. For a Docker-free check of the README’s download, run `python3 scripts/check_qwen4.py --verify-weights "$HOME/models/hf/Qwen/Qwen4-35B-A3B-FP8"`; substitute your checkpoint path if it differs.

Preparation checks the same `/tmp/qwen4-model` view the server will open, in a disposable container with no GPU or network. It mounts the download read-only at `/weights`; for a Hub snapshot it mounts the enclosing model cache so `../../blobs` links resolve. The view links the three `tokenizer-compat/` files at its root. Links to files outside the mount are reported during preparation or before a restart can stop the existing server. No checkpoint files are copied or written.

## Two streams with a 1M-token window

```bash
QWEN4_PROFILE=fast-1m PARALLEL=2 CONTEXT=1048576 ./start.sh restart
curl -s http://127.0.0.1:8888/v1/models  # max_model_len: 1048576
curl -s http://127.0.0.1:8888/health     # max_batch_size: 2
```

Use `http://<spark-address>:8888/v1` as the OpenAI base URL and `Qwen4-35B-A3B-FP8` as the model ID. `./stop.sh` stops the `qwen4-35b-a3b-tf` container.

The explicit `fast-1m` profile serves **1,048,576 tokens per request** (prompt plus output), **two fixed streams**, FP8 KV and MTP. This is the native window in Qwen's config and the Qwen4 CUDA build. No RoPE scaling is needed. The preflight estimates **92 GiB available before loading** with vision enabled. On that profile and window, `PARALLEL=1` budgets **77 GiB**. `PARALLEL=auto` budgets for one stream before loading; TensorFold then admits as many as fit, up to eight.

To reproduce the older measurements below, set `QWEN4_PROFILE`, `PARALLEL` and `CONTEXT` to the values used for that run. Shell settings take precedence over `.env`, which takes precedence over the launch defaults.

The profile requantizes the BF16 dense projections to MXFP8 in memory (`TF_FLASHNEXT_DENSE_MXFP8=1`, output head still BF16). It enables tensor-core QSA scoring and the chunked DeltaNet prompt kernel (`TF_FLASHNEXT_QSA_TC=1`, `TF_FLASHNEXT_GDN_WY=1`). All three can change rounding and replies. The source weights stay read-only. Environment or `.env` values override individual settings; for example, add `TF_FLASHNEXT_DENSE_MXFP8=0` to keep the checkpoint's dense weights.

Prompt passes use up to 8,192 rows when no other stream is decoding and 3,072 otherwise. These sizes affect long-prompt throughput and scratch memory; the [field-log test](#cold-prefill-on-four-lanes) measures how long an already streaming reply actually pauses. Set `TF_FLASHNEXT_CHUNK_SOLO=3072` for the smaller scratch allocation.

On an idle server, the first command below tests admission at and one token beyond the limit. The second also prefills **two distinct full windows**, retrieves a different passphrase from each, generates the final 32 tokens, and checks `/v1/load` for actual overlap. It processes over two million tokens.

```bash
python3 tools/context_boundary.py --context 1048576
python3 tools/context_boundary.py --context 1048576 --fill-streams 2
```

## Precision and speed

| `TF_FLASHNEXT_DENSE_MXFP8` | Dense projections at runtime |
| --- | --- |
| `0` | Keep the checkpoint’s BF16 projections and output head. |
| `1` (default) | Requantize dense projections to MXFP8 in memory at load; keep the BF16 output head. |
| `all` | Also requantize the output head. This can reduce MTP draft acceptance. |

`QWEN4_PROFILE=fast-1m TF_FLASHNEXT_DENSE_MXFP8=0 ./start.sh restart` selects the original dense weights. The NVFP4 profiles independently select four-bit attention projections. `KV_DTYPE=fp8` is a separate, lossy cache setting; `KV_DTYPE=bf16` uses more memory.

On one GB10 the [port author measured](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/tree/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e#performance) **59.4 tok/s** for one greedy prose stream with BF16 projections and **79.2 tok/s** with MXFP8 projections; prefill was about 4% slower with MXFP8. These are the port author’s measurements, not benchmarks from this build.

### Base profile comparison

These measurements predate v4. One GB10 handled one active request at a time: greedy decoding, thinking enabled, 256 generated tokens per prompt. The [`fast-1m` run](#reproducing-single-stream-decode) used three requests per prompt; the [NVFP4 comparison](#dflash2-on-the-same-nvfp4-target) used seven. Rates are median generated tokens per second. Accuracy covers all 1,172 ARC-Challenge test questions.

| Profile | Sky explanation (tok/s) | Python quicksort (tok/s) | ARC-Challenge accuracy |
| --- | ---: | ---: | ---: |
| `fast-1m` | 84.7 | 81.8 | 90.61% |
| `nvfp4-1m` | 117.50 | 129.04 | 87.29% |
| `dflash2-1m` | 131.18 | 149.98 | 87.29% |

DFlash2 was faster on these two prompts; tuned MTP was faster on the held-out French prompt.

### Sampled decode by stream count

These pre-v4 Qwen4-35B-A3B-FP8 runs used temperature `0.7`, thinking enabled and `top_k=20`. The serving profile was not reported. TTFT is time to first token.

| Workload | Concurrent streams | Aggregate decode (tok/s) | Per-stream decode (tok/s) | TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| Code | 1 | 122.8 | 122.8 | 80 |
| Code | 2 | 171.1 | 98.7 | 97 |
| Structured | 1 | 248.1 | 248.1 | 39 |
| Structured | 2 | 397.5 | 206.8 | 102 |
| Prose | 1 | 96.2 | 96.2 | 41 |
| Prose | 2 | 166.3 | 86.2 | 108 |

### Prefill by prompt size

| Prompt size | Input tokens | Prefill (input tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| 4k | 4,146 | 4,865.8 | 933 ms |
| 8k | 8,240 | 5,020.0 | 1.72 s |
| 16k | 16,434 | 4,920.6 | 3.42 s |

### Local GB10 measurements: 1,048,576 context, two lanes

`python3 tools/bench_streams.py http://127.0.0.1:8888 --streams 1,2 --tokens 256 --sizes 20000,80000 --reps 3`. All rows use FP8 KV, MTP, vision and the fast QSA/DeltaNet prompt kernels. Decode is the median of three short-prompt runs (sum of per-stream generation rates); prefill is fresh random prose, cached tokens excluded. All rates are tokens/s.

| Dense / prompt rows per pass | Prose decode, 1 stream | Prose decode, 2 total | Code decode, 2 total | Prefill, ~16k | Prefill, ~63k |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 / 3,072 | 63.5 | 121.2 | 123.6 | 4,771 | 4,735 |
| MXFP8 / 3,072 | 87.2 | 163.2 | 158.6 | 4,658 | 4,576 |
| **MXFP8 / 8,192** (default; 3,072 while another stream decodes) | **86.7** | **162.4** | **157.7** | **4,746** | **4,767** |

With `fast-1m`, TensorFold reported 39.89 GiB at load and 15.18 GiB per full stream. It admitted both with a 9 GiB reserve and a 16 GiB prompt cache.

**Two full requests, 2026-12-05:** the 16 admission checks passed, then `/v1/load` showed both requests running. Each used **1,048,544 prompt tokens (0 cached) + 32 generated** and retrieved its own passphrase from the middle of its prompt (seed `1249026595`). The requests finished in **784.0 s wall time**. The host's lowest sampled `MemAvailable` was **20.6 GiB** (one sample/s); TensorFold's `/memory` reported a device allocation peak of **77.60 GiB** since startup.

### Reproducing single-stream decode

**`fast-1m`, one active request, 2026-12-05:** the [sparkDash code benchmark](https://github.com/MiaAI-Lab/sparkDash/blob/e6bf136b69355cac47b0cf086351d0574b8c33d6/server/collectors/DecodeBench.js#L402-L425) generated 400 tokens at **122.04 tok/s** (median of five), or **120.78 tok/s** including the prompt and the full HTTP request. `/v1/load` peaked at one running and zero waiting on every run. The server still had two 1,048,576-token lanes.

| Request | Thinking | Generated per request | Runs | Median decode (tok/s) | Median end-to-end (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| sparkDash `binary_search`, greedy | Off | 400 | 5 | **122.04** | **120.78** |
| sparkDash hash-map prose, temperature 0.7, top-p 1, top-k 20 | On | 400 | 5 | 71.90 | 71.54 |
| Recipe quicksort with docstring and tests, greedy | Off | 1,024 | 5 | 100.10 | 99.78 |
| Same quicksort, allowed to finish (limit 4,096) | Off | 2,091 | 3 | 100.96 | 100.78 |

sparkDash times the **399 tokens after the first** from first to last streamed output. The five code rates were 121.56, 121.21, 122.04, 123.57 and 123.45 tok/s; median time to first token was 42 ms. The quicksort rows use TensorFold's decode timer. End-to-end is generated tokens divided by the client's total elapsed time in both cases.

To reproduce the code workload with the recipe alone, leave both lanes enabled and send one request at a time. This is the [same single-stream prompt](https://github.com/MiaAI-Lab/sparkDash/blob/e6bf136b69355cac47b0cf086351d0574b8c33d6/src/shared/llmPrompts.js#L58-L75). The client disables thinking and prints the reply token count and timings on stderr:

```bash
prompt='binary_search
def binary_search(nums, target) -> int: index of target in a sorted list, or -1.
Output only Python source. No comments, no docstrings, no markdown fences. Then add tests and the helpers this needs. Keep writing code.'
for run in 1 2 3 4 5; do
  python3 tools/client.py --stream --temperature 0 --max-tokens 400 "$prompt" >/dev/null || break
done
```

Example output: `[Qwen4-35B-A3B-FP8] prompt 78 tok, cached 73, reply 400 tok, finish length, 3.27 s, prefill 0.039 s, 123.4 tok/s, first token 0.04 s`. Only the **400 generated tokens** count toward throughput. A separate greedy comparison produced the same 400-token reply (hash `3d6f52d9b46e`) with drafts on at **122.46 tok/s** and off at **46.63 tok/s**. With drafts on, verification accepted 297 proposals over 102 rounds.

For the original short prose and quicksort prompts with thinking on, use `python3 tools/bench_streams.py http://127.0.0.1:8888 --decode-only --streams 1 --tokens 256 --reps 3`. These measured **84.7** and **81.8 tok/s**, respectively, on the same server. MTP accepts different numbers of tokens per round on these workloads.

To time the complete quicksort instead, allow the model to stop at EOS. This command generated 2,091 tokens on `fast-1m`; its single-run output was `reply 2091 tok, finish stop, 20.39 s, prefill 0.044 s, 102.7 tok/s`.

```bash
python3 tools/client.py --stream --temperature 0 --max-tokens 4096 \
  'Write a Python quicksort with docstring and tests.' >/dev/null
```

On the longer quicksort request (`--max-tokens 1024`, thinking off), a five-draft cap with a 0.65 per-token threshold raised draft acceptance from 70% to 75%, but needed **390** verification rounds instead of **363** for the same 1,024 tokens (token hash `6263dc1b49c9`). Its median was **97.7 tok/s**, versus **100.0 tok/s** with the eight-draft cap and 0.4 running-product threshold. A higher acceptance percentage alone did not make generation faster.

### Single-stream tuning on the original prompts

Each restart was measured with `tools/bench_streams.py --decode-only` on the same prose and code prompts: 256 generated tokens, thinking on, greedy, one active request with two lanes available, median of three. A fresh control gave 86.4 tok/s on prose and 81.8 on code. All 256 tokens were reasoning tokens in both control replies.

| Change from control | Prose (tok/s) | Code (tok/s) |
| --- | ---: | ---: |
| Disable the two-stage BF16 output head | 74.7 | 72.3 |
| Native E4M3 pair conversion in expert and dense kernels | 86.4 | 83.4 |
| Also verify the final MTP candidate when its probability is at least 0.25 | 83.2 | 82.0 |
| Cache separate CUDA graphs for each DeltaNet state-buffer orientation and draft input | 86.4 | 83.9 |
| Requantize large dense projections to NVFP4 in memory | 99.8 | 93.3 |

The native conversion and extra MTP candidate preserved the two control token hashes (`d789f4ad46b6`, `3e1617879809`). Requantizing the large dense projections changed both replies. On separate greedy checks it answered `4` for `len(set([3,3,7,2,7]))` and `1/28` for the probability of drawing two red balls from three red and five blue without replacement. The control answered `3` and `3/28`.

### Opt-in NVFP4 single-stream decode

```bash
QWEN4_PROFILE=nvfp4-1m BUILD_JOBS=3 ./start.sh restart
python3 tools/bench_streams.py http://127.0.0.1:8888 --isolated --tokens 256 --reps 7
```

`nvfp4-1m` builds `tensorfold-qwen4-a3b-nvfp4:v1.2.7-93a2e93`. [Patch 0018](../patches/qwen4-nvfp4/0018-qwen4-nvfp4-runtime.patch) converts the main model’s routed expert weights and, by default, both input and output attention projections **in memory**. For each group of 16 weights the loader tests neighboring representable scales and chooses the one with the smallest squared reconstruction error. The source remains Qwen’s read-only block-FP8 download. The MTP experts stay FP8, the output head BF16, the remaining dense projections MXFP8 and the KV cache FP8. The [single-stream comparison below](#faster-decode-with-the-same-nvfp4-target) measures the subsequent proposal and kernel changes at that precision.

The precision comparison used the original MTP proposal list, **one active request**, two lanes available, the original prose and quicksort prompts, temperature zero, and thinking on. Each of the five sequential requests per workload generated exactly 256 tokens, all reasoning. `/v1/load` peaked at one running and zero waiting. Decode uses TensorFold’s generation timer; end-to-end divides generated tokens by client elapsed time. `--isolated` checks for idle lanes before warming up, verifies that only its own requests were admitted on the same server instance, and rejects short timed replies.

| Runtime weights | Prose decode / end-to-end (tok/s) | Code decode / end-to-end (tok/s) | ARC-Challenge correct | Conditional log loss (nats) |
| --- | ---: | ---: | ---: | ---: |
| Reference (`fast-1m`) | 83.94 / 83.20 | 81.18 / 80.49 | 1,062/1,172 (90.61%) | 0.3681 |
| NVFP4 routed experts only (`TF_FLASHNEXT_NVFP4_ATTENTION=0`) | 101.55 / 100.59 | 102.88 / 101.88 | 1,039/1,172 (88.65%) | 0.4370 |
| NVFP4 experts and attention inputs (`input`) | 112.56 / 111.49 | 109.47 / 108.40 | 1,009/1,172 (86.09%) | 0.5076 |
| NVFP4 experts and both attention projections (`both`, `nvfp4-1m` default) | **113.69 / 112.61** | **121.63 / 120.39** | **1,023/1,172 (87.29%)** | **0.5197** |

After rebuilding the 0018 image with `scripts/prepare.sh` and restarting from the recipe (patch hash `844e8b024007`), `--isolated --tokens 256 --reps 5` printed:

```text
decode prose 1 stream: 113.55 tok/s decode, 112.51 tok/s end-to-end, 256 tok/request (1280/1280 reasoning), median of 5 isolated requests, 2 lanes
decode code  1 stream: 122.36 tok/s decode, 121.10 tok/s end-to-end, 256 tok/request (1280/1280 reasoning), median of 5 isolated requests, 2 lanes
```

TensorFold reported **26.19 GiB** for the loaded model (reference: 39.89 GiB). The rebuilt profile reproduced the trial's two token hashes and all 1,172 ARC decisions. `tools/exact.py --prompts 2 --pad 1024` also matched both token sequences between serial, non-drafted, and concurrent runs.

The rebuilt image passed `python3 tools/context_boundary.py --context 1048576 --fill-streams 2`: both requests ran together, each retrieved its own passphrase from **1,048,544 uncached input tokens** and generated **32 tokens**. Wall time was **809.3 s** (seed `1439917377`); minimum host `MemAvailable` was **41.5 GiB** at one sample/s, and TensorFold's device allocation peak since startup was **57.14 GiB**. With both lanes idle again, a fresh five-run `--isolated` benchmark on the original **short** prompts measured **113.40 / 112.30 tok/s** for prose and **121.12 / 119.79 tok/s** for code (decode / end-to-end).

These are different inference precisions. The fastest profile changed both 256-token hashes (`78393d178da7` and `4ae829fe7253`). On the full [ARC-Challenge test split](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge), it gained 55 answers and lost 94 relative to the reference, a net loss of 39. Each `/v1/decisions` request used the input `Choose the best answer to the science question.` and up to 12 separate `choice` questions, with `Option <label>` as the option name and the dataset's answer text as its description. This scores the labels without thinking. The log loss is the mean negative log probability assigned to the correct label conditional on those options.

Single-stream rates varied with the task and sampling settings, even with the same weights:

| Workload on the `both` profile | Thinking | Generated tokens per request | Runs | Decode / end-to-end (tok/s) |
| --- | --- | ---: | ---: | ---: |
| Original sky explanation, greedy, to EOS | On | 848 (363 reasoning) | 1 | 111.53 / 111.03 |
| Original quicksort, greedy, to EOS | On | 6,730 (2,888 reasoning) | 1 | 141.27 / 141.16 |
| Same quicksort, greedy, to EOS | Off | 1,187 | 3 | 125.17 / 124.76 |
| sparkDash `binary_search`, greedy | Off | 400 | 5 | 148.06 / 146.68 |
| sparkDash hash-map prose, temperature 0.7, top-p 1, top-k 20 | On | 400 | 5 | 89.36 / 88.49 |

Multi-run rows are medians. To reproduce the first two, use `python3 tools/client.py --stream --think --temperature 0 --max-tokens 12288` followed by the [original prompt](../tools/bench_streams.py). Both replies reached a visible answer. In the complete thinking-on quicksort reply, the model corrected its first code block. The final block passed 16 of its 17 generated tests: its `key=len` test expected `"aa"` before `"c"`.

To keep attention at the reference precision while using NVFP4 experts, start with `QWEN4_PROFILE=nvfp4-1m TF_FLASHNEXT_NVFP4_ATTENTION=0 ./start.sh restart`. `QWEN4_PROFILE=fast-1m ./start.sh restart` returns to the reference when the attention override is unset. You can persist the desired profile in `.env`.

### Faster decode with the same NVFP4 target

The `both` configuration of `nvfp4-1m` now uses a [32,768-token MTP proposal list](../patches/qwen4-nvfp4/0019-qwen4-ranked-draft-vocabulary.patch) instead of the original 79,591 rows. That reduces the weight data read at each draft step. The target still verifies over all **248,320** token IDs. A [GB10 CUDA kernel](../patches/qwen4-nvfp4/0020-qwen4-small-nvfp4-attention-output.patch) handles the 4,096-to-2,048 NVFP4 attention output projection for one to eight decode rows. It retains the eight partial sums and their addition order; all eight row counts matched the stock FP32 outputs bit for bit in the kernel test. Prompt passes use their existing kernels.

**Packaged image** (patch hash `519fc22fb190`). Each cell is the median of **seven isolated requests** on the original prompt, in **generated tok/s, server decode / client end-to-end**. Both 1M-token lanes were available; only one request ran. Each generated 256 reasoning tokens. All three restarts used the same binary and weights; only the two runtime switches changed. No build ran during these comparisons.

| Restart | Sky explanation | Python quicksort |
| --- | ---: | ---: |
| Original proposal list and kernel | 111.62 / 110.59 | 118.55 / 117.36 |
| 32k proposal list + small-row kernel | **113.80 / 112.67** | **124.41 / 123.02** |
| Original proposal list and kernel again | 110.95 / 109.94 | 117.29 / 116.04 |

Relative to the midpoint of the two controls, server decode improved **2.26% / 5.50%** (prose / code); end-to-end improved **2.18% / 5.42%**. The generated token-ID hashes were `78393d178da7` and `4ae829fe7253` on every restart.

On a second tuned restart, the seven-request medians were **112.72 / 111.62** on prose and **125.84 / 124.41** on quicksort. Quicksort with thinking off finished at EOS after 1,187 tokens at **127.65 / 127.22** (median of three). With thinking on and a longer output allowance, prose stopped after 848 tokens and quicksort after 6,730, with the same hashes as the original NVFP4 target. Drafted and non-drafted output also matched on a seeded sample (`7163`, 256 tokens) and both greedy concurrency checks. All 1,172 ARC decisions matched the earlier NVFP4 results, including the same 1,023 correct answers.

On that same restart, both requests retrieved their own passphrases from **1,048,544 uncached input tokens** and generated **32 tokens** apiece, with two requests running together (`tools/context_boundary.py --context 1048576 --fill-streams 2`, seed `1613705281`). They finished in **841.0 s**. Minimum host `MemAvailable` was **38.7 GiB** at one sample/s; TensorFold's device allocation peaked at **57.57 GiB** since startup. Repeating the short, single-stream benchmark immediately afterward gave **111.54 / 110.47** on prose and **124.99 / 123.55** on quicksort. The post-fill prose rate fell between the two fresh control restarts; quicksort stayed ahead of both.

**Earlier tuning image.** Two comparisons before packaging used the same prompts, token counts, clocks and isolation checks:

| Restart | Prose | Quicksort |
| --- | ---: | ---: |
| First comparison: stock NVFP4 before | 112.94 / 111.86 | 121.49 / 120.20 |
| 32k proposal list + small-row kernel | **118.12 / 116.99** | **124.52 / 123.19** |
| Stock NVFP4 after | 110.18 / 109.20 | 117.30 / 116.09 |
| 32k proposal list alone | 110.67 / 109.63 | 121.56 / 120.35 |
| Second comparison: stock NVFP4 before | 110.49 / 109.41 | 117.05 / 115.83 |
| 32k proposal list + small-row kernel | **117.54 / 116.34** | **128.41 / 126.95** |
| Stock NVFP4 after | 110.21 / 109.24 | 116.62 / 115.53 |

Relative to the midpoint of the two neighboring controls, the combination gained **5.9% and 6.5% on prose**, **4.3% and 9.9% on quicksort** in the two comparisons. Both original token hashes were unchanged. Verification rounds were 118 → 121 on prose and 109 → 108 on quicksort: fewer rounds were not necessary to make the prose response faster. The previous best seven-run stock measurement was 115.82 / 124.25 tok/s (prose / code, server decode).

On three other prompts with thinking **off** (median of three, 256 tokens each), the second comparison measured **94.88 → 106.56 tok/s** for a French explanation of participatory budgeting, **75.51 → 98.27** for a Chinese explanation of urban heat, and **113.85 → 119.54** for a SQL-formatting task (preceding control → combination, server decode). All three token hashes matched; on the Chinese prompt the number of target verification rounds fell from 177 to 143.

The proposal list was selected independently of the timed prompts, using the official tokenizer, **8,846,406 assistant-reply tokens** from [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) and **2,637,103 Python standard-library tokens**. Half the ranking weight was the overall reply frequency, a quarter Python, and 5% each English, Spanish, German, French and Chinese. IDs 0–255 and all 33 added tokens were retained. Only the resulting IDs ship (file SHA-256 `990510115900d68a80f2141af59f34386b386f490174f8dd6080fffa0fcf2ada`); building and serving need no calibration corpus.

For an A/B on the same image, use the commands below on an idle server. The first restart selects the old proposal list and output kernel; the second selects the faster combination. The reference `fast-1m` profile keeps its existing settings.

```bash
QWEN4_PROFILE=nvfp4-1m TF_FLASHNEXT_NVFP4_ATTENTION=both TF_FLASHNEXT_DRAFT_RANKED=0 TF_FLASHNEXT_NVFP4_SMALL_OUT=0 ./start.sh restart
python3 tools/bench_streams.py http://127.0.0.1:8888 --isolated --tokens 256 --reps 7
QWEN4_PROFILE=nvfp4-1m TF_FLASHNEXT_NVFP4_ATTENTION=both TF_FLASHNEXT_DRAFT_RANKED=32768 TF_FLASHNEXT_NVFP4_SMALL_OUT=1 ./start.sh restart
python3 tools/bench_streams.py http://127.0.0.1:8888 --isolated --tokens 256 --reps 7
```

### DFlash2 on the same NVFP4 target

`QWEN4_PROFILE=dflash2-1m` uses the same local official FP8 checkpoint, in-memory NVFP4 conversions, tokenizer and two 1M-token lanes as `nvfp4-1m`. It changes who proposes the next tokens. The [RadixArk DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) reads target layers 19, 23, 27, 31 and 35 and proposes up to seven tokens in one causal block of eight. The target verifies those proposals against its full vocabulary. Each lane keeps its own target features and the drafter's 2,048-token sliding window.

```bash
# Only on a machine without the drafter: fetch its two files into the Hub cache.
hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
```

For v4, continue with the [quick start](../README.md#quick-start). To reproduce the earlier **two-lane** comparison below on an idle Spark:

```bash
QWEN4_PROFILE=dflash2-1m PARALLEL=2 CONTEXT=1048576 ./start.sh restart
python3 tools/bench_streams.py http://127.0.0.1:8888 --isolated --tokens 256 --reps 7
```

For a local copy outside the Hub cache, set `DFLASH2_DIR` to the directory containing those files. Preparation verifies both SHA-256 digests in their read-only serving mounts before a restart stops the old server. The BF16 weights file is **790,326,352 bytes**, SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`. The launcher never fetches weights. `QWEN4_PROFILE=nvfp4-1m ./start.sh restart` returns to MTP at the same target precision; `QWEN4_PROFILE=fast-1m ./start.sh restart` returns to the higher-accuracy reference.

**Packaged images, one active request on the GB10.** Seven sequential requests per prompt, 256 generated reasoning tokens each, greedy, thinking on. Rates are median **server decode / client end-to-end**, in generated tok/s. Each profile was launched with `./start.sh restart`; the two 1M lanes, target precision and sampling settings were the same. No build or second inference ran during timing.

| Packaged restart | Sky explanation | Python quicksort |
| --- | ---: | ---: |
| DFlash2, first (`24124bcc6630`) | 128.23 / 126.31 | 149.00 / 146.35 |
| Tuned MTP control (`519fc22fb190`) | 117.50 / 116.40 | 129.04 / 127.58 |
| DFlash2, final (`24124bcc6630`) | **131.18 / 129.28** | **149.98 / 147.28** |
| Final vs preceding MTP control | **+11.6% / +11.1%** | **+16.2% / +15.4%** |

Output of the `--isolated` command above on the final restart:

```text
decode prose 1 stream: 131.18 tok/s decode, 129.28 tok/s end-to-end, 256 tok/request (1792/1792 reasoning), median of 7 isolated requests, 2 lanes
decode code  1 stream: 149.98 tok/s decode, 147.28 tok/s end-to-end, 256 tok/request (1792/1792 reasoning), median of 7 isolated requests, 2 lanes
```

In the final token-ID checks, the 256-token sky reply took **94 target rounds** (162 drafts accepted) and quicksort **78** (177 accepted). Drafts off took 255 rounds each. Every token ID matched for both prompts with drafting on and off, and the reply hashes matched MTP (`78393d178da7`, `4ae829fe7253`). On the first packaged restart the seeded sample (`7163`) and the two concurrent greedy replies also matched. `/v1/decisions` reproduced all **1,172** NVFP4 ARC-Challenge scores and choices: **1,023 correct (87.29%)** versus **1,062 (90.61%)** on `fast-1m`. The final restart passed the image and tool-call checks.

**Complete answers.** With thinking on and generation allowed to finish, DFlash2 produced the same 848 tokens on sky at **114.53 / 113.90 tok/s**, and the same 6,730 on quicksort at **168.32 / 168.13** (one run each). With thinking off, quicksort finished after 1,187 tokens at **171.57 / 170.60** (median of three; MTP: 127.65 / 127.22). The separate 400-token sparkDash `binary_search` workload measured **198.87 / 195.51** without thinking (median of five, one active request; sparkDash times output after the first token). Its sampled hash-map prose workload with thinking on measured **87.55 / 87.00**.

**Other prompts.** At the neighboring MTP → DFlash2 restarts, median decode on the French participatory-budgeting prompt went **106.60 → 95.72 tok/s**; Chinese urban-heat prose **99.31 → 98.78**; Python SQL formatting **121.36 → 144.52**. These used thinking off and three requests of 256 generated tokens each. All three kept their token hashes. MTP remains available for workloads where it is faster.

**Two simultaneous full windows.** The first packaged restart passed all 16 admission checks and both retrievals (`tools/context_boundary.py --context 1048576 --fill-streams 2`, seed `3888713013`). Each request used **1,048,544 uncached input tokens + 32 generated** and found its own passphrase; two were observed running. Wall time was **771.2 s**, with **38.6 GiB** minimum host `MemAvailable` and a TensorFold device peak of **58.33 GiB** since startup. The engine reported 26.56 GiB loaded and 15.35 GiB per full lane. After both requests drained, the same short-prompt isolated command gave **132.79 / 130.62** on sky and **149.74 / 147.00** on quicksort.

An earlier A/B on a single trial binary changed only the draft source: MTP measured **113.34 / 112.27** on sky and **123.28 / 121.93** on quicksort, DFlash2 **126.60 / 124.72** and **146.94 / 144.24**. Both the trial and the packaged comparisons used the original prompts and seven isolated requests.

[Patch 0021](../patches/qwen4-dflash2/0021-qwen4-dflash2.patch) adapts the [keys Flash Next adapter](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/tree/ee5c8696a4615ddda52bf6eb9182343284aed9f6) to the recipe's TensorFold v1.2.7 Qwen4 port. The keys and [tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/tree/404deca762b881913e663f5ddf51e627308402c4) recipes use newer TensorFold code at `c05d9ff3`. Keys' published speeds use a different NVFP4 target, a 65,536-token context and 600-token Rust and essay tasks; the figures here were measured locally.

### DFlash2 lanes and context for OpenCode

#### Nosia v4 image and verification

V4 is variant **C**: Marlin changes only the DFlash2 **proposal head**. At startup it packs 65,536 rows from Qwen’s local BF16 head for W4A16 projection. Copy proposals can still use IDs outside the list. The target verifies over all **248,320** IDs and keeps v3’s prefill arithmetic. All 40 layers retain NVFP4 routed expert weights, FP4 gate/up and down activations with FP32 accumulation, and NVFP4 attention projections. Other large dense projections use MXFP8; the target head is BF16 with an affine4 copy. KV is FP8.

The release is `ghcr.io/nosia-ai/qwen4-tensorfold:v4` (`linux/arm64`). To fetch the exact registry manifest and check the **local Docker image ID** used by the launcher:

```bash
image=ghcr.io/nosia-ai/qwen4-tensorfold@sha256:d55976fe3b7268a8d0bf2290f6bcf4e9cef51e787bb4da64f4d4106ac4db8b1d
docker pull "$image"
docker image inspect --format '{{.Id}}' "$image"
# Expected: sha256:d8505b97e5e6c0829c14a6ac9746c80ce36ea76c7ca65c2a29553bbd8b6d529d
```

Maintainers can run [`scripts/publish-image.sh --v4`](../scripts/publish-image.sh) on the Spark with that local image and a GHCR write login. It tags the pinned ID directly, so republishing does not change the binary or its configuration. The package visibility is managed separately on GitHub.

For an offline transfer, export the local `nosia-ai/qwen4-tensorfold:v4` tag on the qualification host, then copy `nosia-v4.tar` to the destination user’s home directory:

```bash
# On the source Spark:
docker image save --output "$HOME/nosia-v4.tar" nosia-ai/qwen4-tensorfold:v4
# On the destination Spark, after copying the archive:
docker image load --input "$HOME/nosia-v4.tar"
docker image inspect --format '{{.Id}}' nosia-ai/qwen4-tensorfold:v4
```

Both methods should give the same local ID. Supply the target checkpoint and drafter separately as shown in the [quick start](../README.md#quick-start). The `tf.patches=bd01807ab297` label is inherited from v3 and cannot distinguish the two binaries. Without access to the v4 image, you can [build a base profile](serving.md#source-built-profiles); `scripts/prepare.sh` does not build the Marlin image.

With no profile override, `start.sh` selects `dflash2-1m`, `PARALLEL=4`, `CONTEXT=524288`, FP8 KV and the v4 image ID. It skips the base build and uses a separate `nosia-v4` kernel cache. The earlier `.env` explicitly setting that profile, geometry and pin still selects the same image. Leave `IMAGE` and `--prompt-precision` unset for this selection.

The measured settings are `TF_FLASHNEXT_DFLASH_MARLIN=1`, `TF_FLASHNEXT_PROMPT_FP4_TC=2`, `TF_FLASHNEXT_SHARED_SIDE=1` and `TF_FLASHNEXT_PREFILL_NVFP4_LT` unset or `0`. The engine admitted four windows (prompt **plus** reply), **7.95 GiB per lane**, with a **17.4 GiB prompt cache** and a **9 GiB reserve**.

```bash
DRY_RUN=1 ./start.sh                        # preview the image, Marlin switch and --prompt-cache-gib 17.4
./start.sh                                  # start if stopped; an already-running server is left in place
docker container inspect --format '{{.Image}}' qwen4-35b-a3b-tf
docker logs qwen4-35b-a3b-tf 2>&1 | grep -F 'nosia.marlin.ready n=65536'
curl -fsS http://127.0.0.1:8888/health     # status: ok, max_batch_size: 4
curl -fsS http://127.0.0.1:8888/v1/load    # lanes: 4
curl -fsS http://127.0.0.1:8888/v1/models  # Qwen4-35B-A3B-FP8, max_model_len: 524288
```

The running container’s `.Image` must match the pinned ID. On `8888`, `python3 tools/toolcheck.py` passed **3/3** (typed call, streamed call, continuation after the tool result). On an idle service, `python3 tools/exact.py --prompts 4 --pad 1024` reproduced all four greedy token sequences in serial, without drafts and concurrently.

#### Return to v3 or two 1M windows

Before switching profiles, pause new requests and wait for `running: 0` and `waiting: 0` in `/v1/load`. `./start.sh restart` stops and removes the active service container without draining it. From the v4 defaults (or the earlier v4 `.env`), choose **one** of these restarts:

| Desired service on `8888` | Command |
|---|---|
| V3: same four 524,288-token windows and FP4 expert activations, original DFlash2 head | `NOSIA_V4_IMAGE= ./start.sh restart` |
| Two 1,048,576-token windows: base DFlash2 image, BF16 routed activations | `QWEN4_PROFILE=dflash2-1m PARALLEL=2 CONTEXT=1048576 TF_FLASHNEXT_PROMPT_FP4_TC=0 ./start.sh restart` |
| V4 again | `./start.sh restart` |

Shell overrides apply to that launch only. To keep v3 across restarts with the four-lane defaults, put an **empty** `NOSIA_V4_IMAGE=` entry in `.env`. To restore the built-in v4 selection, clear any explicit profile, image, geometry or precision overrides from both `.env` and the shell. Local weight path settings can stay.

The v3 and 1M commands use the base DFlash2 image tag. On the qualification host its ID is `sha256:34041fb8d1cc46ce28a714ffc474a8109f969f709b51d6afbe696c9bd2601cb6`. The original v3 container was also kept stopped as `qwen4-35b-a3b-tf-v3`; the launcher does not create that backup automatically.

On that base image, the 1M fallback [retrieved both full windows in 749.62 s](#cold-prefill-on-four-lanes). To use the larger window in [OpenCode](../opencode.json), match `limit.context` to the server and adjust `limit.input` if explicitly set. Restore `limit.context` to `524288` when switching back to four lanes.

#### Nosia v4 benchmark

On December 9, 2026, C (v4) and D (Marlin plus accelerated target prefill) each ran all seven SparkModelBench tests, including `concurrency`, on one GB10 without a profiler. Both used the same inputs, trial, four 524,288-token windows and 17.4 GiB prompt cache. The table compares these **complete runs** with the published v3 run (A), using the same [board references](https://github.com/Enntity/sparkmodelbench/blob/f962fdbdaf00e3647d64b85ab3359ae222ee4652/site/data/leaderboard.json) and [scorer](https://github.com/Enntity/sparkmodelbench/blob/f962fdbdaf00e3647d64b85ab3359ae222ee4652/leaderboard/build.py). C and D are local measurements, not leaderboard submissions.

| Run | SparkIndex | Quality | Code decode, 1 request (tok/s) | Short code, 2 / 4 requests (aggregate tok/s) | Cold 262,144-token input (tok/s) |
|---|---:|---:|---:|---:|---:|
| [V3 (A)](https://github.com/Enntity/sparkmodelbench/tree/f962fdbdaf00e3647d64b85ab3359ae222ee4652/leaderboard/runs/qwen4-35b-a3b-nosia-v3) | 85.2 | 11/12 | 171.65 | 175.51 / 238.20 | 4,695.51 |
| [V4 (C), Marlin proposals](benchmarks/nosia-v4/CARD.md) | **85.5** | **11/12** | **177.12** | **180.55 / 239.34** | **4,708.04** |
| D, experimental target prefill | 83.1 | 10/12 | 167.19 | 174.88 / 232.85 | 4,923.54 |

V4 took **55.68 s** to the first token at 262,144 uncached tokens. The first exact replay reused **262,143** tokens and returned its first token in **0.257 s** (median of three pairs). Like v3, v4 passed **24/24** two-hop retrievals and recorded **0.934305** mean prompt NLL over 55,671 scored tokens; only `security-boundary` missed its quality checks. D also missed `statement-redact`. In a separate four-chat greedy test with 65,536-token windows, v3 and v4 returned identical token IDs cold and on replay; with D, all four replies changed on replay.

**Separate prefill experiment.** Five matched cold prompts per variant at 262,144 tokens gave median input rates of **4,743.733** (A, v3), **5,154.254** (B, accelerated target prefill only), **4,729.146** (C, Marlin only) and **5,168.036 tok/s** (D, both). Those trials measured prefill speed; the complete runs above determined the SparkIndex. V4 keeps v3’s target prefill and selects C for its higher overall score.

**Near-full tool sessions:** v4 has not been tested for four simultaneous continuations at about 523,700 input tokens. V3 returned four correct continuations but restored a near-full prefix for only one. D generated three of four required tool calls, so its continuation wave was never sent. Neither the short tool check nor the 24/24 retrieval score tests this case.

##### Published Nosia submissions

The [December 9 leaderboard](https://github.com/Enntity/sparkmodelbench/blob/f962fdbdaf00e3647d64b85ab3359ae222ee4652/site/data/leaderboard.json) records three DFlash2 submissions under `nosia-ai/qwen4-tensorfold`: [v1](https://github.com/Enntity/sparkmodelbench/tree/f962fdbdaf00e3647d64b85ab3359ae222ee4652/leaderboard/runs/qwen4-35b-a3b-nosia), [v2](https://github.com/Enntity/sparkmodelbench/tree/f962fdbdaf00e3647d64b85ab3359ae222ee4652/leaderboard/runs/qwen4-35b-a3b-nosia-v2) and [v3](https://github.com/Enntity/sparkmodelbench/tree/f962fdbdaf00e3647d64b85ab3359ae222ee4652/leaderboard/runs/qwen4-35b-a3b-nosia-v3). V4’s [benchmark card](benchmarks/nosia-v4/CARD.md) is from a local run.

##### Reproduce the seven-lane run

Use an idle Spark with the [v4 server verified](#nosia-v4-image-and-verification), and [SparkModelBench at `a94a8e07`](https://github.com/Enntity/sparkmodelbench/tree/a94a8e07e3abd20eb6e6ea5b40181f450ae0254f#run) with its pinned submodules and quality runtime. In that checkout, copy `upstream/rigmark/metadata.example.json` to `appliance-v4.json`. Record `context_limit: 524288`, `kv_cache_dtype: FP8`, the image ID, the target and drafter revisions, the W4A4 routed experts, Marlin proposal head, four lanes, 17.4 GiB prompt cache and any competing traffic.

The measured run used loopback port `8891` with the production server stopped. This example uses `8888` on your dedicated Spark with the same trial, inputs and seven tests:

```bash
(
  set -e
  bench="$HOME/sparkmodelbench"
  receipts=$(mktemp -d)
  test "$(docker container inspect --format '{{.Image}}' qwen4-35b-a3b-tf)" = \
    sha256:d8505b97e5e6c0829c14a6ac9746c80ce36ea76c7ca65c2a29553bbd8b6d529d
  python3 "$bench/run.py" --base-url http://127.0.0.1:8888 --model Qwen4-35B-A3B-FP8 \
    --metadata "$bench/appliance-v4.json" --out "$receipts/v4" \
    --effort low --comparison-id sparkmodelbench-v1 --trial bae06ce5008185077f51c805 \
    --lanes decode prefill c4 quality needles fidelity concurrency
  cd "$receipts/v4"
  sha256sum --check SHA256SUMS
  pwd
)
```

The [v4 card](benchmarks/nosia-v4/CARD.md) is a byte-for-byte copy from `runs/qwen4-35b-a3b-nosia-c-full-20261209/` in the benchmark checkout on the measurement host. All **28** files in `SHA256SUMS` verified; `result.json` has SHA-256 `d8a360bda7f22d7af1c0c24ba113ba5959c6900f6850e55194b4e98365ddcaa1`. The manifest identifies that run; timings and hashes of a new run may differ. `concurrency` is optional upstream and must be requested to obtain the aggregate C2/C4/C8 results.

#### Why four lanes?

Before the replay fix and the FP4 activation change, four lanes gained **31% at C4 and 37% at C8** over two, with C1 and C2 within 0.5%. Six lanes started replies sooner but gained only **3.7%** more aggregate C8 throughput than four, with half the context per session. Here C1–C8 are median **aggregate generated tok/s** for 1, 2, 4 or 8 short requests.

| DFlash2 lanes × context per request | C1 | C2 | C4 | C8 | C8 decode per stream (tok/s) | C8 time to first token |
|---|---:|---:|---:|---:|---:|---:|
| 2 × 1,048,576 | 127.9 | 192.3 | 190.6 | 179.9 | 101.3 | 4.38 s |
| 3 × 1,048,576 | 126.7 | 189.6 | 196.8 | 215.0 | 80.2 | 3.33 s |
| **4 × 524,288** | **128.5** | **192.1** | **249.2** | **245.9** | **69.9** | **1.90 s** |
| 6 × 262,144 | 128.1 | 191.4 | 252.1 | 254.9 | 51.2 | 0.52 s |

| Lanes × context | Launcher startup estimate | Engine estimate per full lane | C2 decode per stream | C8 time to finish all eight replies |
| --- | ---: | ---: | ---: | ---: |
| 2 × 1,048,576 | 92 GiB | 15.35 GiB | 106.68 tok/s | 11.38 s |
| 3 × 1,048,576 | 107 GiB (93 GiB in trial) | 15.35 GiB | 105.33 tok/s | 9.53 s |
| **4 × 524,288** | **94 GiB** | **7.95 GiB** | **105.37 tok/s** | **8.33 s** |
| 6 × 262,144 | 86 GiB | 4.26 GiB | 105.74 tok/s | 8.04 s |

With four lanes, TensorFold reported **26.43 GiB** for the model and **16.0 GiB** for the prompt cache. Vision and the **9 GiB** engine reserve were enabled throughout. For the three-lane 1M trial only, `WEIGHTS_GIB=27` reflected the **26.56 GiB** loaded model in the launcher’s estimate. The four- and six-lane setups used the normal preflight.

**Measurement.** The local comparison used the same GB10 on port `8888`, image `fcc64416ec25` (patches `ea20e03d165d`), official FP8 checkpoint, in-memory NVFP4 target, DFlash2 drafter and FP8 KV. [SparkModelBench](https://github.com/Enntity/sparkmodelbench) at `a94a8e07` ran the pinned [RigMark concurrency workload](https://github.com/alexellis/rigmark/tree/946394fa53db83a6865f6e3ae56594e1c299fb2a) with `--lanes concurrency --effort low`. Each configuration ran three rounds per level with each of two comparison IDs (`sparkmodelbench-v1` and `nosia-lanes-1m-repeat`); the two-lane control ran before and after the other configurations. The table uses medians over all corresponding rounds or streams. `/v1/load` confirmed 2, 3, 4 and 6 requests actually running in their respective tests. The [Nosia v2 submission](https://github.com/Enntity/sparkmodelbench/pull/7) used two lanes for its separate seven-test run.

Each short request had 149–158 prompt tokens and generated 256 tokens; every C8 round generated 2,048 tokens, with 41 prompt tokens reused per request. Aggregate throughput divides generated tokens by the time from submission to the last completed reply. Per-stream decode starts at the first token; time to first token includes the queue. All 90 matched stream hashes agreed with the two-lane control.

#### Four-lane BF16 baseline after the replay fix

The local four-lane seven-test receipt `qwen4-35b-a3b-nosia-v3-full` used the replay-fixed image `34041fb8d1cc` (patches `bd01807ab297`) with **BF16** routed activations. It was a control; the published v3 result used **FP4** routed activations. This control measured **4,641.906 input tok/s cold and 66 ms on first replay at 32,768 tokens**, and **231.32 aggregate generated tok/s at C8**. It passed **10/12 quality tasks** (including all four coding repairs), **15/15 decode checks** and **24/24 long-context needles**. Mean NLL was **0.931979** over 55,671 finite prompt scores.

**Short requests on the BF16-activation control (`bd01807ab297`).** Three rounds at each level, with the same `sparkmodelbench-v1` inputs, measured **121.00 / 185.52 / 264.44 / 235.54 aggregate generated tok/s** at C1 / C2 / C4 / C8. The peak was four running; all 45 outputs matched the corresponding pre-fix streams. At C8 each round finished eight 256-token replies; median decode per stream was **67.47 tok/s** and median time to first token, including the queue, was **2.016 s**.

**Completed repairs on that image.** With the four RigMark coding tasks submitted together, Python expiry, Node idempotency, Go worker pool and Go transfer ledger finished in **69.8 s wall time**. The independent judges passed **14/14 checks**, including a regression test for each repair and `gofmt` on both Go tasks. `/v1/load` showed four running and 27 model turns; the replies generated 9,165 tokens in total. The two-lane control below ran the same four tasks in pairs.

**Four simultaneous full windows.** On the same instance, all 16 admission checks passed. Four further requests each consumed **524,256 input tokens (zero cached) + 32 generated** and retrieved only their own passphrase. `/v1/load` recorded exactly four admissions and a peak of four running. Wall time was **580.0 s**; the lowest sampled host `MemAvailable` was **23.9 GiB** (seed `2823818996`). To repeat on an idle server: `python3 tools/context_boundary.py --context 524288 --fill-streams 4`.

#### Time to first token on replay

At **32,768 tokens**, the first replay on `/v1/completions` fell from **7.101 s to 69 ms**. The client timed the first nonempty streamed output on port `8888`. Both runs used four 524,288-token lanes, BF16 routed activations, the same checkpoint and the same RigMark inputs.

| Raw input tokens | Before: first replay (zero cached) | After: cold (zero cached) | After: first replay | Tokens reused |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1.860 s | 1.856 s | **46 ms** | 8,191 |
| 32,768 | 7.101 s | 7.090 s | **69 ms** | 32,767 |
| 65,536 | 14.215 s | 14.118 s | **91 ms** | 65,535 |
| 131,072 | 28.900 s | 28.797 s | **150 ms** | 131,071 |
| 262,144 | 60.875 s | 60.682 s | **240 ms** | 262,143 |

Each row is the median of three cold/first-replay pairs. [SparkModelBench `a94a8e07`](https://github.com/Enntity/sparkmodelbench/tree/a94a8e07e3abd20eb6e6ea5b40181f450ae0254f) ran `--lanes prefill` with comparison ID `sparkmodelbench-v1` and a fresh `cache_salt` per pair. All **15 cold requests** reported zero cached tokens and all **15 first replays** reported input length minus one. Every eight-token stream had the same output hash as its cold pass and as the corresponding pre-fix run (`ea20e03d165d`). The earlier two-lane v2 control measured **69 ms** at 32,768 tokens.

**What is reused.** The `dflash2-1m` [engine patch](../patches/qwen4-dflash2/0023-qwen4-raw-prompt-replay.patch) enables `TF_FLASHNEXT_RAW_TAIL=1`. On the first pass TensorFold can keep the state one token before the end of a raw text or token-ID prompt. An exact replay restores it and processes the last token again. This also applies to short prompts; a single token has no prefix to restore. The key includes every input ID and the length. Editing the last token or extending a prompt cannot reuse that raw snapshot.

A nonempty `cache_salt` selects a namespace inside the existing prompt cache; omitting it selects the unsalted namespace. The cache was **16 GiB** in this replay comparison and **17.7 GiB** on both restarts of the later FP4 qualification. The salt never enters the model input. Chat, Responses and internal compaction requests carry the same namespace. Salted requests bypass disk entries and the unsalted repeat log. Raw snapshots stay in memory until eviction or restart. `TF_FLASHNEXT_RAW_TAIL=0` disables first-pass tail capture.

**Generated IDs with capture on and off.** Two restarts of the same image compared 18 raw inputs, including 1–2 tokens, lengths around 256 and 1,024, an extended 32K input, Python, SQL and French prose. All 216 generated IDs matched across cold passes and replays with both settings. A separate 128-token smoke test reused **127/128** on its first replay (33 ms server time), versus **0/128** with capture off.

**Chats still reuse growing history.** A 31,276-token chat took **6.871 s cold → 67 ms** on replay and reused **31,271** tokens. Adding a follow-up question reused the same history and took **111 ms**. Four distinct chats submitted together went from **4.296 s to 121 ms** median (49–194 ms on replay), reusing **30,623 / 30,643** tokens in total. `/v1/load` showed four running on both passes; each chat returned its own station name with identical generated IDs to its cold reply.

**Reproduce on an idle server.** `python3 tools/raw_replay.py` checks cache counts and eight greedy output IDs at 32,768 tokens with salt A, salt B and no salt, then checks a two-token extension and a 128-token prompt. It prints **server-side** first-token time; the table uses the **client’s** streamed time. In a separate streaming check, four concurrent requests sent identical 8,192-token inputs with different salts: the one previously seen salt reused 8,191 tokens and the three fresh salts reused zero. On replay all four reused 8,191 and returned the same eight IDs. Raw text also hit; editing the last token started cold. `python3 tools/prompt_reuse.py 30k 2 --other` checks a growing chat.

To reproduce the BF16-activation comparison, use the default four-lane geometry on an idle Spark and the same prompt tag on two fresh restarts:

```bash
(
  set -e
  logs=$(mktemp -d)
  trap './start.sh restart' EXIT  # restore the selected four-lane FP4 profile
  TF_FLASHNEXT_PROMPT_FP4_TC=0 TF_FLASHNEXT_RAW_TAIL=0 ./start.sh restart
  python3 tools/raw_replay.py --prompt-tag nosia-raw-v1 --tail-off > "$logs/off"
  TF_FLASHNEXT_PROMPT_FP4_TC=0 TF_FLASHNEXT_RAW_TAIL=1 ./start.sh restart
  python3 tools/raw_replay.py --prompt-tag nosia-raw-v1 > "$logs/on"
  grep '^Generated IDs' "$logs/off" > "$logs/off.ids"
  grep '^Generated IDs' "$logs/on" > "$logs/on.ids"
  diff -u "$logs/off.ids" "$logs/on.ids"
)
```

The patched image was `34041fb8d1cc` (recipe `bd01807ab297`). On the measurement host, `~/sparkmodelbench/runs/qwen4-35b-a3b-nosia-prefill-bd01807ab297/` contains the prefill-only run above; `~/sparkmodelbench/runs/qwen4-35b-a3b-nosia-v3-full/` contains all seven tests on that image. Run `sha256sum --check SHA256SUMS` inside either directory to verify it. The companion chat, concurrency, coding and full-window results are in `~/.cache/qwen4-smb-c8.vfIRekfm/fix-raw.TJqXp0fi/final-measured-04ze46o0/`. These local BF16 controls are separate from the [published Nosia submissions](#published-nosia-submissions).

The three published entries name the package `nosia-ai/qwen4-tensorfold`. The [second submission](https://github.com/Enntity/sparkmodelbench/tree/b60c55c0bbbe296319e371b2cb5ebbf9f4f8b4eb/leaderboard/runs/qwen4-35b-a3b-nosia-v2) used two serving lanes and ran `--lanes decode prefill c4 quality needles fidelity concurrency`; its `concurrency.json`, `result.json` and `CARD.md` match that receipt.

#### Cold prefill on four lanes

These **pre-v4** local SparkModelBench comparisons used the same official checkpoint, DFlash2, FP8 KV, `TF_FLASHNEXT_PROMPT_MX128=1024`, and 8,192/3,072 solo/busy prompt rows. The cold rate divides **input tokens by time to first streamed output**, with zero tokens restored. Replay is the **first** identical request with the same salt; it restored 32,767 tokens at 32K. The [FP4 activation benchmark card](benchmarks/qwen4-dflash2-fp4/CARD.md) lists the individual tasks and all seven tests. The **88.8** below used the [board anchors at the suite revision](https://github.com/Enntity/sparkmodelbench/blob/a94a8e07e3abd20eb6e6ea5b40181f450ae0254f/site/data/leaderboard.json); it is not comparable to the [v4 score using December 9 references](#nosia-v4-benchmark).

**FP4 activations.** `TF_FLASHNEXT_PROMPT_FP4_TC=2` uses the GB10's block-scaled FP4 matrix multiply for the routed experts' gate/up and down projections. It quantizes activations in prefill, speculative verification **and decode**. The official weight files, in-memory NVFP4 routed weights, FP32 accumulators, BF16 output head and FP8 KV stay the same. `=0` uses BF16 expert inputs (W4A16); `=1` changes only gate/up. The following are the four consecutive seven-test runs on image `34041fb8d1cc`, in execution order:

| Routed activations | Cold at 32K, input tok/s (TTFT) | First replay | Quality | Staggered C4, wall | Short C8, aggregate / per-stream decode tok/s | SparkIndex |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W4A16, first control | 4,292 (7.634 s) | 70 ms | 10/12 | 26.63 s | 244.05 / 70.89 | 84.3 |
| W4A4, gate/up only | 4,911 (6.672 s) | 64 ms | 9/12 | 24.98 s | 235.40 / 72.45 | 84.8 |
| **W4A4, gate/up and down** | **5,053 (6.485 s)** | **64 ms** | **11/12** | **23.56 s** | **233.26 / 68.99** | **88.8** |
| W4A16, last control | 4,609 (7.109 s) | 65 ms | 10/12 | 24.84 s | 246.55 / 69.54 | 86.5 |

With both projections in W4A4, cold prefill was **9.6–17.7% faster at 32K** than the two controls. The other cold rates were **4,806 / 5,031 / 4,927 / 4,649 input tok/s** at 8K / 64K / 128K / 256K. At 262,144 tokens, that cut first-token time from **60.73–65.27 s to 56.39 s**. All 15 cold/replay pairs restored **0 / N−1** tokens and returned identical eight-token outputs.

Short C1/C2/C4/C8 aggregate was **140.39 / 182.66 / 247.10 / 233.26 generated tok/s**. C2 and C4 were also slower than the controls (**193.53–195.06** and **251.54–275.16** respectively), while the staggered long-prompt C4 test finished sooner. At C8, the median first token, including reasoning and queueing, took **1.895 s**. Eighteen of the 24 streams used all 256 tokens for reasoning without visible text; completed coding tasks were measured separately.

Both-projection W4A4 passed all four code repairs in the suite, added `statement-redact`, and still missed `security-boundary`. Gate/up alone lost `go-transfer-ledger`. All four runs passed **15/15 decode checks** and **24/24 needles**. W4A4 changed all **45** short concurrency outputs; overall mean NLL on 55,671 finite scores increased from **0.931979 to 0.934305** (lower is better). The receipt prefix is `~/sparkmodelbench/runs/qwen4-35b-a3b-prefill-pair-eed04isj-`, with suffixes `control-after`, `fp4-tc-up`, `fp4-tc-both`, `control` in the order shown. Every directory has a `SHA256SUMS` manifest.

**Independent four-lane qualification.** On consecutive fresh starts, 32K cold rose from **4,714 to 5,132 input tok/s**; first replay took **68 → 64 ms**. Short C8 measured **249.72 → 234.06 aggregate generated tok/s** (−6.3%) and **73.38 → 70.66 tok/s** per stream after first token. A different, uncached 32K field log arrived during a 512-token generation: its median first token improved from **7.249 to 6.746 s**, and the existing decoder's median longest gap from **7.279 to 6.775 s**. Three trials per workload observed two requests running.

On that W4A4 instance the four coding repairs submitted together finished in **72.56 s** (28 model turns, 8,505 generated tokens, **14/14 checks**). All 16 context admission checks passed. Four simultaneous full requests each retrieved only their own passphrase from **524,256 uncached input tokens + 32 generated**, in **545.89 s** with **28.41 GiB** minimum host `MemAvailable` (seed `1673774502`). The earlier W4A16 control took **69.82 s** for all four repairs and **579.98 s** for four full windows with a different seed. Raw replays passed the salt and extension checks; two 1K-padded prompts produced identical token IDs with drafting on/off and concurrently on W4A4. The paired short runs, field log, judged code, full-window replies and telemetry are in `~/.cache/qwen4-smb-c8.vfIRekfm/prefill-tuning.UcgKqy01/qualify-cafkbof7/`.

**Two-window fallback on the pre-v4 base image `34041fb8d1cc`.** Switching to `PARALLEL=2 CONTEXT=1048576` restored W4A16. All 16 admission checks passed, then both requests ran together and each retrieved only its own passphrase from **1,048,544 uncached input tokens + 32 generated**. They finished in **749.62 s** with at least **29.07 GiB** available (seed `2134192006`). The `fallback-2x1m-4qcfesan/` directory beside the four-lane qualification contains both replies and the four-lane FP4 configuration restored on `8888`.

**Chats after returning to four lanes.** A 31,274-token conversation took **6.293 s cold, 67 ms on first replay and 112 ms for a follow-up question**; both later requests reused 31,269 tokens. Four different chats ran together on both passes: median first token **4.006 s cold → 119 ms on replay**, with 30,630 of 30,650 input tokens reused in total. Each returned its own station name with the same generated IDs on both passes. The replies and separate salt, extension and last-token checks are in `deployed-chat-hvwbepiy/` beside the fallback receipt.

##### Other precision settings tested

**FP4 only during prefill** reached **5,051 input tok/s** at 32K (**6.488 s cold, 64 ms on first replay**). Short C8 returned to **239.57 generated tok/s** against **242.69 and 239.72** for its W4A16 controls. But `go-worker-pool` passed its functional tests and failed `gofmt`: the result was **9/12**, versus 10/12 on both controls and 11/12 with W4A4 throughout. The prompt-only variant also scored **0.934305 NLL**. This mode was tested on a separate image (`4740ce1d4c9d`, patches `5e6c9ebcff08`); the selected mode `TF_FLASHNEXT_PROMPT_FP4_TC=2` uses the existing image. The seven-test receipts are `qwen4-35b-a3b-prefill-pair-uvy0nfrz-{phase-control,phase-prompt,control}`.

**Expert tiles and intermediate storage.** These comparisons kept BF16 activations:

| Change relative to its own control | Cold at 32K, input tok/s | First replay at 32K | Quality | SparkIndex |
| --- | ---: | ---: | ---: | ---: |
| K32 expert tiles, FP32 outputs (`TF_FLASHNEXT_PROMPT_EXPERT_TILE=2`) | 4,266 → 4,322 | 70 → 68 ms | 10 → 10 / 12 | 83.4 → 84.2 |
| K32 + BF16 expert outputs (`TF_FLASHNEXT_MOE_B16=1`) | 4,635 → 5,009 | 65 → 67 ms | 10 → 9 / 12 | 86.5 → 85.6 |
| K32 + BF16 storage restricted to prefill (trial image) | 4,385 → 4,727 | 70 → 71 ms | 10 → 8 / 12 | 84.0 → 81.5 |

With FP32 outputs, K32 preserved all **15** cold-prefill output hashes, all **45** short concurrency outputs, the same ten quality tasks, **15/15** decode checks, **24/24** needles and mean NLL **0.931979**. The staggered long-prompt C4 test finished in **25.18 vs 26.97 s** and short C8 aggregate was **217.59 vs 216.25 tok/s**; the decode pillar went from **11.0 to 10.8**. Those are different workloads. The global BF16 setting lost the Go ledger repair. Restricting BF16 storage to prompt passes kept the 45 short outputs but lost both Go repairs. Cutting passes at cache marks (`TF_FLASHNEXT_KEEP_INPASS=0`) also lost the ledger repair. None of those three changes qualifies on coding quality.

In two shorter comparisons in opposite orders, K32 gained **1.95% and 2.06%** at 32K. A fresh 32K field log arriving during a 512-token generation still paused that stream: median longest gap **7.16–7.20 s** with K32 and **7.27–7.28 s** with the control. All four runs returned the same generated IDs on the held-out log and the decoder. K32's short C8 first token took **1.986–1.994 s**, versus **1.894–1.895 s**. In the subsequent seven-test runs K32 alone reached **4,213 tok/s** at 32K, below both surrounding controls (**4,603 and 4,254 tok/s**). K32 plus skipping unused final-layer outputs on intermediate prompt chunks reached **4,460 tok/s**, between the same controls, with short C8 below both at **223.18 tok/s**. Neither establishes a repeatable cold gain without a tradeoff.

The raw receipts are under `~/sparkmodelbench/runs/qwen4-35b-a3b-prefill-pair-<pair>-<arm>/`. The tile/storage pairs are `vz5hz0hf` (`control`, `k32-both`, also `k32-cut`), `0gz6azo3` (`control`, `k32-b16`), `dom0ofqt` (`prompt-control`, `prompt-b16`) and `8fkcs1gg` (`control`, `k32-both`, `final-k32`, `control-after`). The short reverse-order comparison and field log timings are in `~/.cache/qwen4-smb-c8.vfIRekfm/prefill-tuning.UcgKqy01/alternate-uuw9n8hj/`.

To repeat the [earlier FP4/BF16 comparison](#cold-prefill-on-four-lanes), use the [seven-test command](#reproduce-the-seven-lane-run) with the **base DFlash2 image** in the image check and metadata. Clear `NOSIA_V4_IMAGE`, select `TF_FLASHNEXT_PROMPT_FP4_TC=2` (FP4) or `=0` (BF16) at startup, and use a fresh output directory for each run. The separate [FP4 card](benchmarks/qwen4-dflash2-fp4/CARD.md) is from the `fp4-tc-both` run (`result.json` SHA-256 `918ac328c2f3cce36c753e841ae4ed140a78122ca8e5b6123a0888e0d1ee66f1`).

### Two concurrent coding sessions

For two OpenCode sessions with a full 1M window each, the fastest tested profile that passed all four coding tasks was **`dflash2-1m` with `TF_FLASHNEXT_PROMPT_MX128=1024`** (the profile default). To reproduce the historical control, run `QWEN4_PROFILE=dflash2-1m PARALLEL=2 CONTEXT=1048576 ./start.sh restart` from recipe commit `055eeaa` (patch set `ea20e03d165d`). On the current recipe the same command selects the [two-window fallback with the replay fix](#cold-prefill-on-four-lanes). Both use the local official FP8 download, in-memory NVFP4 routed experts and attention projections, other large projections in MXFP8, a BF16 output head and FP8 KV.

| One Spark, two active requests | DFlash2, final restart | Higher-fidelity MTP control |
| --- | ---: | ---: |
| [Short RigMark C2](https://github.com/Enntity/sparkmodelbench/tree/3d80dc3554130ed6a2862eaf8b2f209e9a08796b), aggregate generated tok/s | 202.925 | 102.485 |
| Short C2 per-stream decode, tok/s | 111.635 | 54.207 |
| Short C2 median time to first token | 0.152 s | 0.211 s |
| Six uncached coding prompts in pairs, aggregate generated tok/s | 155.56 | 97.30 |
| Wall time for all four judged coding tasks, two at a time | 89.8 s | 127.9 s |
| Wall time for two cold, full-window retrievals | 759.4 s | 1,347.4 s |

Each short RigMark round produced **512 tokens** (two replies × 256); on DFlash2 each request reused 41 prompt tokens and reached the cap during reasoning, before a visible answer. The uncached run used different prompts. All **1,536 generated IDs** matched across the scored trial, the packaged image and the final restart. The preceding packaged run measured **203.84** on short RigMark C2 and **153.72** on the uncached workload.

| Concurrent RigMark repairs | Generated tokens per task | Wall time for both | Independent checks |
| --- | ---: | ---: | ---: |
| Python expiry / Node idempotency | 976 / 2,898 | 25.4 s | 6/6 |
| Go worker pool / Go transfer ledger | 1,967 / 3,259 | 64.4 s | 8/8 |

All four tasks added regression tests and finished normally: **9,100 generated tokens**, **28 model turns**. The Go acceptance commands reported `ok  rigmark.example/pool  1.073s` and `ok  rigmark.example/ledger  1.014s`.

Two concurrent OpenCode 2.4.4 sessions each read a file, edited it and ran `./check` in its own checkout. One fixed the midnight wrap with `return (end - start) % 1440`; the other fixed JSON Pointer escaping and the empty root. Both commands printed `Public tests passed`; independent judges passed four cases per edit. The sessions took **7.55 s** and **8.21 s**. A separate streamed tool check preserved the integer and array in `add_tags({"doc_id":42,"tags":["urgent","finance","q3"]})` and returned the tool's confirmation `TAGGED-58213-KESTREL`.

**Both windows full on the same restart.** Each request used exactly **1,048,544 uncached input tokens + 32 generated**. Both were observed running. With seed `2915170694`, `gentle-island-1787` had a **374.14 s** time to first token and **0.0805 tok/s** after that; `cold-weaver-7834` had a **757.93 s** time to first token and **27.23 tok/s** after that. The first request's 385.15 s decode interval included the second request's 383.79 s prefill. Both finished in **759.43 s** (**64 generated tokens / 759.43 s = 0.0843 tok/s** including both cold prefills). Minimum host `MemAvailable` was **32.87 GiB**. The test ignores EOS to exercise the last 32 positions; both replies began with their own passphrase.

On the [December 6 board snapshot](https://github.com/Enntity/sparkmodelbench/blob/3d80dc3554130ed6a2862eaf8b2f209e9a08796b/site/data/leaderboard.json), short C2 measured **193.52 aggregate tok/s** for lossy Nosia and **135.65** for calibrated Kindling with 1M-token windows. [Alssndr0/SGLang](https://github.com/Enntity/sparkmodelbench/blob/3d80dc3554130ed6a2862eaf8b2f209e9a08796b/leaderboard/runs/qwen4-35b-a3b-alssndr0-sglang/CARD.md#L53-L62) measured **178.87 aggregate tok/s** with a 262,144-token window and passed **11/12** quality tasks. Each rate is for two short prompts at the indicated context limit.

**Scoring and precision.** The lossy image returned **55,671 finite prompt scores**: short/32K NLL **1.331827 / 0.624399**, about **0.0162 / 0.0171 nats** above the published anchors. An independent check exported the unpruned BF16 target head on the production CUDA kernels, then normalized all 248,320 logits in FP64 on the CPU. Across 932 positions, the largest difference from the HTTP prompt logprobs was **0.00000391 nats**. On this profile `/v1/decisions` uses the ordinary MXFP8 kernels rather than the optimized generation prefill path. For example, the same label after 71 tokens scored **−19.125011** in generation and **−15.312857** in decisions; each agreed with its own raw logits. Turning off the optimized prompt kernel made the endpoints agree, but yielded only **3/4 coding tasks**: the Go ledger passed its functional tests and failed `gofmt`. That configuration reached **199.32** on short C2.

The higher-precision comparison used the same local official download, BF16 KV and the checkpoint's dense projections, with only layers 34 and 35's routed experts converted to NVFP4 (mask `0c00000000`). The mask was frozen on a separate calibration split. On 1,024 held-out positions, comparing all 248,320 logits at each position gave mean KL **0.002315 nats**, document-bootstrap upper bound **0.003018**, and p95 **0.007398**; the top token matched the reference **1,004/1,024** times. Converting *all* routed layers with the other settings held fixed gave mean KL **0.075674** and **911/1,024** top-token matches.

With the frozen mask, MTP and DFlash2 returned the same **1,536 generated IDs** on the uncached coding prompts. MTP measured **97.31 aggregate tok/s**, DFlash2 **96.58** and **96.71** on two restarts; bracketing runs with DFlash2 and zero converted layers measured **88.91** and **91.35**. The MTP control passed both OpenCode edits and all four coding tasks, finishing the two pairs in **31.2 s** and **96.6 s**. Its short/32K NLL was **1.318305 / 0.608210**.

The BF16-KV control also retrieved `silver-river-6309` and `steady-quilt-8904` with both windows full (seed `1493148170`). Each request used **1,048,544 uncached prompt tokens + 32 generated**. TTFT was **675.6 / 1,341.3 s**, decode **4.02 / 5.22 tok/s**, combined wall time **1,347.4 s**, and minimum host `MemAvailable` **7.28 GiB**. This run used text-only serving, a 1 GiB prompt cache and a 6 GiB reserve.

## Eight-request serving on one Spark

```bash
QWEN4_PROFILE=fp8-mtp-c8 PARALLEL=8 CONTEXT=147456 ./start.sh restart
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/load
```

`fp8-mtp-c8` serves `Qwen4-35B-A3B-FP8` with **eight fixed lanes**, **147,456 tokens per request** and **BF16 KV**. The preflight budgets 94 GiB with vision on; at load TensorFold reported 41.41 GiB for the model and 3.96 GiB per full lane. It preserves the checkpoint's routed expert bytes and block scales, dense projections and output head. Qwen's own MTP head proposes tokens; the target verifies them. The context includes the reply: it fits the largest measured two-hop needle prompt (144,573 tokens) plus the suite's 2,048-token output budget. All four scored prefill depths fit; the optional 262,144-token prefill does not.

**Matched controls**, one GB10 on port `8888`. RigMark generated **256 tokens per request** at every level, with three rounds per level. C1, C4 and C8 below are median **actual generated tokens / total elapsed seconds**, including prompt processing and queuing. The last column is per-stream decode after the first token. The C4 column here is the short concurrency workload, distinct from the suite’s staggered long-prompt C4 test.

| Target / draft / KV | Lanes × context | C1 | C4 | C8 | C8 per-stream decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 experts and attention, MXFP8 dense / DFlash2 / FP8 | 2 × 1,048,576 | 128.26 | 184.13 | 190.90 | 103.13 |
| Same lossy target, drafter and KV | 8 × 147,456 | 128.29 | 242.38 | 285.55 | 42.56 |
| Official FP8 experts, MXFP8 dense / DFlash2 / BF16 | 8 × 147,456 | 90.20 | 172.18 | 188.04 | 30.53 |
| Official FP8 experts, MXFP8 dense / MTP / BF16 | 8 × 147,456 | 80.95 | 171.73 | 215.76 | 30.59 |
| Official FP8 experts, checkpoint BF16 dense / MTP / BF16, native QSA/DeltaNet rounding | 8 × 147,456 | 67.03 | 152.46 | 219.44 | 31.52 |
| Same weights and KV, tiled QSA/DeltaNet prefill, 32,768 MTP proposal rows | 8 × 147,456 | 62.25 | 145.61 | 213.58 | 29.63 |
| Same trial image, original 79,591 MTP proposal rows | 8 × 147,456 | 68.22 | 154.08 | **220.84** | 31.13 |

Admitting eight requests on the **same NVFP4 target** increased C8 by 49.6%; median C8 time to first token fell from 4.269 to 0.571 s. The eight-lane MTP control with original weights generated 2,048 tokens in each C8 round. The two-lane run’s higher per-stream decode rate describes the streams that were *already running*. It doesn’t count the time the other requests waited.

The `fp8-mtp-c8` default uses the original proposal list (`TF_FLASHNEXT_DRAFT_RANKED=0`). It reached 0.651 s median C8 TTFT. Both fresh restarts reused a median of 41 template tokens, and all 45 streamed output hashes and finish reasons agreed across list sizes. A CPU image build overlapped the 32K-list trial, so the 7.26 tok/s difference cannot be attributed entirely to the list. Repeating the 32K-list workload after its prompts were cached gave 232.34 tok/s with 150 median reused tokens; pinning it to the performance cores gave 232.36 tok/s under the same warm-prefix conditions.

Two changes to draft verification were also timed. With MXFP8 dense weights, grouping DFlash2 verification into a causal frame raised C8 from 188.04 to 198.74 tok/s; MTP reached 215.76 on that target. With checkpoint BF16 dense weights and native QSA/DeltaNet rounding, replaying a shared CUDA graph for MTP verification gave 217.11 tok/s against 219.44 without it. Neither trial changed the selected profile.

The comparison uses [SparkModelBench `3d80dc35`](https://github.com/Enntity/sparkmodelbench/tree/3d80dc3554130ed6a2862eaf8b2f209e9a08796b) with both pinned submodules, `--effort low --comparison-id qwen4-35b-a3b-sparkqwen --trial nosia-c8-20261206-073d53`. To reproduce the native-rounding control, use `fast-1m` with `CONTEXT=147456 PARALLEL=8 KV_DTYPE=bf16 TF_FLASHNEXT_DENSE_MXFP8=0 TF_FLASHNEXT_QSA_TC=0 TF_FLASHNEXT_GDN_WY=0 TF_FLASHNEXT_ATTN_LANES=1`.

The board defines **lossless** by official target-weight precision and BF16/FP16 KV; **calibrated** requires a calibrated checkpoint or a low-KL calibrated overlay. The eight-lane MTP profile with default precision meets the former definition. A shorter context or a smaller *proposal* vocabulary does not calibrate the target. Measured short- and 32K-prompt NLL are separate from the metadata tier.

**Prompt-score check.** [Patch 0022](../patches/qwen4-c8/0022-flashnext-prompt-logprobs.patch) implements `/v1/completions` `prompt_logprobs` on the single-GPU target. The first token has no prior context. Each remaining token is scored from the preceding hidden state using the full 248,320-column head, including transitions between prompt chunks. The scorer reuses 32 rows of the existing round buffer (15.16 MiB of BF16 logits at a time). A saved prefix has no prompt scores, so a scoring request starts at row zero.

On the official-weight MTP trial, the frozen corpus (`123bf1032502…`) gave **1.316962 NLL on 24,205 short tokens** and **0.608208 NLL on 31,466 long tokens** (31,498-token prompt). Both buckets had zero non-finite scores. The differences from the published anchors were +0.001362 and +0.000908 nats, within the ±0.015 deadband. Across six next-token checks, the returned scores agreed within 0.000001 nats with the independent `/v1/decisions` label probability times its full-vocabulary label mass. Replaying a prompt produced identical scores.

### Complete SparkModelBench run

On 2026-12-06, all seven lanes ran against one `fp8-mtp-c8` server (`b5c8d8aa8f8a`) on port `8888`. The pinned scorer gave **71.9 SparkIndex** using the Qwen4 anchors from [board revision `3d80dc35`](https://github.com/Enntity/sparkmodelbench/blob/3d80dc3554130ed6a2862eaf8b2f209e9a08796b/site/data/leaderboard.json). The published scores below are from that same snapshot.

| One DGX Spark | Precision tier | SparkIndex | C4 aggregate tok/s | C8 aggregate tok/s |
| --- | --- | ---: | ---: | ---: |
| This recipe, `fp8-mtp-c8` (local) | lossless | 71.9 | 149.12 | 213.91 |
| Nosia (first submission) | lossy | 80.2 | 194.96 | 184.58 |
| SparkQwen Strict (published) | lossless | 74.5 | 110.57 | 152.18 |
| Alssndr0/vLLM (published, RadixArk NVFP4 target) | calibrated | [92.7](https://github.com/Enntity/sparkmodelbench/blob/3d80dc3554130ed6a2862eaf8b2f209e9a08796b/site/data/leaderboard.json#L1388-L1397) | 280.83 | [431.44](https://github.com/Enntity/sparkmodelbench/blob/3d80dc3554130ed6a2862eaf8b2f209e9a08796b/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm/CARD.md#L53-L62) |

SparkIndex is relative to the board’s reference values. The [December 7 snapshot](https://github.com/Enntity/sparkmodelbench/blob/8eb854f9a00ddba8249f2d865c368ca4f3317cd6/site/data/leaderboard.json#L3759-L3768) scores the same Alssndr0 run **91.1**. The underlying C8 measurement is unchanged: **431.44 aggregate generated tok/s**, **62.40 tok/s per stream**. [Current board entry](https://enntity.github.io/sparkmodelbench/?run=qwen4-35b-a3b-alssndr0-vllm).

Each of the three local C8 rounds generated **2,048 tokens** (eight requests × 256); the median stream decoded at **30.85 tok/s**, with **0.698 s** median time to first token. The C8 rate is **15.9% above the first Nosia submission**, but the weighted concurrency pillar rounds to **4.1/8** for both because it also counts C4. The earlier **220.84** result was a separate trial. All 508 greedy output IDs matched between drafts off, serial MTP and eight simultaneous MTP requests before this run.

| Pillar | Points | What the local receipt measured |
| --- | ---: | --- |
| Quality | 20.7/25 | 10/12 tasks passed; `statement-redact` exhausted its token cap and `security-boundary` failed its checks. |
| Fidelity | 20.0/20 | 24/24 two-hop needles; 55,671 finite prompt scores with short/long NLL of 1.316962/0.608208. |
| Staggered C4 | 15.7/20 | All streams completed; 29.92 s median wall, 0.91 s maximum visible gap. |
| Prefill | 6.3/15 | Cold 8K/32K/64K/128K: 4,698/4,623/4,544/4,439 input tok/s. All 12 cold requests and all 12 immediate replays reported zero cached tokens. At 32K, replay took 7.266 s versus 7.088 s cold. |
| Decode | 5.2/12 | 85.18 code, 57.54 prose and 78.31 structured tok/s; 12/15 output gates passed (2/5 on code). |
| Concurrency | 4.1/8 | C1/C2/C4/C8: 65.73/96.30/149.12/213.91 aggregate generated tok/s. Eight active lanes were observed; minimum host memory available was 36.0 GiB. |

The local receipt directory is `$HOME/.cache/qwen4-smb-c8.vfIRekfm/fp8-packaged8/` on the measurement host. It contains `CARD.md`, `result.json` (SHA-256 `420afad545928e42d1f2481ef6b645ed4a342ee1abac31524eef032ef1e2c589`), the raw lane outputs and `SHA256SUMS`. From that directory `sha256sum --check SHA256SUMS` verifies all 27 listed files. The local run has not been submitted to the board.

## Dependency check (2026-12-05)

[TensorFold v1.3.10](https://github.com/ashhart/TensorFold/releases/tag/v1.3.10) is newer than the v1.2.7 build here. Its native Qwen4 MoE path recognizes [packed TFQ experts](https://github.com/ashhart/TensorFold/blob/v1.3.10/zig/src/native/cuda_open.zig); its other [Flash Next CUDA path](https://github.com/ashhart/TensorFold/blob/v1.3.10/zig/src/families/flashnext/cuda_prompt_wt.zig) is compiled for 48 layers and hidden size 2,560. Neither is a drop-in for this 40-layer, hidden-size-2,048 block-FP8 checkpoint. The Qwen4 patch series does not apply cleanly to that tag. The [FP8 port](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/commit/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e) and Qwen's checkpoint are both at their latest published `main` revisions as of this check.

| Build dependency | In the tested image | Latest stable/release checked |
| --- | --- | --- |
| [Zig](https://ziglang.org/download/) | 0.17.0 (TensorFold v1.2.7's CI version) | 0.17.1 |
| [NVIDIA PyTorch base](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/index.html) | 26.07, CUDA 13.3.1 | 26.11, CUDA 13.5.0 |
| [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo/releases) / [libwebp](https://github.com/webmproject/libwebp/tags) | 3.1.4.1 / 1.6.0 | 3.2.1 / 1.6.0 |
| [pypdfium2](https://pypi.org/project/pypdfium2/) / [FFmpeg](https://ffmpeg.org/download.html) | 5.14.0 / 9.0.2 (engine's video build pin) | 5.15.2 / 9.1 |

These are version comparisons. The measurements here use the pinned toolchain and media libraries; the newer base and build dependencies have not been qualified on this Spark.
