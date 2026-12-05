# Qwen4-35B-A3B-FP8 on one DGX Spark

`./start.sh` serves [Qwen’s official FP8 checkpoint at `4d35041f`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c)
with TensorFold v1.2.7. Its native CUDA kernels are compiled for the GB10 and Qwen4’s hidden size of 2,048, 40 layers and 256 experts (eight active per token).
The weights are block-128 FP8 routed experts with FP32 scales and BF16 dense projections. The local image is `tensorfold-qwen4-a3b:v1.2.7-93a2e93`.

## Build and check without starting a server

Run from the recipe root:

```bash
export MODEL_DIR="$HOME/models/hf/Qwen4-35B-A3B-FP8"
BUILD_JOBS=3 scripts/prepare.sh --image-only
```

`--image-only` can run while the model downloads. It builds and checks the binary without fetching weights or opening a serving port. `BUILD_JOBS` limits the parallel Zig/CUDA compilation jobs.

```bash
scripts/prepare.sh --verify-weights   # after downloading: verify the official bytes once (~56 GiB read)
DRY_RUN=1 ./start.sh                 # check the launch arguments and print the memory estimate
```

`MODEL_DIR` can point at an `hf download --local-dir` directory or a Hub `snapshots/<revision>` directory. If unset, the scripts look first in
`~/models/hf/Qwen/Qwen4-35B-A3B-FP8`, then `~/models/hf/Qwen4-35B-A3B-FP8`.

Ordinary preparation checks the config, index, tokenizer and chat template against the pinned release, plus all 33 shard headers, tensor names and file lengths. `--verify-weights` also compares every shard's SHA-256 with Qwen’s published Git LFS digest. Use it after a download or a disk copy; regular starts keep the quick check. To check just the download without Docker, run `python3 scripts/check_qwen4.py --verify-weights "$MODEL_DIR"`.

Preparation checks the same `/tmp/qwen4-model` view the server will open, in a disposable container with no GPU or network. It mounts the download read-only at `/weights`; for a Hub snapshot it mounts the enclosing model cache so `../../blobs` links resolve. The view links the three `tokenizer-compat/` files at its root. Links to files outside the mount are reported during preparation or before a restart can stop the existing server. No checkpoint files are copied or written.

## Two streams with a 1M-token window

```bash
./start.sh                               # use "./start.sh restart" to replace a running Qwen4
curl -s http://127.0.0.1:8888/v1/models  # max_model_len: 1048576
curl -s http://127.0.0.1:8888/health     # max_batch_size: 2
```

Use `http://<spark-address>:8888/v1` as the OpenAI base URL and `Qwen4-35B-A3B-FP8` as the model ID. `./stop.sh` stops the `qwen4-35b-a3b-tf` container.

The default is **1,048,576 tokens per request** (prompt plus output), **two fixed streams**, FP8 KV and MTP. This is the native window in Qwen's config and the Qwen4 CUDA build. No RoPE scaling is needed. The preflight estimates **92 GiB available before loading** with vision enabled. `PARALLEL=1 ./start.sh` keeps the full context and budgets **77 GiB**. `PARALLEL=auto` budgets for one stream before loading; TensorFold then admits as many as fit, up to eight.

The profile requantizes the BF16 dense projections to MXFP8 in memory (`TF_FLASHNEXT_DENSE_MXFP8=1`, output head still BF16). It enables tensor-core QSA scoring and the chunked DeltaNet prompt kernel (`TF_FLASHNEXT_QSA_TC=1`, `TF_FLASHNEXT_GDN_WY=1`). All three can change rounding and replies. The source weights stay read-only. Environment or `.env` values override individual settings; for example, add `TF_FLASHNEXT_DENSE_MXFP8=0` to keep the checkpoint's dense weights.

Prompt passes use up to 8,192 rows when no other stream is decoding and 3,072 otherwise. The larger passes improved long-prompt throughput while the smaller busy passes limit the wait between generated tokens for the other client. Set `TF_FLASHNEXT_CHUNK_SOLO=3072` for the smaller scratch allocation.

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

On the reference profile, `TF_FLASHNEXT_DENSE_MXFP8=0 ./start.sh restart` selects the original dense weights. The optional profile independently selects NVFP4 for its attention projections. `KV_DTYPE=fp8` is a separate, lossy cache setting; `KV_DTYPE=bf16` uses more memory.

On one GB10 the [port author measured](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/tree/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e#performance) **59.4 tok/s** for one greedy prose stream with BF16 projections and **79.2 tok/s** with MXFP8 projections; prefill was about 4% slower with MXFP8. These are the port author’s measurements, not benchmarks from this build.

The README reports throughput and time to first token for [sampled decode on Code, Structured, and Prose at temperature 0.7 with one and two streams](../README.md#sampled-decode-by-stream-count) and for [prefill on 4k, 8k, and 16k prompts](../README.md#prefill-by-prompt-size).

### Local GB10 measurements: 1,048,576 context, two lanes

`python3 tools/bench_streams.py http://127.0.0.1:8888 --streams 1,2 --tokens 256 --sizes 20000,80000 --reps 3`. All rows use FP8 KV, MTP, vision and the fast QSA/DeltaNet prompt kernels. Decode is the median of three short-prompt runs (sum of per-stream generation rates); prefill is fresh random prose, cached tokens excluded. All rates are tokens/s.

| Dense / prompt rows per pass | Prose decode, 1 stream | Prose decode, 2 total | Code decode, 2 total | Prefill, ~16k | Prefill, ~63k |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 / 3,072 | 63.5 | 121.2 | 123.6 | 4,771 | 4,735 |
| MXFP8 / 3,072 | 87.2 | 163.2 | 158.6 | 4,658 | 4,576 |
| **MXFP8 / 8,192** (default; 3,072 while another stream decodes) | **86.7** | **162.4** | **157.7** | **4,746** | **4,767** |

With the selected profile, TensorFold reported 39.89 GiB at load and 15.18 GiB per full stream. It admitted both with a 9 GiB reserve and a 16 GiB prompt cache.

**Two full requests, 2026-12-05:** the 16 admission checks passed, then `/v1/load` showed both requests running. Each used **1,048,544 prompt tokens (0 cached) + 32 generated** and retrieved its own passphrase from the middle of its prompt (seed `1249026595`). The requests finished in **784.0 s wall time**. The host's lowest sampled `MemAvailable` was **20.6 GiB** (one sample/s); TensorFold's `/memory` reported a device allocation peak of **77.60 GiB** since startup.

### Reproducing single-stream decode

**Serving defaults, one active request, 2026-12-05:** the [sparkDash code benchmark](https://github.com/MiaAI-Lab/sparkDash/blob/e6bf136b69355cac47b0cf086351d0574b8c33d6/server/collectors/DecodeBench.js#L402-L425) generated 400 tokens at **122.04 tok/s** (median of five), or **120.78 tok/s** including the prompt and the full HTTP request. `/v1/load` peaked at one running and zero waiting on every run. The server still had two 1,048,576-token lanes.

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

To time the complete quicksort instead, allow the model to stop at EOS. This command generated 2,091 tokens on the default profile; its single-run output was `reply 2091 tok, finish stop, 20.39 s, prefill 0.044 s, 102.7 tok/s`.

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

QWEN4_PROFILE=dflash2-1m ./start.sh restart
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

## Dependency check (2026-12-05)

[TensorFold v1.3.10](https://github.com/ashhart/TensorFold/releases/tag/v1.3.10) is newer than the v1.2.7 build here. Its native Qwen4 MoE path recognizes [packed TFQ experts](https://github.com/ashhart/TensorFold/blob/v1.3.10/zig/src/native/cuda_open.zig); its other [Flash Next CUDA path](https://github.com/ashhart/TensorFold/blob/v1.3.10/zig/src/families/flashnext/cuda_prompt_wt.zig) is compiled for 48 layers and hidden size 2,560. Neither is a drop-in for this 40-layer, hidden-size-2,048 block-FP8 checkpoint. The Qwen4 patch series does not apply cleanly to that tag. The [FP8 port](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/commit/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e) and Qwen's checkpoint are both at their latest published `main` revisions as of this check.

| Build dependency | In the tested image | Latest stable/release checked |
| --- | --- | --- |
| [Zig](https://ziglang.org/download/) | 0.17.0 (TensorFold v1.2.7's CI version) | 0.17.1 |
| [NVIDIA PyTorch base](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/index.html) | 26.07, CUDA 13.3.1 | 26.11, CUDA 13.5.0 |
| [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo/releases) / [libwebp](https://github.com/webmproject/libwebp/tags) | 3.1.4.1 / 1.6.0 | 3.2.1 / 1.6.0 |
| [pypdfium2](https://pypi.org/project/pypdfium2/) / [FFmpeg](https://ffmpeg.org/download.html) | 5.14.0 / 9.0.2 (engine's video build pin) | 5.15.2 / 9.1 |

These are version comparisons. The measurements here use the pinned toolchain and media libraries; the newer base and build dependencies have not been qualified on this Spark.
