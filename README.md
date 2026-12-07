# Qwen4-35B-A3B-FP8 on NVIDIA DGX Spark

This [Nosia AI](https://github.com/nosia-ai) recipe serves [Qwen’s official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on a single DGX Spark using [TensorFold](https://github.com/ashhart/TensorFold). The OpenAI-compatible chat API listens on port `8888`. The [selected OpenCode setup](#use-opencode-on-the-spark) runs **four requests at once, with 524,288 tokens per request** (prompt and reply combined). A fresh checkout without a `.env` starts the `fast-1m` profile with two 1,048,576-token windows.

## Quick start

On the Spark (GB10, 128 GB unified memory), you’ll need Git, Python 3, curl, and Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Allow about 56 GiB of disk for the checkpoint and another 40 GiB free under Docker’s data root for the image build.

```bash
git clone https://github.com/nosia-ai/Qwen4-35B-A3B-DGX-Spark.git
cd Qwen4-35B-A3B-DGX-Spark
```

**Use the local checkpoint.** The launcher looks in `~/models/hf/Qwen/Qwen4-35B-A3B-FP8`, then `~/models/hf/Qwen4-35B-A3B-FP8`. For another location, set `MODEL_DIR` to the absolute path of the download or Hub snapshot. It mounts the weights read-only. If the checkpoint is missing, download the pinned revision once with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --local-dir "$HOME/models/hf/Qwen/Qwen4-35B-A3B-FP8"
```

**Start the server.** With vision enabled, the launcher estimates 92 GiB of available memory for two full windows. If you have room for one, use `PARALLEL=1 ./start.sh` (77 GiB).

```bash
./start.sh
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/health
```

On a fresh checkout, the launcher uses `fast-1m`. Its first start builds `tensorfold-qwen4-a3b:v1.2.7-93a2e93` from TensorFold v1.2.7 and the [Qwen4 patches](patches/qwen4/), checks the checkpoint, and sends a test chat request. With the defaults, `/v1/models` lists `Qwen4-35B-A3B-FP8` with `max_model_len: 1048576`, and `/health` reports `max_batch_size: 2`.

## Send a chat request

```bash
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "What is the capital of Japan?"}],
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 32
  }'
```

Read the reply from `choices[0].message.content`. This request turns thinking off so the short token budget goes to the answer.

### Use OpenCode on the Spark

For concurrent coding sessions, use **DFlash2 with four 524,288-token windows**. The launcher budgets **94 GiB** at startup with vision enabled. This profile uses the local official FP8 checkpoint and the [pinned DFlash2 drafter](docs/qwen4-fp8.md#dflash2-on-the-same-nvfp4-target). Set these values in `.env` next to `start.sh`:

```dotenv
QWEN4_PROFILE=dflash2-1m
PARALLEL=4
CONTEXT=524288
```

Run `./start.sh restart`, then `opencode` in each terminal. `/health` should report `max_batch_size: 4` and `/v1/models` should report `max_model_len: 524288`. The [OpenCode project config](opencode.json) selects `tensorfold/Qwen4-35B-A3B-FP8` at `http://127.0.0.1:8888/v1`, with tools, streamed reasoning and up to 32,768 output tokens within that window. For another project, copy the `providers.tensorfold` entry and select the model with `/models`.

With this geometry and FP8 KV, `start.sh` uses **FP4 activations** for both routed expert projections during prefill, speculative verification and decode. On one GB10 this raised cold input throughput at 32K by **9.6–17.7%**, at a cost of **4.4–5.4%** in short C8 aggregate output. Short C2 and C4 throughput also fell. The BF16 controls ran before and after the FP4 trials on the same weights and image.

| Local SparkModelBench measurement | BF16 routed activations | Selected FP4 activations |
|---|---:|---:|
| 32,768 uncached tokens: time to first token | 7.109–7.634 s | **6.485 s (5,053 input tok/s)** |
| First exact replay: time to first token | 65–70 ms | **64 ms** (32,767 tokens reused) |
| Eight short requests on four lanes: aggregate generated tok/s, including queueing | 244.05–246.55 | **233.26** |
| Same requests: median decode per stream after first token | 69.54–70.89 tok/s | **68.99 tok/s** |
| Quality tasks passed | 10/12 | **11/12** |
| SparkIndex, fixed local anchors | 84.3–86.5 | **88.8** |

- **Coding:** All four repairs finished when submitted together: **14/14 checks in 72.6 s**, versus 69.8 s on the earlier BF16 control.
- **Chat replay:** Four distinct chats took **4.006 s cold and 119 ms on first replay** (median), with identical generated IDs per chat.
- **Full windows:** All four requests retrieved only their own passphrase from **524,256 uncached input tokens + 32 generated** each. They finished in **545.9 s** with at least **28.4 GiB** available.

[Benchmark card](docs/benchmarks/qwen4-dflash2-fp4/CARD.md) · [Precision comparison and reproduction](docs/qwen4-fp8.md#cold-prefill-on-four-lanes) · [Why four lanes?](docs/qwen4-fp8.md#why-four-lanes)

**Choose a different tradeoff.** `TF_FLASHNEXT_PROMPT_FP4_TC=0 ./start.sh restart` keeps four lanes with BF16 routed activations. For **two 1,048,576-token windows**, run `QWEN4_PROFILE=dflash2-1m PARALLEL=2 CONTEXT=1048576 ./start.sh restart` and match OpenCode’s `limit.context` (and `limit.input` if explicitly set). This fallback uses BF16 routed activations by default; both requests retrieved their own passphrases from full uncached windows in **749.6 s**. [Two-session coding comparison with MTP](docs/qwen4-fp8.md#two-concurrent-coding-sessions).

### Connect Nosia

For a [Nosia deployment](https://github.com/nosia-ai/nosia#configuration) using an external chat backend, set these values in **Nosia’s environment**:

```dotenv
AI_BASE_URL=http://<spark-address>:8888/v1
LLM_MODEL=Qwen4-35B-A3B-FP8
```

Replace `<spark-address>` with a hostname or IP reachable from Nosia’s containers. Other OpenAI-compatible clients use the same base URL and model ID. If Nosia sends embeddings through `AI_BASE_URL` too, point it at a gateway that routes chat to the Spark and embeddings to your embedding service.

## Choose a serving profile

The three `-1m` profiles load the same read-only checkpoint and support two full context windows:

- **`fast-1m` (default):** Keeps Qwen’s block-FP8 routed experts and BF16 output head, converts dense projections to MXFP8, and uses the model’s own multi-token prediction (MTP) head to propose tokens.
- **`nvfp4-1m`:** Converts the main routed experts and attention projections to four bits in memory. It uses tuned MTP, so no additional weights are needed.
- **`dflash2-1m`:** Uses the same NVFP4 target, with a separate [RadixArk DFlash2 drafter](docs/qwen4-fp8.md#dflash2-on-the-same-nvfp4-target) to propose tokens. Download the pinned drafter first; set `DFLASH2_DIR` if it’s outside the default Hub cache.

For eight concurrent requests, **`QWEN4_PROFILE=fp8-mtp-c8 PARALLEL=8 CONTEXT=147456 ./start.sh restart`** serves eight **147,456-token** windows with Qwen’s original FP8 expert weights and scales, checkpoint BF16 projections and BF16 KV. It uses Qwen’s own MTP head. The [eight-lane comparison](docs/qwen4-fp8.md#eight-request-serving-on-one-spark) uses SparkModelBench end-to-end throughput, which includes prefill and scheduling. `fp8-dflash2-c8` is the comparison profile with the external drafter and MXFP8 dense projections.

The [local eight-lane MTP run](docs/qwen4-fp8.md#complete-sparkmodelbench-run) generated **213.91 aggregate tok/s at C8** (30.85 tok/s per stream during decode) and passed **24/24** long-context needles. It scored **71.9 SparkIndex** (lossless tier) using the December 6, 2026 reference values.

Nosia’s published DFlash2 results: [first submission](https://github.com/Enntity/sparkmodelbench/tree/b60c55c0bbbe296319e371b2cb5ebbf9f4f8b4eb/leaderboard/runs/qwen4-35b-a3b-nosia) · [second submission, all seven tests](https://github.com/Enntity/sparkmodelbench/tree/b60c55c0bbbe296319e371b2cb5ebbf9f4f8b4eb/leaderboard/runs/qwen4-35b-a3b-nosia-v2).

Select a profile when restarting, for example `QWEN4_PROFILE=dflash2-1m ./start.sh restart`. To keep that choice for future starts, set `QWEN4_PROFILE` in `.env`.

### Performance

These are median **generated tokens per second** on one GB10, with one active request, greedy decoding, thinking enabled, and 256 generated tokens per prompt. The [default-profile run](docs/qwen4-fp8.md#reproducing-single-stream-decode) used three requests per prompt; the [NVFP4 comparison](docs/qwen4-fp8.md#dflash2-on-the-same-nvfp4-target) used seven. The accuracy column covers all 1,172 ARC-Challenge test questions.

| Profile | Sky explanation (tok/s) | Python quicksort (tok/s) | ARC-Challenge accuracy |
| --- | ---: | ---: | ---: |
| `fast-1m` | 84.7 | 81.8 | 90.61% |
| `nvfp4-1m` | 117.50 | 129.04 | 87.29% |
| `dflash2-1m` | 131.18 | 149.98 | 87.29% |

DFlash2 was faster on these two prompts; tuned MTP was faster on the held-out French prompt. For concurrent workloads, the [default-profile measurements](docs/qwen4-fp8.md#local-gb10-measurements-1048576-context-two-lanes) recorded **162.4 generated tok/s total** across two prose requests. Prefill on a fresh ~63k-token prompt reached **4,767 input tok/s**.

#### Sampled decode by stream count

These Qwen4-35B-A3B-FP8 runs used temperature `0.7`, thinking enabled, and `top_k=20`. The serving profile was not reported. TTFT is time to first token.

| Workload | Concurrent streams | Aggregate decode (tok/s) | Per-stream decode (tok/s) | TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| Code | 1 | 122.8 | 122.8 | 80 |
| Code | 2 | 171.1 | 98.7 | 97 |
| Structured | 1 | 248.1 | 248.1 | 39 |
| Structured | 2 | 397.5 | 206.8 | 102 |
| Prose | 1 | 96.2 | 96.2 | 41 |
| Prose | 2 | 166.3 | 86.2 | 108 |

#### Prefill by prompt size

| Prompt size | Input tokens | Prefill (input tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| 4k | 4,146 | 4,865.8 | 933 ms |
| 8k | 8,240 | 5,020.0 | 1.72 s |
| 16k | 16,434 | 4,920.6 | 3.42 s |

## Configuration and operation

Set `KEY=value` in `.env` next to `start.sh`, or export settings in the shell (the shell wins). Run `./start.sh restart` to apply changes. Follow the server with `docker logs -f qwen4-35b-a3b-tf` and stop it with `./stop.sh`.

| Setting | Default | Effect |
| --- | --- | --- |
| `HOST` / `PORT` | `0.0.0.0` / `8888` | Listen on all interfaces. Set `HOST=127.0.0.1` for clients on the Spark only. |
| `CONTEXT` | `1048576` (`147456` on `-c8`) | Maximum prompt plus output tokens per request. |
| `PARALLEL` | `2` (`8` on `-c8`) | Number of simultaneous requests. Use `auto` to let TensorFold choose after loading. |
| `KV_DTYPE` | `fp8` (`bf16` on `-c8`) | Precision of the attention cache; `bf16` needs more memory. |
| `DRAFTS` / `THINKING` | `1` / `1` | Enable speculative decoding and reasoning. Reasoning tokens count toward `max_tokens`. |
| `VISION` | `1` | Accept JPEG, PNG, or WebP data URLs in `image_url` parts. `VISION_URLS=1` also permits public HTTPS URLs. |
| `VIDEO` | `0` | `VIDEO=1 ./start.sh restart` enables video input with `--vision-video-tokens`. Requires vision. |
| `PDF` | `0` | `PDF=1 ./start.sh restart` enables `--vision-pdf`. PDFium renders pages against the request’s image budget. Requires vision. |

The image build compiles `libtfvideo.so` against pinned FFmpeg; enabling video adds `/opt/tensorfold/libexec/tfvideo` to the library search path. **Not measured on a Spark yet:** end-to-end video throughput for this checkpoint. A PDF request with PDF disabled returns `PDF inputs are off on this server`.

## Verify the setup

```bash
python3 tools/test_qwen4_recipe.py            # Offline recipe checks; no GPU or Docker needed
BUILD_JOBS=3 scripts/prepare.sh --image-only  # Build or check the image without a checkpoint
scripts/prepare.sh --verify-weights           # Verify SHA-256 for all 33 shards in the serving mount
DRY_RUN=1 ./start.sh                          # Preview the launch command and memory budget
```

Against a running server, `python3 tools/visioncheck.py` checks image input and `python3 tools/exact.py --prompts 2 --pad 1024` compares serial, non-drafted, and concurrent replies. On an **idle** server using the selected OpenCode profile:

```bash
python3 tools/raw_replay.py                                         # cold/replay IDs and cache_salt isolation
python3 tools/context_boundary.py --context 524288 --fill-streams 4  # fill all four windows together
```

For two 1M lanes, use `--context 1048576 --fill-streams 2` instead. All three `-1m` profiles passed the two-window check on a GB10: each concurrent request retrieved its own passphrase from 1,048,544 uncached input tokens and generated 32 more.

For build details and benchmark commands, see the [operator guide](docs/qwen4-fp8.md); for all defaults, see [`scripts/config.sh`](scripts/config.sh). Optional [image hardening](scripts/harden.sh) removes unused packages under a separate `-hardened-` tag. The image does not get smaller because the base layers retain the files. No scanner runs in this step; `APT_UPGRADE` and `PIP_UPGRADE` are opt-in.

## Credits and licenses

Changes in this fork are © 2026 Nosia-ai. The fork builds on the [original single-Spark recipe by MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold), [TensorFold by Ash Hart and contributors](https://github.com/ashhart/TensorFold), and the [Qwen4 port by John Rowley and contributors](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/tree/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e).

The recipe scripts are [MIT-licensed](LICENSE). The separately supplied [Qwen weights are Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/LICENSE). See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for patch authorship and third-party terms.

[Changelog](CHANGELOG.md) · [Report a recipe issue](https://github.com/nosia-ai/Qwen4-35B-A3B-DGX-Spark/issues)
