# Qwen4-35B-A3B-FP8 on NVIDIA DGX Spark

This [Nosia AI](https://github.com/nosia-ai) recipe serves [Qwen’s official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on a single DGX Spark using [TensorFold](https://github.com/ashhart/TensorFold). The OpenAI-compatible chat API listens on port `8888`. By default, two requests can run at once, each with its own **1,048,576-token context window** (prompt and reply combined).

## Quick start

On the Spark (GB10, 128 GB unified memory), you’ll need Git, Python 3, curl, and Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Allow about 56 GiB of disk for the checkpoint and another 40 GiB free under Docker’s data root for the image build.

```bash
git clone https://github.com/nosia-ai/Qwen4-35B-A3B-DGX-Spark.git
cd Qwen4-35B-A3B-DGX-Spark
```

**Get the weights.** Download the pinned revision once with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --local-dir "$HOME/models/hf/Qwen/Qwen4-35B-A3B-FP8"
```

Already have this revision? The launcher checks the directory above, then `~/models/hf/Qwen4-35B-A3B-FP8`. For any other location, set `MODEL_DIR` to the absolute path of the download or Hub snapshot. The launcher mounts the weights read-only; it never downloads or copies them.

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

For two concurrent coding sessions, use **`dflash2-1m`**. This lossy profile reuses the official FP8 checkpoint and requires the [pinned DFlash2 drafter](docs/qwen4-fp8.md#dflash2-on-the-same-nvfp4-target). Set `QWEN4_PROFILE=dflash2-1m` in `.env` next to `start.sh`, then run `./start.sh restart`.

Run `opencode` in two terminals in this checkout. The [OpenCode V2 project config](opencode.json) selects `tensorfold/Qwen4-35B-A3B-FP8` at `http://127.0.0.1:8888/v1`. It enables tools, streams reasoning separately, and allows up to 32,768 output tokens within each session’s 1,048,576-token window. In another project, merge the `providers.tensorfold` entry into its `opencode.json` and select the model with `/models`.

| One Spark, two active requests | `dflash2-1m` | Higher-fidelity MTP control (BF16 KV) |
| --- | ---: | ---: |
| Short RigMark prompts, aggregate generated tok/s | 202.9 | 102.5 |
| Same short prompts, per-stream decode tok/s | 111.6 | 54.2 |
| Uncached coding prompts, aggregate generated tok/s | 155.6 | 97.3 |
| Four judged repairs, two at a time (14/14 checks on both profiles) | 89.8 s | 127.9 s |
| Two full-window retrievals, 1,048,544 uncached input + 32 generated tokens each | 759.4 s | 1,347.4 s |

The short RigMark replies used all 256 tokens for reasoning. In the separate OpenCode test, both sessions read a file, edited it and ran `./check`; both printed `Public tests passed`. See the [generated code, tool-call results and prompt-logprob checks](docs/qwen4-fp8.md#two-concurrent-coding-sessions).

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

For eight concurrent requests, **`QWEN4_PROFILE=fp8-mtp-c8 ./start.sh restart`** serves eight **147,456-token** windows with Qwen’s original FP8 expert weights and scales, checkpoint BF16 projections and BF16 KV. It uses Qwen’s own MTP head. The [eight-lane comparison](docs/qwen4-fp8.md#eight-request-serving-on-one-spark) uses SparkModelBench end-to-end throughput, which includes prefill and scheduling. `fp8-dflash2-c8` is the comparison profile with the external drafter and MXFP8 dense projections.

The [complete local run](docs/qwen4-fp8.md#complete-sparkmodelbench-run) scored **71.9 SparkIndex** at the board’s **lossless** tier. It generated **213.91 aggregate tok/s at C8** (30.85 tok/s per stream during decode), passed all 24 long-context needles and earned full distribution-fidelity credit. That is **15.9% higher C8** than [published Nosia](https://enntity.github.io/sparkmodelbench/?model=Qwen4-35B-A3B), but **8.3 points lower overall**. The calibrated leader scored **92.7** and **431.44 C8**.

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
| Code | 1 | 122.7 | 122.7 | 80 |
| Code | 2 | 186.7 | 116.4 | 80 |
| Structured | 1 | 251.5 | 251.5 | 38 |
| Structured | 2 | 365.1 | 189.5 | 102 |
| Prose | 1 | 103.0 | 103.0 | 38 |
| Prose | 2 | 160.9 | 84.2 | 111 |

#### Prefill by prompt size

| Prompt size | Input tokens | Prefill (input tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| 4k | 4,144 | 4,793.5 | 945 ms |
| 8k | 8,243 | 4,972.9 | 1.74 s |
| 16k | 16,435 | 4,890.5 | 3.44 s |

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

Against a running server, `python3 tools/visioncheck.py` checks image input and `python3 tools/exact.py --prompts 2 --pad 1024` compares serial, non-drafted, and concurrent replies. To check the context limit, run this on an **idle** server:

```bash
python3 tools/context_boundary.py --context 1048576 --fill-streams 2
```

All three `-1m` profiles passed this check on a GB10: each concurrent request retrieved its own passphrase from 1,048,544 uncached input tokens and generated 32 more.

For build details and benchmark commands, see the [operator guide](docs/qwen4-fp8.md); for all defaults, see [`scripts/config.sh`](scripts/config.sh). Optional [image hardening](scripts/harden.sh) removes unused packages under a separate `-hardened-` tag. The image does not get smaller because the base layers retain the files. No scanner runs in this step; `APT_UPGRADE` and `PIP_UPGRADE` are opt-in.

## Credits and licenses

Changes in this fork are © 2026 Nosia-ai. The fork builds on the [original single-Spark recipe by MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold), [TensorFold by Ash Hart and contributors](https://github.com/ashhart/TensorFold), and the [Qwen4 port by John Rowley and contributors](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/tree/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e).

The recipe scripts are [MIT-licensed](LICENSE). The separately supplied [Qwen weights are Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/LICENSE). See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for patch authorship and third-party terms.

[Changelog](CHANGELOG.md) · [Report a recipe issue](https://github.com/nosia-ai/Qwen4-35B-A3B-DGX-Spark/issues)
