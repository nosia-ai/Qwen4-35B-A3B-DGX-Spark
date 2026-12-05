# Qwen4-35B-A3B-FP8 on one DGX Spark with TensorFold

[![Sponsor Mia’s AI Lab](https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/MiaAI-Lab)
[![Follow Mia on X](https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/MiaAI_lab)

Serve [Qwen’s official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) from its existing local directory on a GB10. `./start.sh` exposes one OpenAI-compatible model, `Qwen4-35B-A3B-FP8`, on **port 8888**. The default is **two simultaneous requests, each with a native 1,048,576-token window** (prompt plus output).

## Quick start

You need Docker with the NVIDIA Container Toolkit, Python 3, and the complete checkpoint at revision `4d35041fcd017a5608bd83bb65388757919d029c`. The launcher looks in `~/models/hf/Qwen/Qwen4-35B-A3B-FP8`, then `~/models/hf/Qwen4-35B-A3B-FP8`. For another location, set `MODEL_DIR` to the download or Hub snapshot directory.

```bash
./start.sh                               # prepare if needed, start, send a chat request
curl -s http://127.0.0.1:8888/v1/models  # Qwen4-35B-A3B-FP8, max_model_len: 1048576
curl -s http://127.0.0.1:8888/health     # max_batch_size: 2
```

Use `http://<spark-address>:8888/v1` as the base URL in an OpenAI client. For a short answer without thinking:

```bash
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Reply with OK."}],"chat_template_kwargs":{"enable_thinking":false},"temperature":0,"max_tokens":32}'
```

`./start.sh restart` applies configuration changes. `./stop.sh` stops Qwen4; `docker logs -f qwen4-35b-a3b-tf` follows its logs.

## Build and weights

The recipe builds `tensorfold-qwen4-a3b:v1.2.7-93a2e93` from [TensorFold v1.2.7](https://github.com/ashhart/TensorFold/releases/tag/v1.2.7) with the base patches in `patches/` and the [Qwen4 CUDA port](patches/qwen4/). It mounts the checkpoint read-only and uses Qwen’s compatible tokenizer and chat template. Preparation and startup do not download or copy weights.

```bash
BUILD_JOBS=3 scripts/prepare.sh --image-only  # build or check the image without loading the model
scripts/prepare.sh --verify-weights           # verify all 33 shard SHA-256 digests in the serving mount
DRY_RUN=1 ./start.sh                          # inspect the launch command and memory budget
```

The [Qwen4 operator guide](docs/qwen4-fp8.md) covers the directory layouts, pinned dependencies, and why this image is built for the official block-FP8 experts.

## Performance and memory

For the fastest measured single-stream decode on the original prompts, use `QWEN4_PROFILE=dflash2-1m ./start.sh restart` with the [local DFlash2 drafter](docs/qwen4-fp8.md#dflash2-on-the-same-nvfp4-target). The packaged profile delivered **131.18 generated tok/s on prose and 149.98 on quicksort** (**129.28 / 147.28 end-to-end**). The preceding tuned MTP restart gave 117.50 and 129.04 tok/s: **+11.6% and +16.2%** for DFlash2. Each median covers seven isolated requests of 256 tokens, thinking on. Both replies kept exactly the same token IDs.

`QWEN4_PROFILE=nvfp4-1m ./start.sh restart` uses [tuned MTP](docs/qwen4-fp8.md#faster-decode-with-the-same-nvfp4-target) without separate drafter weights. It was faster on the held-out French prompt. Both speed profiles requantize the official checkpoint in memory; they gave identical scores on all 1,172 ARC-Challenge questions (**87.29%** correct, versus **90.61%** on the default `fast-1m`).

On one GB10 the default settings delivered **122.0 generated tokens/s on one active request** for sparkDash's `binary_search` task (400 tokens, greedy, thinking off, median of five). That was **120.8 tokens/s end-to-end**. A complete quicksort reply with docstring and tests reached **101.0 tokens/s** (2,091 generated to EOS, thinking off, median of three). On the recipe's 256-token prompts with thinking on, the same server measured 84.7 tokens/s for prose and 81.8 for code. [Single-stream results and reproduction commands](docs/qwen4-fp8.md#reproducing-single-stream-decode).

The [two-stream and prefill benchmarks](docs/qwen4-fp8.md#local-gb10-measurements-1048576-context-two-lanes) measured **162.4 tokens/s aggregate** on two prose requests and **4,767 tokens/s** prefilling a fresh ~63k-token prompt.

All three serving profiles passed the two-window test: two concurrent requests each consumed 1,048,544 fresh input tokens, retrieved their own passphrase, and generated 32 tokens. The launcher estimates **92 GiB available before loading** for two streams with vision, or **77 GiB** for one (`PARALLEL=1`).

## Configuration

Set variables in the environment or in `.env` next to `start.sh` (`KEY=value`; the environment wins). See [`scripts/config.sh`](scripts/config.sh) for all settings.

| Setting | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8888` | API port; `HOST` defaults to `0.0.0.0`. |
| `CONTEXT` | `1048576` | Maximum prompt plus reply per request. |
| `PARALLEL` | `2` | Fixed stream count; `auto` lets TensorFold choose after loading. |
| `KV_DTYPE` | `fp8` | KV cache precision. `bf16` needs more memory. |
| `QWEN4_PROFILE` | `fast-1m` | `fast-1m` keeps block-FP8 routed experts. `nvfp4-1m` and `dflash2-1m` requantize the same local weights in memory and use MTP or DFlash2, respectively. All three keep two full windows. |
| `DFLASH2_DIR` | Pinned drafter in the Hub cache | For `dflash2-1m`, directory containing the [drafter config and weights](docs/qwen4-fp8.md#dflash2-on-the-same-nvfp4-target). |
| `TF_FLASHNEXT_DENSE_MXFP8` | `1` | Requantize dense projections in memory; keep the BF16 output head. On `nvfp4-1m`, `TF_FLASHNEXT_NVFP4_ATTENTION` separately selects the attention projections. |
| `DRAFTS` | `1` | Enable the profile’s draft source. A request can send `"draft": false`. |
| `THINKING` | `1` | Reasoning and answer both count against `max_tokens`; a request can disable thinking. |
| `VISION` | `1` | Accept image input. `0` serves text only. |
| `VIDEO` | `0` | Enable video input; requires vision. |
| `PDF` | `0` | Render PDF document parts; requires vision. |

`TF_FLASHNEXT_*` is the kernel-setting prefix used by TensorFold’s Qwen4 port. The default uses tensor-core QSA scoring and chunked DeltaNet prefill, with 8,192 rows per pass when no other request is decoding, 3,072 otherwise.

## Images, video and PDF

- **Images:** send an OpenAI `image_url` part with a JPEG, PNG or WebP data URL. `VISION_URLS=1` also allows public HTTPS URLs. `python3 tools/visioncheck.py` exercises the image path.
- **Video:** `VIDEO=1 ./start.sh restart` adds `--vision-video-tokens` and exposes `libtfvideo.so` from `/opt/tensorfold/libexec/tfvideo`. The image compiles the library against pinned FFmpeg. **Not measured on a Spark yet:** end-to-end video throughput for this checkpoint.
- **PDF:** `PDF=1 ./start.sh restart` adds `--vision-pdf`. The server uses PDFium to render pages and charges them against the image budget. With PDF off it returns `PDF inputs are off on this server`.

## Verification

```bash
python3 tools/test_qwen4_recipe.py                                # offline launcher and checkpoint tests
python3 tools/exact.py --prompts 2 --pad 1024                     # serial, drafts off, and concurrent replies
python3 tools/context_boundary.py --context 1048576               # admission at and beyond the limit
python3 tools/context_boundary.py --context 1048576 --fill-streams 2  # two full requests; use an idle server
```

The clients default to `http://127.0.0.1:8888`. Set `API_URL` for another host or `PORT` for another local port.

## Optional image hardening

[`scripts/harden.sh`](scripts/harden.sh) builds a separate `-hardened-` tag and checks the binary and runtime libraries. `APT_UPGRADE` and `PIP_UPGRADE` are opt-in. The image does not get smaller because the base layers still contain the original files. No scanner runs as part of this step.

## Credits and licenses

Recipe by [Mia’s AI Lab](https://github.com/MiaAI-Lab); native engine by [Ash Hart and the TensorFold contributors](https://github.com/ashhart/TensorFold); [Qwen4 port by John Rowley and contributors](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/tree/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e). The scripts use the [MIT license](LICENSE); the separately supplied [Qwen4 weights are Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/LICENSE). See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for patch authorship and the engine, codec and NVIDIA container terms.
