# Serving Qwen4 on DGX Spark

The [quick start](../README.md#quick-start) launches Nosia v4 with four 524,288-token windows. Use this guide to connect a client, change settings or run a profile you can build from source.

## Connect a client

**OpenCode:** Run `opencode` in the recipe directory on the Spark. The [project config](../opencode.json) selects `tensorfold/Qwen4-35B-A3B-FP8` with tool calls, streamed reasoning and up to 32,768 output tokens within the context window. For another project, copy the `providers.tensorfold` entry and select **Nosia AI · TensorFold on DGX Spark** in `/models`.

**OpenAI-compatible chat:** Use `http://127.0.0.1:8888/v1` and model `Qwen4-35B-A3B-FP8`. From another machine, replace `127.0.0.1` with the Spark’s address. To make a first request:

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

Read `choices[0].message.content`. This example turns thinking off so the short token budget goes to the answer.

**Nosia:** In [Nosia’s environment](https://github.com/nosia-ai/nosia#configuration), use an address reachable from its containers:

```dotenv
AI_BASE_URL=http://<spark-address>:8888/v1
LLM_MODEL=Qwen4-35B-A3B-FP8
```

If Nosia sends embeddings through `AI_BASE_URL` too, use a gateway that routes chat to the Spark and embeddings to your embedding service.

## Configuration and operation

The launcher reads settings from the shell first, then `.env` next to `start.sh`, then [`scripts/config.sh`](../scripts/config.sh). Use `.env` for persistent changes. For an existing download, set `MODEL_DIR` to the checkpoint directory or Hub snapshot, and `DFLASH2_DIR` to the directory containing the pinned drafter’s `config.json` and `model.safetensors`. By default the launcher looks for the checkpoint in `~/models/hf/Qwen/Qwen4-35B-A3B-FP8`, then `~/models/hf/Qwen4-35B-A3B-FP8`, and for the drafter in the Hub cache. It mounts the weights read-only.

| Setting | Default | Effect |
| --- | --- | --- |
| `HOST` / `PORT` | `0.0.0.0` / `8888` | Listen on all interfaces. Set `HOST=127.0.0.1` for clients on the Spark only. |
| `QWEN4_PROFILE` | unset → Nosia v4 | Set a base profile to use its defaults. The earlier v4 `.env` with `dflash2-1m`, four lanes and the pinned image still works. |
| `NOSIA_V4_IMAGE` | [v4 image ID](qwen4-fp8.md#nosia-v4-image-and-verification) on a plain launch | An empty value selects the base DFlash2 image. An explicit `IMAGE` takes precedence. |
| `CONTEXT` / `PARALLEL` | `524288` / `4` | Tokens per request (prompt plus reply) and simultaneous requests. Explicit `-1m` profiles default to `1048576` / `2`; `-c8` profiles to `147456` / `8`. |
| `KV_DTYPE` | `fp8` (`bf16` on `-c8`) | Precision of the attention cache; `bf16` needs more memory. |
| `DRAFTS` / `THINKING` | `1` / `1` | Enable speculative decoding and reasoning. Reasoning tokens count toward `max_tokens`. |
| `VISION` | `1` | Accept JPEG, PNG or WebP data URLs in `image_url` parts. `VISION_URLS=1` also permits public HTTPS URLs. |
| `VIDEO` | `0` | `VIDEO=1 ./start.sh restart` enables video with `--vision-video-tokens`. Requires vision. |
| `PDF` | `0` | `PDF=1 ./start.sh restart` enables `--vision-pdf`. PDFium renders pages against the request’s image budget. Requires vision. |

The image build compiles `libtfvideo.so` against pinned FFmpeg; enabling video adds `/opt/tensorfold/libexec/tfvideo` to the library search path. **Not measured on a Spark yet:** end-to-end video throughput for this checkpoint. With PDF disabled, a PDF request returns `PDF inputs are off on this server`.

Follow the logs with `docker logs -f qwen4-35b-a3b-tf`. A plain `./start.sh` leaves a running server in place. To apply changes, pause new requests, wait for `running` and `waiting` to reach zero in `/v1/load`, then run `./start.sh restart`. Use `./stop.sh` to stop the service.

## Source-built profiles

If you don’t have access to the v4 image, you can still serve the same official Qwen checkpoint. Clone the repo and download the **Qwen weights** as shown in the [quick start](../README.md#quick-start). With the server stopped, run this from the checkout:

```bash
QWEN4_PROFILE=fast-1m PARALLEL=2 CONTEXT=1048576 ./start.sh
```

The launcher builds the base image if needed (allow 40 GiB free under Docker’s data root) and serves two 1,048,576-token windows. This profile needs neither the v4 archive nor a separate drafter. To keep this configuration across restarts, put the three settings from the command in `.env`, one per line.

| Base profile | Default windows | What it runs |
| --- | --- | --- |
| `fast-1m` | 2 × 1,048,576 | Block-FP8 routed experts, MXFP8 dense projections, BF16 output head and Qwen’s own multi-token prediction (MTP) head. |
| `nvfp4-1m` | 2 × 1,048,576 | Experts and attention projections converted to NVFP4 in memory, with tuned MTP. |
| `dflash2-1m` | 2 × 1,048,576 | Same NVFP4 target with the [pinned RadixArk drafter](qwen4-fp8.md#dflash2-on-the-same-nvfp4-target). |
| `fp8-mtp-c8` | 8 × 147,456 | Original FP8 expert weights and scales, checkpoint BF16 projections, BF16 KV and Qwen’s MTP head. |
| `fp8-dflash2-c8` | 8 × 147,456 | FP8 experts, MXFP8 dense projections, BF16 KV and the external drafter. |

For four lanes on v3 or two full windows with DFlash2, see the [rollback and restore commands](qwen4-fp8.md#return-to-v3-or-two-1m-windows). For building without starting, see [image preparation](qwen4-fp8.md#build-and-check-without-starting-a-server).

Optional [image hardening](../scripts/harden.sh) removes unused packages from source-built profiles under a separate `-hardened-` tag. The image does not get smaller because the base layers retain the files. No scanner runs in this step; `APT_UPGRADE` and `PIP_UPGRADE` are opt-in.

## Verify the setup

`DRY_RUN=1 ./start.sh` previews the image, arguments and memory budget. `python3 tools/test_qwen4_recipe.py` runs the offline recipe checks. To verify every downloaded Qwen shard, use the [checkpoint check](qwen4-fp8.md#build-and-check-without-starting-a-server).

On v4, `/health` should report `max_batch_size: 4` and `http://127.0.0.1:8888/v1/models` should list `max_model_len: 524288`. Check the [image ID and Marlin startup log](qwen4-fp8.md#nosia-v4-image-and-verification) to distinguish it from v3. To exercise the API on an idle server:

```bash
python3 tools/visioncheck.py                                        # image input
python3 tools/toolcheck.py                                          # typed calls and follow-up
python3 tools/exact.py --prompts 4 --pad 1024                        # serial, no-draft and concurrent token IDs
python3 tools/raw_replay.py                                         # cold/replay IDs and cache_salt isolation
python3 tools/context_boundary.py --context 524288 --fill-streams 4  # fill all four windows together
```

For two 1M lanes, use `--context 1048576 --fill-streams 2`. All three `-1m` base profiles passed this check: each concurrent request retrieved its own passphrase from 1,048,544 uncached input tokens and generated 32 more. The [v4 benchmark](qwen4-fp8.md#nosia-v4-benchmark) reports the separate results for the default configuration.
