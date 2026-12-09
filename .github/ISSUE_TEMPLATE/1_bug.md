---
name: Bug report
about: The model kit is not behaving as expected, is producing an error, or the numbers do not match the README.
title: ""
labels: "bug"
assignees: ""
---

<!-- Thanks for trying Nosia's Qwen4 recipe. For setup help, start here:
     https://github.com/nosia-ai/nosia-qwen4-spark#quick-start
     If your Spark behaves differently from the guide, tell us how below.
-->

---

## Environment

<!-- Fill in what applies to your setup. docs/serving.md lists the profile settings
     and defaults; docs/qwen4-fp8.md records the measurements for each profile. -->

- Hardware: <!-- e.g. 1x DGX Spark (GB10, 128 GB unified memory) -->
- Memory available before launch: <!-- `free -g`; other GPU workloads running? -->
- Image ID: <!-- `docker inspect --format '{{.Image}}' qwen4-35b-a3b-tf` -->
- TensorFold version: <!-- `docker exec qwen4-35b-a3b-tf tensorfold-native --version` -->
- `start.sh` invocation: <!-- e.g. `./start.sh`, or `PARALLEL=2 ./start.sh --context 131072` -->
- Profile and changed settings: <!-- QWEN4_PROFILE, PARALLEL, CONTEXT, KV_DTYPE, TF_FLASHNEXT_DENSE_MXFP8, TF_FLASHNEXT_CHUNK_SOLO, DRAFTS -->
- Startup lines: <!-- `docker logs qwen4-35b-a3b-tf 2>&1 | grep -E "streams at once|serving"` -->

---

## Steps to Reproduce

<!-- Please include full steps so that we can reproduce the problem. -->

1. Run `./start.sh` <!-- describe any overrides and what it printed up to the failure -->
2. ... <!-- describe steps to demonstrate the bug -->
3. ... <!-- for example "a tool call with an array parameter returns a string" -->

**Expected results:** <!-- what did you expect to happen? -->

**Actual results:** <!-- what did you actually see happen? -->

---

### Additional context

Add any other context here: a minimal request that reproduces bad output, JSON
responses, `docker inspect` output, and so on.

<details>
<summary>Minimal reproduction sample</summary>

<!--
      If the bug is about model output or API behavior, attach a minimal reproducible
      request below between the lines with the backticks.

      NOTE: the model thinks before it answers, in "reasoning_content" rather than
      "content". Budget enough max_tokens (~1,000 for anything non-trivial): with a
      small budget the reply is often still in its reasoning and "content" comes back
      empty on a perfectly healthy server. That is not a bug.

      To tell a patch bug from model behavior, send the same request with
      "draft": false (TensorFold's serial reference) and a fixed "seed": drafted and
      serial replies must be identical.
-->

```bash
curl -s http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "..."}],
    "max_tokens": 1000
  }'
```

</details>

<details>
  <summary>Logs</summary>

<!--
      Paste the log output below between the backticks, and mention whether it came
      from `start.sh`, `scripts/prepare.sh`, `docker logs qwen4-35b-a3b-tf`, or a client.

      Common culprits worth checking before filing:
        * "startup memory budget cannot fit" -> another GPU workload is using memory, or
          PARALLEL x CONTEXT x KV_DTYPE does not fit (docs/serving.md, "Configuration and operation").
        * start.sh warns "only N GiB memory available" (v4 budgets ~94 GiB) -> stop other GPU
          containers first, or lower PARALLEL / CONTEXT.
        * `start.sh` refuses port 8888 -> something else listens there; set PORT.
        * prepare.sh fails applying a patch -> check TF_REF; the patches target v1.2.7.
        * Missing tokenizer or shards -> verify the existing download with
          `scripts/prepare.sh --verify-weights`.
-->

```

```

</details>
