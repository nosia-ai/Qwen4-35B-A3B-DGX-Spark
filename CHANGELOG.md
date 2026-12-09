# Changelog

Newest first. This recipe serves Qwen4 on one DGX Spark.

## Unreleased

**2026-12-09: Nosia v4 is the default launch.** With the local v4 image, Qwen checkpoint and RadixArk drafter installed, plain `./start.sh` serves four 524,288-token windows on `8888` without a `.env`. An empty `NOSIA_V4_IMAGE=` selects v3. V4 changes the DFlash2 proposal head to Marlin (65,536 IDs); it retains v3’s target prefill and full-vocabulary verification. The complete local SparkModelBench run scored **85.5/100** against **85.2** for published v3 on the December 9 references, with **11/12** quality tasks and **24/24** long-context needles. [Benchmark card](docs/benchmarks/nosia-v4/CARD.md) · [Launch and verify](README.md#quick-start) · [Return to v3 or the 2 × 1M fallback](docs/qwen4-fp8.md#return-to-v3-or-two-1m-windows).

**2026-12-07: Faster cold prefill and first replay for OpenCode.** With four 524,288-token DFlash2 lanes and FP8 KV, FP4 routed activations reached **5,053 input tok/s** on a cold 32K prompt; short C8 aggregate fell from **244–247 to 233 generated tok/s**. The first exact replay reused 32,767 tokens and returned its first token in **64 ms**. Both the four-window configuration and the two-window 1M fallback passed simultaneous uncached retrievals. [Results and reproduction](docs/qwen4-fp8.md#cold-prefill-on-four-lanes).

**2026-12-05: Qwen4 only, on port 8888.** The then-default `fast-1m` profile served the local official `Qwen/Qwen4-35B-A3B-FP8` download with two native 1,048,576-token windows. Its image is `tensorfold-qwen4-a3b:v1.2.7-93a2e93`, built with the base patches and Qwen4 patches 0014–0017. See the [recipe and GB10 measurements](docs/qwen4-fp8.md).

**Optional single-stream speed profile.** `QWEN4_PROFILE=nvfp4-1m` requantizes the main routed experts and attention projections at load (0018). On that same NVFP4 target, a 32k MTP proposal list (0019) and a small-row attention output kernel (0020) improved single-request decode by **2.3% on prose and 5.5% on quicksort** between control restarts of the packaged image. Both 256-token replies were unchanged. The precision change from `fast-1m` to NVFP4 costs 39 of 1,172 ARC-Challenge answers. [Measurements and reproduction commands](docs/qwen4-fp8.md#faster-decode-with-the-same-nvfp4-target).

**DFlash2 on the official checkpoint.** `QWEN4_PROFILE=dflash2-1m` uses a pinned local drafter with the same NVFP4 target (0021). At neighboring packaged restarts, single-request decode went **117.50 → 131.18 tok/s** on prose and **129.04 → 149.98** on quicksort, with identical 256-token outputs. Two concurrent 1M-token retrievals and all 1,172 NVFP4 ARC decisions passed. [Setup, end-to-end timings and workload differences](docs/qwen4-fp8.md#dflash2-on-the-same-nvfp4-target).

For releases before the Qwen4 port, see the [upstream changelog](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/4238157bcddc62d38cdab876be2eea94c8cca8aa/CHANGELOG.md).
