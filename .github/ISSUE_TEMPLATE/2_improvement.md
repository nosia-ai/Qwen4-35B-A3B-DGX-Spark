---
name: Improvement
about: Something in this kit already works, but could be faster, safer, clearer or better defaulted.
title: ""
labels: "enhancement"
assignees: ""
---

<!-- Thanks for helping improve Nosia's Qwen4 recipe. Current serving profiles and
     measurements are in https://github.com/nosia-ai/nosia-qwen4-spark/blob/main/docs/qwen4-fp8.md

     If you want to propose an improvement to something that already exists, fill
     out the template below. For something that does not exist at all, please use
     the Feature request template instead.
-->

## What could be better

<!--
     Describe the current behavior and why it is not ideal. Examples that fit this
     repo:
       * a default in scripts/config.sh that is wrong for most people
       * a memory setting that is too conservative or does not fit
       * a patch that no longer applies to a newer TensorFold release
       * startup time (the first build compiles the kernels)
       * a benchmark in tools/ that measures the wrong thing
-->

## Proposed change

<!--
     What should it do instead? If this touches TensorFold's code, it belongs in a
     patch under patches/ (a unified diff applied to the pinned source with
     git apply by scripts/prepare.sh).
-->

## Measured impact

<!--
     This kit lives or dies on measured numbers, so please include them where you
     can. See docs/qwen4-fp8.md for results in this shape:

       * prefill tok/s and TTFT, and decode tok/s for one or two concurrent requests
         measured with tools/bench_streams.py
       * the startup estimate from `docker logs qwen4-35b-a3b-tf 2>&1 | grep "streams at once"`
       * needle retrieval (tools/needle.py) PASS/FAIL

     Before/after pairs are much more useful than a single number, and please say
     which configuration each number came from (PARALLEL, CONTEXT, KV_DTYPE) - they
     move a lot between settings.

     If you are comparing two configurations, please use the same sample count for
     both, and alternate restarts: boot-to-boot noise on a Spark is a few percent.
-->

## Risk

<!--
     Does this change memory use or output? A setting that raises memory can make the
     server refuse to start at 2 × 1,048,576 tokens. Report any change to output or admission.
-->
