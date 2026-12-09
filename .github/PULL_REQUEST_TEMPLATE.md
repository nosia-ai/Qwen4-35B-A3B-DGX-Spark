## Description and Motivation

<!--

    Please write a description of what this PR is changing, removing or adding, and why.
    Consider including before/after comparisons.

    For this kit, a good description usually covers:
      * which setting in scripts/config.sh, script behavior or patch changes
      * whether the change affects measured numbers (prefill/decode throughput, TTFT,
        concurrency, the startup memory estimate) and in which direction
      * for a patch: why the output stays byte-identical

-->

## Related Issues

<!--

    Add the issue numbers related to this PR.
    Indicate which of these issues are resolved or fixed by this PR, like #XXXX, where XXXX is the issue number.

-->

---

## Testing

<!--

    Tell us how you verified this change. For this kit that usually means:

      * `bash -n start.sh stop.sh scripts/*.sh` (syntax check)
      * `python3 -m py_compile tools/*.py`
      * `shellcheck start.sh stop.sh scripts/*.sh` if available
      * `scripts/prepare.sh` (a patch change rebuilds the image; every patch must apply
         with `git apply` against the pinned TensorFold source)
      * an actual launch, plus
         `docker logs qwen4-35b-a3b-tf 2>&1 | grep -E "streams at once|serving"`
      * `tools/bench.py`, `tools/needle.py`, `tools/toolcheck.py` against the running server
      * if behavior changed, the measured numbers with the new settings, stating
        which configuration they came from (see docs/qwen4-fp8.md)

    If you changed a patch, confirm replies are byte-identical to before: the same
    prompt with a fixed "seed" (and temperature 0), or "draft": false for TensorFold's
    serial reference.

-->

---

## Checklist:

<!--

    Thanks for improving Nosia's Qwen4 recipe for DGX Spark!

    Before you file this pull request, please follow the items on this checklist and
    put an x in each of the boxes, like this: [x].

-->

- [ ] I have read the README and `scripts/config.sh` and kept my changes consistent with them.
- [ ] My pull request has a sound title and description (not something vague like `Update README.md`).
- [ ] My change is reproducible and verified (script syntax check, `scripts/prepare.sh`, a launch, or a re-measurement).
- [ ] A patch change keeps every reply byte-identical, and I said how I checked it.
- [ ] I updated the relevant guide in `docs/`, the README or `scripts/config.sh` if a setting, default or measured number changed.
- [ ] If my change affects memory, I checked the startup estimate for the default 4 × 524,288 tokens with FP8 KV and the 2 × 1,048,576 fallback.
- [ ] Defaults in `scripts/config.sh` still work out of the box; a new setting has a sane fallback like the existing ones.
