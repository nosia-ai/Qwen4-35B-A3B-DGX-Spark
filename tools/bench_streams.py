#!/usr/bin/env python3
"""Decode (prose and code, one or two concurrent streams by default) and prefill (4k..128k) speeds against a server, using tools/bench.py for the request, the prose generator and the stats names.

usage: bench_streams.py URL [--decode-only] [--prefill-only] [--streams 1,2] [--sizes 5000,10000,...] (about 0.8 prompt tokens per size unit) [--tokens 256]
Decode: total tok/s = sum of the server's per-stream decode speeds, greedy, median of --reps runs.
--isolated: single-stream decode only; checks TensorFold's admission counter, actual output tokens and client wall time.
Prefill: fresh prose each run (nothing resumed from the prompt cache but the chat template's opening, a few dozen tokens every prompt shares and
the row shows as "cached"), prompt tokens the server prefilled (prompt minus cached) / its prefill seconds.
"""
import argparse
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench as B  # noqa: E402
import client  # noqa: E402

PROSE = "Explain why the sky is blue in a few paragraphs."
CODE = "Write a Python quicksort with docstring and tests."


def decode(prompt, streams, tokens):
    if streams == 1:
        out = [B.run(prompt, tokens, 0)]
    else:
        with ThreadPoolExecutor(max_workers=streams) as pool:
            requests = [pool.submit(B.run, prompt, tokens, 0) for _ in range(streams)]
            out = [request.result() for request in requests]
    per = [r["decode_tps"] or (r["completion_tokens"] / r["decode_s"] if r["decode_s"] else 0) for r in out]
    return sum(per), statistics.mean(per), statistics.median(r["ttft"] for r in out), sum(r["completion_tokens"] for r in out)


def idle_load():
    try:
        load = client.get_json("/v1/load", base_url=B.API_URL)
    except client.ApiError as exc:
        sys.exit(str(exc))
    if not load.get("instance") or not isinstance(load.get("requests_started"), int) or not load.get("lanes"):
        sys.exit("--isolated needs TensorFold's instance, lane count and admission counter from /v1/load")
    if load.get("running") != 0 or load.get("waiting") != 0:
        sys.exit("--isolated needs an idle server: another request is running or waiting")
    return load


def isolated_decode(name, prompt, tokens, reps):
    before = idle_load()
    B.run(prompt, 16, 0)  # Count the warm-up in admissions, but exclude it from the timed requests.
    decode_rates, wall_rates, reasoning = [], [], []
    for _ in range(reps):
        start = time.monotonic()
        reply = B.run(prompt, tokens, 0)
        elapsed = time.monotonic() - start
        generated = reply["completion_tokens"]
        if generated != tokens:
            sys.exit(f"{name}: generated {generated} tokens; this comparison requires {tokens}")
        rate = reply["decode_tps"]
        if not rate and reply["decode_s"]:
            rate = generated / reply["decode_s"]
        if not rate or rate <= 0:
            sys.exit(f"{name}: missing server decode timing")
        decode_rates.append(rate)
        wall_rates.append(generated / elapsed)
        if reply["reasoning_tokens"] is not None:
            reasoning.append(reply["reasoning_tokens"])
    after = idle_load()
    if before["instance"] != after["instance"] or after["requests_started"] - before["requests_started"] != reps + 1:
        sys.exit(f"{name}: the server restarted or admitted other requests during the benchmark")
    details = f" ({sum(reasoning)}/{reps * tokens} reasoning)" if len(reasoning) == reps else ""
    print(f"decode {name:5s} 1 stream: {statistics.median(decode_rates):.2f} tok/s decode, "
          f"{statistics.median(wall_rates):.2f} tok/s end-to-end, {tokens} tok/request{details}, "
          f"median of {reps} isolated requests, {before['lanes']} lanes", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--decode-only", action="store_true")
    p.add_argument("--prefill-only", action="store_true")
    p.add_argument("--isolated", action="store_true", help="only single-stream decode, with admission and token-count checks")
    p.add_argument("--streams", help="concurrent streams per run (default: 1,2; --isolated: 1)")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--sizes", default="5000,10000,20000,40000,80000,160000")
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    if a.tokens < 1 or a.reps < 1:
        p.error("--tokens and --reps must be positive")
    if a.isolated and (a.prefill_only or a.streams not in (None, "1")):
        p.error("--isolated measures only decode on one stream")
    B.API_URL = client.base_url(a.url)
    B.URL = B.API_URL + "/v1/chat/completions"
    if not a.prefill_only:
        for name, prompt in (("prose", PROSE), ("code", CODE)):
            if a.isolated:
                isolated_decode(name, prompt, a.tokens, a.reps)
                continue
            decode(prompt, 1, 16)    # warm up
            for s in map(int, (a.streams or "1,2").split(",")):
                rs = [decode(prompt, s, a.tokens) for _ in range(a.reps)]
                total = statistics.median(r[0] for r in rs)
                each = statistics.median(r[1] for r in rs)
                wall = statistics.median(r[2] for r in rs)*1000
                print(f"decode {name:5s} {s} stream{'s' if s > 1 else ' '}: {total:6.1f} tok/s total, {each:5.1f} per stream,"
                      f" TTFT {wall:5.0f} ms, {rs[0][3]} tok (median of {a.reps})", flush=True)
    if not (a.decode_only or a.isolated):
        seed = int(time.time())
        for n in map(int, a.sizes.split(",")):
          rr=[]
          for k in range(a.reps):
            r = B.run(B.prose(n, seed + n + k*7919) + "\n\nSummarize the text above in one sentence.", 16)
            rr.append(r)
          B.check_fresh(rr)
          if 1:
            r=sorted(rr,key=lambda x:x["prefill_s"])[len(rr)//2]
            print(f"prefill {r['prompt_tokens']:>7,} tok: {r['prefill_s']:7.2f} s  {B.prefilled(r) / r['prefill_s']:6.0f} tok/s"
                  f"  TTFT {r['ttft']:6.2f} s  ({r['cached']} cached)", flush=True)


if __name__ == "__main__":
    main()
