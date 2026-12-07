#!/usr/bin/env python3
"""Check the advertised prompt/reply window; optionally fill it on multiple streams.

Usage: tools/context_boundary.py --context 1048576
API_URL / PORT / MODEL / API_KEY as in client.py. Uses a short, greedy, thinking-off
reply with natural EOS. Tests whole and streamed replies, with drafts on and off.
--fill-streams N additionally prefills N distinct full windows together on an idle TensorFold server.
The context must match the server's --context; no service configuration is changed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import secrets
import sys
import time

sys.dont_write_bytecode = True
import client  # noqa: E402
import needle  # noqa: E402


def tokenize(messages):
    return client.post_json("/tokenize", {
        "model": client.model_id(), "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True,
    })


def full_window_input(context, seed, reply_tokens):
    # Size real prose generously, then cut only filler after the halfway needle.
    # Passing the rendered IDs preserves the exact count and the chat template.
    text, secret, _, _ = needle.build(context + context // 16, seed, 0.5)
    ids = tokenize([{"role": "user", "content": text}]).get("tokens")
    if not isinstance(ids, list):
        raise client.ApiError("/tokenize did not return token IDs")
    excess = len(ids) - (context - reply_tokens)
    cut = 2 * len(ids) // 3
    if not 0 <= excess <= len(ids) // 4:
        raise client.ApiError("could not size the full-window prompt; check /tokenize and CHARS_PER_TOKEN")
    del ids[cut:cut + excess]
    return {"model": client.model_id(), "prompt": ids, "temperature": 0, "max_tokens": reply_tokens,
            "ignore_eos": True}, secret


def fill_windows(context, streams):
    load = client.get_json("/v1/load")
    if load.get("lanes", 0) < streams or load.get("running") != 0 or load.get("waiting") != 0:
        raise client.ApiError(f"--fill-streams {streams} needs an idle server with at least {streams} lanes")
    reply_tokens = 32
    seed = secrets.randbits(32)   # a repeat should still prefill fresh prompts
    inputs = [full_window_input(context, seed + i, reply_tokens) for i in range(streams)]
    markers = {secret for _, secret in inputs}
    if len(markers) != streams:
        raise client.ApiError("full-window prompts need distinct passphrases")
    print(f"Sending {streams} distinct {context - reply_tokens:,}-token prompts (seed {seed})", flush=True)
    started = time.monotonic()
    peak_running = 0
    with ThreadPoolExecutor(max_workers=streams) as pool:
        requests = {pool.submit(client.post_json, "/v1/completions", body): secret for body, secret in inputs}
        pending = set(requests)
        while pending:
            peak_running = max(peak_running, client.get_json("/v1/load").get("running", 0))
            _, pending = wait(pending, timeout=1)
    valid = True
    for i, (future, secret) in enumerate(requests.items(), 1):
        reply = future.result()
        usage = reply.get("usage", {})
        text = ((reply.get("choices") or [{}])[0].get("text") or "").lower()
        own_only = {marker for marker in markers if marker in text} == {secret}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        print(f"stream {i}: {usage.get('prompt_tokens')} prompt + {usage.get('completion_tokens')} reply; "
              f"{cached} cached; {'own passphrase only' if own_only else 'passphrase mismatch'}", flush=True)
        if not own_only or cached != 0 or usage.get("prompt_tokens") != context - reply_tokens or usage.get("completion_tokens") != reply_tokens:
            valid = False
    if not valid:
        print(f"FAIL full windows: uncached token counts or passphrases did not match; peak running {peak_running}")
        return client.FAIL
    after = client.get_json("/v1/load")
    started_before, started_after = load.get("requests_started"), after.get("requests_started")
    if not load.get("instance") or load["instance"] != after.get("instance") or None in (started_before, started_after):
        print("UNCHECKED concurrency: missing request counters or server instance changed")
        return client.UNCHECKED
    admitted = started_after - started_before
    if peak_running != streams or admitted != streams:
        print(f"UNCHECKED concurrency: {peak_running} running, {admitted} admitted; requested {streams}")
        return client.UNCHECKED
    print(f"PASS full windows: {streams} × {context:,} tokens, {peak_running} running, "
          f"{time.monotonic() - started:.1f} s wall", flush=True)
    return client.PASS


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--fill-streams", type=int, default=0, metavar="N",
                        help="also fill N windows concurrently and check token counts and retrieval")
    args = parser.parse_args()
    if args.fill_streams < 0:
        parser.error("--fill-streams must be nonnegative")
    messages = [{"role": "user", "content": "Reply with exactly OK and nothing else."}]
    tokenized = tokenize(messages)
    count = tokenized.get("count")
    if type(count) is not int or args.context - count <= 16:
        raise client.ApiError("need a token count and a context with more than 16 reply tokens")
    room = args.context - count
    checked = 0
    for stream in (False, True):
        for draft in (False, True):
            for reserve in (16, 1, 0):
                try:
                    reply = client.chat(messages, max_tokens=room - reserve,
                                        stream=stream, draft=draft, timeout=120)
                except client.ApiError as exc:
                    print(f"FAIL: stream={stream} draft={draft} reserve={reserve}: {exc}")
                    return client.FAIL
                if (reply.prompt_tokens != count or reply.finish_reason != "stop"
                        or not reply.content.strip()):
                    print(f"FAIL: incomplete reply or prompt count mismatch: stream={stream} "
                          f"draft={draft} reserve={reserve}")
                    return client.FAIL
                checked += 1
            try:
                client.chat(messages, max_tokens=room + 1, stream=stream, draft=draft, timeout=120)
            except client.ApiError as exc:
                # whole replies: HTTP 400; streamed ones (TensorFold v1.1.4): the same refusal reported inside the stream
                refused = "HTTP 400" in str(exc) or (stream and "stream reported an error" in str(exc))
                if not refused or "context" not in str(exc).lower():
                    print(f"FAIL: expected a context refusal (HTTP 400, or an error in the stream): {exc}")
                    return client.FAIL
            else:
                print("FAIL: the server accepted prompt + reply > context")
                return client.FAIL
            checked += 1
    print(f"context_boundary: PASS: {checked} checks; prompt={count}, context={args.context}")
    return fill_windows(args.context, args.fill_streams) if args.fill_streams else client.PASS


if __name__ == "__main__":
    client.run(main)
