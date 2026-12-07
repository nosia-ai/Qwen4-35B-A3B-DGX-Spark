#!/usr/bin/env python3
"""Check first-replay hits, generated token IDs and cache_salt isolation on an idle Qwen4 server."""
import argparse
import secrets
import sys

sys.dont_write_bytecode = True
import client  # noqa: E402


def check(body, scopes, *, tail_enabled=True):
    size = len(body["prompt"])
    original = None
    for label, scope in scopes:
        request = {**body, "cache_salt": scope} if scope is not None else body
        for attempt, expected in (("cold", 0), ("first replay", size - 1 if tail_enabled else 0)):
            reply = client.post_json("/v1/completions", request)
            usage = reply.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            stats = reply.get("tensorfold") or {}
            ids = stats.get("token_ids")
            if not isinstance(cached, int) or not isinstance(ids, list):
                print("UNCHECKED: the server did not return cached_tokens and token_ids")
                return client.UNCHECKED
            ttft = stats.get("time_to_first_token")
            timing = f"; server first token {ttft:.3f} s" if isinstance(ttft, (int, float)) else ""
            print(f"{label}, {attempt}: {cached} / {usage.get('prompt_tokens')} cached{timing}", flush=True)
            if usage.get("prompt_tokens") != size or cached != expected:
                print(f"FAIL: expected {expected} / {size} cached")
                return client.FAIL
            if usage.get("completion_tokens") != 8 or len(ids) != 8 or (original is not None and ids != original):
                print("FAIL: expected the same eight generated token IDs on every pass")
                return client.FAIL
            if original is None:
                original = ids
    print(f"Generated IDs ({size} prompt tokens): {original}")
    return client.PASS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-tag", help="use the same input on two fresh restarts for an ID comparison")
    parser.add_argument("--tail-off", action="store_true", help="expect zero first-replay hits on the tail-disabled control")
    args = parser.parse_args()
    model = client.model_id()
    size = 32768
    text = f"Log {args.prompt_tag or secrets.token_hex(16)}: the western sensor recorded seven units at dawn.\n"
    unit = client.post_json("/tokenize", {"model": model, "prompt": text, "add_special_tokens": False}).get("tokens")
    if not unit:
        raise client.ApiError("the tokenizer returned no prompt tokens")
    tokens = (unit * ((size + len(unit) - 1) // len(unit)))[:size]
    body = {"model": model, "add_special_tokens": False, "temperature": 0, "max_tokens": 8,
            "ignore_eos": True, "return_token_ids": True}
    salt_a = secrets.token_hex(32)
    cases = (
        (tokens, (("salt A", salt_a), ("salt B", secrets.token_hex(32)), ("no salt", None))),
        # A longer cold prompt can use different chunk boundaries: it must not resume the shorter tail.
        (tokens + unit[:2], (("extended, salt A", salt_a), ("extended, fresh salt", secrets.token_hex(32)))),
        # Below the normal 256-token gap between optional chat checkpoints.
        (tokens[:128], (("short, fresh salt", secrets.token_hex(32)),)),
    )
    for prompt, scopes in cases:
        status = check({**body, "prompt": prompt}, scopes, tail_enabled=not args.tail_off)
        if status != client.PASS:
            return status
    replay = "started cold" if args.tail_off else "hit"
    print(f"PASS: short and long first replays {replay}, fresh scopes and the extension started cold, and IDs matched")
    return client.PASS


if __name__ == "__main__":
    client.run(main)
