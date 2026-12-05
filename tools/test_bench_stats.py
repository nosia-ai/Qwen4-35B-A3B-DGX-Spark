#!/usr/bin/env python3
"""tools/bench.py reads the stats of a 1.0.0 stream (issue #38), against a local fake server.

1.0.0 sends the `tensorfold` stats object in one chunk and `usage` in a later one, with the 1.0.0 field names
(`prefill_seconds`, `tokens_per_second`, `usage.prompt_tokens_details.cached_tokens`). The 0.6.x layout (one chunk,
`prefill_s`, `cached`) must keep working. Also checks that a prompt-cache hit is still caught, and that the 44 tokens of the chat template's opening, which v1.1.4 resumes from for
every prompt, are not taken for one (issue #86): tools/bench_streams.py's prefill pass runs to the end on such a server and divides by the tokens prefilled.

Usage: tools/test_bench_stats.py        (no GPU, no Docker, no model)
"""
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

LAYOUTS = {
    "1.0.0": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
         "tensorfold": {"prefill_seconds": 2.0, "tokens_per_second": 50.0, "seconds": 0.32, "time_to_first_token": 2.1}},
        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 16, "total_tokens": 1016,
                                   "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 4}}},
    ],
    "0.6.x": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [], "tensorfold": {"prefill_s": 2.0, "decode_tps": 50.0, "cached": 0},
         "usage": {"prompt_tokens": 1000, "completion_tokens": 16}},
    ],
    "1.1.4 shared template prefix": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [], "tensorfold": {"prefill_seconds": 2.0, "tokens_per_second": 50.0}},
        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 16,
                                  "prompt_tokens_details": {"cached_tokens": 44}}},
    ],
    "1.0.0 cache hit": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [], "tensorfold": {"prefill_seconds": 0.1, "tokens_per_second": 50.0}},
        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 16,
                                  "prompt_tokens_details": {"cached_tokens": 900}}},
    ],
}


def serve(chunks, requests_per_post=1, running=0, api_key=None):
    class Handler(http.server.BaseHTTPRequestHandler):
        def authorized(self):
            if api_key is None or self.headers.get("Authorization") == f"Bearer {api_key}":
                return True
            self.send_error(401, "missing bearer token")
            return False

        def do_GET(self):
            if not self.authorized():
                return
            if self.path == "/v1/load":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"instance": "bench", "running": running, "waiting": 0, "lanes": 2,
                                             "requests_started": self.server.requests_started}).encode())
                return
            if self.path != "/v1/models":
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"Qwen4-35B-A3B-FP8"}]}')

        def do_POST(self):
            if not self.authorized():
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("model") != (os.environ.get("MODEL") or "Qwen4-35B-A3B-FP8"):
                self.send_error(400, "unknown model id")
                return
            self.server.requests_started += requests_per_post
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    server.requests_started = 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> int:
    failures = 0
    for name, chunks in LAYOUTS.items():
        server = serve(chunks)
        os.environ["API_URL"] = f"http://127.0.0.1:{server.server_address[1]}"
        import importlib
        import bench
        bench = importlib.reload(bench)
        try:
            r = bench.run("hello", 16)
            want = {"prompt_tokens": 1000, "prefill_s": 2.0 if name != "1.0.0 cache hit" else 0.1, "decode_tps": 50.0,
                    "cached": {"1.0.0 cache hit": 900, "1.1.4 shared template prefix": 44}.get(name, 0)}
            bad = {k: (r.get(k), v) for k, v in want.items() if r.get(k) != v}
            print(("ok  " if not bad else "FAIL") + f" {name}: " + (str(bad) if bad else "stats read"))
            failures += bool(bad)
        finally:
            server.shutdown()
    failures += prefill_pass()
    failures += isolated_decode()
    return 1 if failures else 0


def prefill_pass() -> int:
    """tools/bench_streams.py --prefill-only against a fake server: a shared template prefix is not a cache hit, a resumed prompt is."""
    failures = 0
    for name, ok, want in (("1.1.4 shared template prefix", True, "(44 cached)"), ("1.0.0 cache hit", False, "prompt cache hit")):
        server = serve(LAYOUTS[name])
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "bench_streams.py"),
                                f"http://127.0.0.1:{server.server_address[1]}", "--prefill-only", "--sizes", "50", "--reps", "2"],
                               capture_output=True, text=True, timeout=60)
        finally:
            server.shutdown()
        out = r.stdout + r.stderr
        good = (r.returncode == 0) == ok and want in out
        if ok:   # 1,000 prompt tokens, 44 cached, 2.0 s: (1000 - 44) / 2.0 = 478 tok/s
            good = good and " 478 tok/s" in out
        print(("ok  " if good else "FAIL") + f" bench_streams prefill, {name}: " + (out.strip().splitlines() or ["no output"])[-1][:120])
        failures += not good
    return failures


def isolated_decode() -> int:
    failures = 0
    key = "test-bench-key"
    for increment, tokens, running, expected in ((1, 16, 0, "2 isolated requests, 2 lanes"),
                                                 (2, 16, 0, "other requests"),
                                                 (1, 256, 0, "generated 16"),
                                                 (1, 16, 1, "idle server")):
        server = serve(LAYOUTS["1.0.0"], requests_per_post=increment, running=running, api_key=key)
        try:
            run = subprocess.run([sys.executable, str(Path(__file__).with_name("bench_streams.py")),
                                  f"http://127.0.0.1:{server.server_port}", "--isolated", "--tokens", str(tokens),
                                  "--reps", "2"], capture_output=True, text=True, timeout=30,
                                 env={**os.environ, "API_KEY": key})
        finally:
            server.shutdown()
        output = run.stdout + run.stderr
        ok = increment == 1 and tokens == 16 and running == 0
        good = (run.returncode == 0) == ok and expected in output
        if running:
            good = good and server.requests_started == 0
        if ok:
            good = good and all(s in output for s in ("end-to-end", "16 tok", "50.0", "8/32 reasoning"))
        print(("ok  " if good else "FAIL") + f" isolated decode: {expected}" + ("" if good else f": {output.strip()[:160]}"))
        failures += not good
    return failures


if __name__ == "__main__":
    sys.exit(main())
