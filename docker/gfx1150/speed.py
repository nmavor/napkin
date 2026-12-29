"""Sequential, uncached Qwen4 tests. Run against an explicit backend, never auto-route."""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import inference as test


def report(**fields):
    print(json.dumps(fields, ensure_ascii=True), flush=True)


def idle():
    with urllib.request.urlopen(test.URL + "/metrics", timeout=6) as r:
        lines = r.read().decode().splitlines()
    stats = {}
    for name in ("num_requests_running", "num_requests_waiting", "request_success_total",
                 "prompt_tokens_cached_total"):
        values = [float(s.split()[1]) for s in lines if s.startswith(f"vllm:{name}{{")]
        if not values:
            raise RuntimeError(f"Missing {name}")
        stats[name] = sum(values)
    if stats["num_requests_running"] or stats["num_requests_waiting"]:
        raise RuntimeError("Production backend busy; no more tests")
    return stats


def stream(model, text, limit, local):
    data = dict(model=model, messages=[{"role": "user", "content": text}],
                temperature=0, top_p=1, max_tokens=limit, stream=True,
                stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False})
    if local:
        data["cache_prompt"] = False
    req = urllib.request.Request(test.URL + "/v1/chat/completions", json.dumps(data).encode(),
                                 {"Content-Type": "application/json", "Cache-Control": "no-cache"})
    usage = None
    reason = None
    chunks = []
    done = False
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            body = line[5:].strip()
            if body == b"[DONE]":
                done = True
                break
            evt = json.loads(body)
            if "error" in evt or evt.get("model") != model:
                raise RuntimeError("Stream error or unexpected model")
            usage = evt.get("usage") or usage
            for item in evt.get("choices", []):
                delta = item.get("delta") or {}
                if delta.get("reasoning") or delta.get("reasoning_content"):
                    raise RuntimeError("Unexpected thinking tokens")
                if delta.get("content"):
                    chunks.append((time.perf_counter() - start, delta["content"]))
                reason = item.get("finish_reason") or reason
    elapsed = time.perf_counter() - start
    if not done or not usage or not chunks:
        raise RuntimeError("Incomplete stream")
    answer = "".join(c[1] for c in chunks).strip()
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    tokens = usage["completion_tokens"]
    first = chunks[0][0]
    result = dict(prompt_tokens=usage["prompt_tokens"], cached=cached, output=tokens,
                  ttft_s=round(first, 4), elapsed_s=round(elapsed, 4),
                  effective_input_tps=round(usage["prompt_tokens"]/first, 2),
                  finish=reason, preview=answer[:70], events=len(chunks))
    if limit == 128 and tokens == limit and len(chunks) > 1:
        result["decode_tps"] = round((tokens-1)/(chunks[-1][0]-first), 2)
    return result, answer


def run(server):
    local = server is not None
    expected = "Qwen4-35B-A3B-fast" if local else "qwen4-35b-hi2"
    if local:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("NAPKIN server exited")
            try:
                test.get("/health")
                break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(1)
        else:
            raise RuntimeError("Readiness timeout")
    model = test.get("/v1/models")["data"][0]["id"]
    if model != expected:
        raise RuntimeError("Unexpected backend")
    report(backend=model, api=test.URL, route="direct", router_fallback=False,
           temperature=0, top_p=1, thinking=False, context=131072)
    easy = ("Write a detailed 500-word explanation of how ocean tides work for a high school "
            "student. Start with the exact words 'Ocean tides' and include the Moon and the Sun.")
    medium = ("Here is the field notebook from a coastal study.\n" +
              "".join(f"Record {i}: the weather was mild and the lake was calm.\n" for i in range(240))
              + "Set the notebook aside. " + easy)
    cases = [("warmup", easy, 32, 1), ("short", easy, 128, 3), ("medium", medium, 128, 3)]
    if "--long" in sys.argv:
        cases.append(("128k", test.long_prompt("/weights" if local else "weights"), 32, 2))
    for case, prompt, limit, count in cases:
        values = []
        for i in range(count):
            before = None if local else idle()
            record, answer = stream(model, prompt, limit, local)
            if not local:
                after = idle()
                record["completed_requests"] = after["request_success_total"] - before["request_success_total"]
                record["cached_delta"] = after["prompt_tokens_cached_total"] - before["prompt_tokens_cached_total"]
            if case == "128k":
                valid = (re.findall("[A-Z]+", answer.upper()) == ["MARBLE", "LANTERN", "ORBIT"]
                         and record["prompt_tokens"] >= 130900)
            else:
                valid = ("tide" in answer.lower() and record["output"] == limit
                         and (limit != 128 or "decode_tps" in record))
            valid &= record["cached"] == 0 and record.get("cached_delta", 0) == 0
            valid &= record.get("completed_requests", 1) == 1
            report(case=case, trial=i+1, valid=valid, limit=limit,
                   prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), **record)
            if not valid:
                raise RuntimeError("Output, cache or concurrency check failed")
            values.append(record)
        if case != "warmup":
            report(median=case, **{k: statistics.median(v[k] for v in values)
                                   for k in ("ttft_s", "elapsed_s", "decode_tps", "effective_input_tps")
                                   if k in values[0]})
        if local and case in ("medium", "128k"):
            receipts = [s for p in Path("dados").rglob("stderr-HOST.bin")
                        for s in p.read_text(errors="replace").splitlines()
                        if s.startswith("RESULTADO NPU REQUISICAO")]
            report(npu_receipts=receipts[-count:])
            if len(receipts) < count or not all("estado=QUIESCENTE" in r for r in receipts[-count:]):
                raise RuntimeError("Missing NPU receipts")


if __name__ == "__main__":
    if sys.argv[1:] in (["fast"], ["fast", "--long"]):
        test.URL = os.environ.get("NAPKIN_BENCH_URL", "").rstrip("/")
        parsed = urllib.parse.urlsplit(test.URL)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
                or parsed.path or parsed.query or parsed.fragment):
            raise SystemExit("Set NAPKIN_BENCH_URL to the vLLM origin, without credentials or a path")
        run(None)
    elif sys.argv[1:] in (["local"], ["local", "--long"]) and test.CONTEXT == 131072:
        test.main(run)
    else:
        raise SystemExit("speed.py fast|local [--long] (local requires TEST_CONTEXT=131072)")
