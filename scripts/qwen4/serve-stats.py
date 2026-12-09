#!/usr/bin/env python3
"""Per-request analytics from the Qwen4 serve journal (user, 2026-12-09). Timings and token counts only, no content.

usage: serve-stats.py [--since '-24h'] [--unit qwen4-atomic-vision] [--csv out.csv]
Prints a summary: requests, cold vs warm prefills, prefill/decode t/s by context depth, time spent prefilling vs decoding.
"""
import argparse, csv, re, subprocess, sys
from collections import defaultdict

P = re.compile(r"task (\d+) \| prompt eval time = +([\d.]+) ms / +(\d+) tokens")
E = re.compile(r"task (\d+) \| +eval time = +([\d.]+) ms / +(\d+) tokens")
R = re.compile(r"task (\d+) \| stop processing: n_tokens = (\d+)")
COLD = 8000  # a prefill of more new tokens than this counts as a cold (re-)prefill

def parse(lines):
    reqs, cur = {}, {}
    for ln in lines:
        if m := P.search(ln):
            cur[m[1]] = {"task": int(m[1]), "prefill_ms": float(m[2]), "prefill_n": int(m[3])}
        elif (m := E.search(ln)) and m[1] in cur:
            cur[m[1]].update(decode_ms=float(m[2]), decode_n=int(m[3]))
        elif (m := R.search(ln)) and m[1] in cur:
            r = cur.pop(m[1]); r["ctx_end"] = int(m[2]); reqs[r["task"]] = r
    return [r for r in reqs.values() if "decode_n" in r]

def bucket(ctx):
    return next(f"<{b // 1000}k" for b in (16000, 32000, 64000, 96000, 10**9) if ctx < b).replace("<1000000k", "96k+")

def summary(rs):
    if not rs:
        return "no requests"
    cold = [r for r in rs if r["prefill_n"] > COLD]
    pre_s = sum(r["prefill_ms"] for r in rs) / 1e3; dec_s = sum(r["decode_ms"] for r in rs) / 1e3
    out = [f"{len(rs)} requests; {len(cold)} cold prefills (>{COLD} new tokens) = {sum(r['prefill_ms'] for r in cold)/1e3:.0f} s",
           f"time: prefill {pre_s:.0f} s ({100*pre_s/(pre_s+dec_s):.0f} %), decode {dec_s:.0f} s",
           "depth   n  prefill_tps  decode_tps"]
    by = defaultdict(list)
    for r in rs:
        by[bucket(r["ctx_end"])].append(r)
    for k in sorted(by, key=lambda k: (k == "96k+", int(k[1:-1]) if k != "96k+" else 0)):
        g = by[k]; big = [r for r in g if r["prefill_n"] >= 512]
        ptps = sum(r["prefill_n"] for r in big) / max(sum(r["prefill_ms"] for r in big) / 1e3, 1e-9) if big else 0
        dtps = sum(r["decode_n"] for r in g) / max(sum(r["decode_ms"] for r in g) / 1e3, 1e-9)
        out.append(f"{k:>5} {len(g):>4} {ptps:>12.0f} {dtps:>11.1f}")
    return "\n".join(out)

def demo():
    lines = ["x task 7 | prompt eval time =  20000.00 ms / 20000 tokens (1 ms per token)",
             "x task 7 |        eval time =   1000.00 ms /    60 tokens",
             "x task 7 | stop processing: n_tokens = 20060, truncated = 0"]
    rs = parse(lines)
    assert rs == [{"task": 7, "prefill_ms": 20000.0, "prefill_n": 20000, "decode_ms": 1000.0, "decode_n": 60, "ctx_end": 20060}], rs
    assert bucket(20060) == "<32k" and bucket(120000) == "96k+"
    assert "1 cold prefills" in summary(rs)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--since", default="-24h"); a.add_argument("--unit", default="qwen4-atomic-vision")
    a.add_argument("--csv"); a.add_argument("--demo", action="store_true"); o = a.parse_args()
    if o.demo:
        demo(); print("ok"); sys.exit()
    j = subprocess.run(["journalctl", "-u", o.unit, "--since", o.since, "--no-pager", "-o", "cat"], capture_output=True, text=True).stdout
    rs = parse(j.splitlines())
    if o.csv:
        with open(o.csv, "w", newline="") as f:
            w = csv.DictWriter(f, ["task", "prefill_n", "prefill_ms", "decode_n", "decode_ms", "ctx_end"]); w.writeheader(); w.writerows(rs)
    print(summary(rs))
