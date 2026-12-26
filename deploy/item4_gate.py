#!/usr/bin/env python3
"""Item-4 real-engine gate client (stdlib only), modeled on batch_lora_gate.py. Modes:
  identity_out OUT.json      - load ADAPTER; sequential keyed PROMPTS + one LONG gen; record summaries.
  one KEY OUT.json           - a single keyed prompt (second-chance re-runs of a flipped identity case).
  identity_cmp A.json B.json - per-prompt content identity between two engine configs (G1); prints the
                               first diverging position for any mismatch (near-tie analysis).
  gen1_dirty                 - load ADAPTER; 4 concurrent keyed gen1 requests (dirties every slot) (G2 phase 1).
  gen2_after                 - unload ADAPTER, load ADAPTER_B; 4 concurrent keyed gen2 requests on the
                               recycled slots (G2 phase 2: dirty-switched).
  gen2_fresh                 - load ADAPTER_B only; 4 concurrent keyed gen2 requests (G2 baseline: fresh
                               engine, virgin slots).
  g2_cmp A.json B.json       - gen2 content identity, dirty-switched vs fresh (G2).  NOTE: verify makes
                               token content insensitive to draft-state LEAKS (a wrong draft is rejected),
                               so G2's leak detection rides on the crash grep + the acceptance counters
                               (engine log "drafts accepted X of Y"), of which this client prints where
                               they are.
  burst N [max_tokens]       - N concurrent keyed requests; wall time (G5, report-only).
  metrics                    - print /metrics lines matching draft|slot.
All chat calls: temperature 0. The shell orchestration (item4_gate.sh) checks the drafted engine's start
log for "DFlash2 drafting on" (the narrowed guard let the spec through) and its request summaries for
nonzero draft offers (identity alone passes vacuously if the drafter never fires - qa.md:70-71).
"""
import json, os, sys, threading, time, urllib.request, urllib.error

# Machine-specific config (override via env; defaults target the reference box, as in batch_lora_gate.py).
BASE = os.environ.get("BASALT_BASE", "http://127.0.0.1:8990/v1")
MODEL = os.environ.get("BASALT_MODEL", "Qwen4-35B-A3B-AWQ-W4A16")
ADAPTER = os.environ.get("LORA_ADAPTER", "qwen4-opencode")
ADAPTER_B = os.environ.get("LORA_ADAPTER_B", "qwen4-opencode-b")

PROMPTS = {
    "short": "Reply with exactly: LORA-OK",
    "a": "List the first eight prime numbers separated by commas, then stop. Do not explain.",
    "b": ("Read this passage carefully and answer both parts. " * 3)
         + "Passage: The harbour committee met on Tuesday to approve the ferry budget. "
         + "The treasurer reported that winter fuel costs had risen by nine percent, "
         + "while passenger numbers had grown steadily since spring. "
         + "Part one: in exactly two sentences, summarise why the budget was approved. "
         + "Part two: count aloud from eleven to thirty, commas between numbers.",
    "c": "Translate 'the committee approved the budget on Tuesday' into French, then list three synonyms for 'rapid'.",
}
LONG = ("Write a detailed numbered list describing, step by step, how a small bakery "
        "organises its morning shifts, from the first oven preheat to closing time. "
        "Be thorough and keep going with many distinct points.")

def http(method, path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            parsed = json.loads(raw or b"{}")
        except Exception:
            parsed = {"raw": raw.decode(errors="replace")}
        return e.code, dict(e.headers), parsed

def chat(prompt, lora=None, max_tokens=64, messages=None):
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "messages": messages if messages is not None else [{"role": "user", "content": prompt}]}
    if lora:
        body["lora"] = lora
    return http("POST", "/chat/completions", body)

def content_of(resp):
    try:
        return resp["choices"][0]["message"]["content"]
    except Exception:
        return None

def summ(status, headers, resp):
    gen = next((v for k, v in headers.items() if k.lower() == "x-lora-generation"), None)
    return {"status": status,
            "x_lora_generation": gen,
            "content": content_of(resp),
            "usage": resp.get("usage"),
            "error": resp.get("error") or resp.get("detail") or (resp if status >= 400 else None)}

def load_adapter(name):
    return http("POST", "/load_lora_adapter", {"lora_name": name})

def unload_adapter(name):
    return http("POST", "/unload_lora_adapter", {"lora_name": name})

def run_keyed(name, prompt_key, max_tokens=64):
    st, hd, resp = chat(PROMPTS[prompt_key], lora=name, max_tokens=max_tokens)
    s = summ(st, hd, resp)
    print(f"KEYED {name} {prompt_key}: status={st} gen={s['x_lora_generation']} content={s['content']!r}", flush=True)
    return s

def run_concurrent_keyed(name, jobs, max_tokens=64):
    """jobs: list of prompt keys (repeats allowed); one thread each; returns [(key, summary), ...] in job
    order - a LIST, so duplicate prompt keys do not collide (run 1's burst counter keyed a dict by prompt
    name and undercounted ok/tokens at n=8; the requests themselves were all 200)."""
    results = [None] * len(jobs)
    def worker(i, k):
        st, hd, resp = chat(PROMPTS[k], lora=name, max_tokens=max_tokens)
        results[i] = (k, summ(st, hd, resp))
        print(f"CONC[{i}] {k}: status={st} gen={results[i][1]['x_lora_generation']}", flush=True)
    threads = [threading.Thread(target=worker, args=(i, k)) for i, k in enumerate(jobs)]
    t0 = time.time()
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.time() - t0
    return results, wall

def first_diff(a, b):
    """The first diverging character position of two strings (None when equal)."""
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else None

def cmd_identity_out(out_path):
    st, hd, resp = load_adapter(ADAPTER)
    print(f"LOAD {ADAPTER}: status={st} body={resp}", flush=True)
    gen = resp.get("generation")
    rec = {"load": resp, "gen": gen}
    for k in PROMPTS:
        rec[k] = run_keyed(ADAPTER, k)
    st, hd, resp = chat(LONG, lora=ADAPTER, max_tokens=256)
    rec["long"] = summ(st, hd, resp)
    print(f"KEYED {ADAPTER} long: status={st} len={len(rec['long']['content'] or '')}", flush=True)
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print("WROTE", out_path, flush=True)

def cmd_one(key, out_path):
    st, hd, resp = load_adapter(ADAPTER)
    print(f"LOAD {ADAPTER}: status={st} body={resp}", flush=True)
    rec = {key: run_keyed(ADAPTER, key)}
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print("WROTE", out_path, flush=True)

def cmd_identity_cmp(a_path, b_path):
    with open(a_path) as f: a = json.load(f)
    with open(b_path) as f: b = json.load(f)
    keys = list(PROMPTS) + ["long"]
    fails = []
    for k in keys:
        ca, cb = (a.get(k) or {}).get("content"), (b.get(k) or {}).get("content")
        same = ca == cb and (a.get(k) or {}).get("status") == 200 and (b.get(k) or {}).get("status") == 200
        d = first_diff(ca, cb)
        print(f"IDENTITY {k}: equal={same} status_a={(a.get(k) or {}).get('status')} status_b={(b.get(k) or {}).get('status')}"
              + (f" first_diff_at={d} (len {len(ca or '')} vs {len(cb or '')})" if not same and d is not None else ""), flush=True)
        if not same:
            fails.append(k)
    print("IDENTITY PASS" if not fails else "IDENTITY FAIL", "fails=", fails, flush=True)

def cmd_gen1_dirty():
    st, hd, resp = load_adapter(ADAPTER)
    print(f"LOAD {ADAPTER}: status={st} body={resp}", flush=True)
    gen = resp.get("generation")
    jobs = list(PROMPTS)
    out, wall = run_concurrent_keyed(ADAPTER, jobs)
    ok = all(out[k]["status"] == 200 for k in jobs)
    print(f"GEN1_DIRTY: wall={wall:.1f}s all_200={ok}", flush=True)
    with open("/tmp/phase5-gate/results/g2_gen1.json", "w") as f:
        json.dump({"gen": gen, "turns": out}, f, indent=1, default=str)

def cmd_gen2_after():
    st, hd, resp = unload_adapter(ADAPTER)
    print(f"UNLOAD {ADAPTER}: status={st} body={resp}", flush=True)
    st, hd, resp = load_adapter(ADAPTER_B)
    print(f"LOAD {ADAPTER_B}: status={st} body={resp}", flush=True)
    gen = resp.get("generation")
    jobs = list(PROMPTS)
    out, wall = run_concurrent_keyed(ADAPTER_B, jobs)
    ok = all(out[k]["status"] == 200 for k in jobs)
    print(f"GEN2_AFTER(dirty-switched): wall={wall:.1f}s all_200={ok}", flush=True)
    with open("/tmp/phase5-gate/results/g2_after.json", "w") as f:
        json.dump({"gen": gen, "turns": out}, f, indent=1, default=str)

def cmd_gen2_fresh():
    st, hd, resp = load_adapter(ADAPTER_B)
    print(f"LOAD {ADAPTER_B}: status={st} body={resp}", flush=True)
    gen = resp.get("generation")
    jobs = list(PROMPTS)
    out, wall = run_concurrent_keyed(ADAPTER_B, jobs)
    ok = all(out[k]["status"] == 200 for k in jobs)
    print(f"GEN2_FRESH(virgin slots): wall={wall:.1f}s all_200={ok}", flush=True)
    with open("/tmp/phase5-gate/results/g2_fresh.json", "w") as f:
        json.dump({"gen": gen, "turns": out}, f, indent=1, default=str)

def cmd_g2_cmp(a_path, b_path):
    with open(a_path) as f: a = json.load(f)
    with open(b_path) as f: b = json.load(f)
    ta, tb = a.get("turns", {}), b.get("turns", {})
    fails = []
    for k in PROMPTS:
        ca, cb = (ta.get(k) or {}).get("content"), (tb.get(k) or {}).get("content")
        same = ca == cb and (ta.get(k) or {}).get("status") == 200 and (tb.get(k) or {}).get("status") == 200
        d = first_diff(ca, cb)
        print(f"G2_IDENTITY {k}: equal={same}" + (f" first_diff_at={d}" if not same and d is not None else ""), flush=True)
        if not same:
            fails.append(k)
    print("G2 PASS" if not fails else "G2 FAIL", "fails=", fails, flush=True)

def cmd_burst(n, max_tokens):
    jobs = [list(PROMPTS)[i % len(PROMPTS)] for i in range(n)]
    st, hd, resp = load_adapter(ADAPTER)
    print(f"LOAD {ADAPTER}: status={st}", flush=True)
    results, wall = run_concurrent_keyed(ADAPTER, jobs, max_tokens=max_tokens)
    ok = sum(1 for _, s in results if s["status"] == 200)
    toks = sum((s.get("usage") or {}).get("completion_tokens") or 0 for _, s in results)
    print(f"BURST n={n} max_tokens={max_tokens} wall={wall:.2f}s ok={ok}/{n} completion_tokens={toks} "
          f"approx_tok_s={toks / wall:.1f}" if wall > 0 else "BURST wall=0", flush=True)

def cmd_metrics():
    try:
        req = urllib.request.Request(BASE.rsplit("/v1", 1)[0] + "/metrics", method="GET")
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode(errors="replace")
        for line in text.splitlines():
            low = line.lower()
            if ("draft" in low or "slot" in low) and not line.startswith("#"):
                print("METRIC", line, flush=True)
    except Exception as e:
        print("METRICS_ERR", e, flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    {"identity_out": lambda: cmd_identity_out(sys.argv[2]),
     "one": lambda: cmd_one(sys.argv[2], sys.argv[3]),
     "identity_cmp": lambda: cmd_identity_cmp(sys.argv[2], sys.argv[3]),
     "gen1_dirty": cmd_gen1_dirty,
     "gen2_after": cmd_gen2_after,
     "gen2_fresh": cmd_gen2_fresh,
     "g2_cmp": lambda: cmd_g2_cmp(sys.argv[2], sys.argv[3]),
     "burst": lambda: cmd_burst(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 128),
     "metrics": cmd_metrics}[mode]()