#!/usr/bin/env python3
"""Phase 5 real-engine batch gate client (stdlib only). Modes:
  solo_ref OUT.json          - adapter must already be loaded; sequential keyed refs + keyless base
  batch_main [REF.json]      - sequential in-batch refs, then 5 concurrent (4 slots) keyed; compares
  busy_probe                 - long gens in bg; load/unload mid-batch must refuse busy; then drain
  switch_probe               - two-turn convo gen1 (warm), unload, keyless base, load gen2 (-b), keyed gen2 cold check, stale key
  probe                      - GET lora_adapters + /metrics slot lines
All chat calls: temperature 0. Records status, X-LoRA-Generation, full body.
"""
import json, os, sys, threading, time, urllib.request, urllib.error

# Machine-specific config (override via env; defaults target the reference box).
BASE = os.environ.get("BASALT_BASE", "http://127.0.0.1:8990/v1")
MODEL = os.environ.get("BASALT_MODEL", "Qwen4-35B-A3B-AWQ-W4A16")
ADAPTER = os.environ.get("LORA_ADAPTER", "qwen4-opencode")
ADAPTER_B = os.environ.get("LORA_ADAPTER_B", "qwen4-opencode-b")

PROMPTS = {
    "short": "Reply with exactly: LORA-OK",
    "a": "List the first eight prime numbers separated by commas, then stop. Do not explain.",
    "b": ("Read this passage carefully and answer both parts. " * 3)
         + "Passage: The harbour committee met on Tuesday to approve the ferry budget. "
           "The treasurer reported that winter fuel costs had risen by nine percent, "
           "while passenger numbers had grown steadily since spring. "
           "Part one: in exactly two sentences, summarise why the budget was approved. "
           "Part two: count aloud from eleven to thirty, commas between numbers.",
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

def cmd_solo_ref(out_path):
    st, hd, resp = load_adapter(ADAPTER)
    print(f"LOAD {ADAPTER}: status={st} body={resp}", flush=True)
    rec = {"load": resp}
    for k in PROMPTS:
        rec[k] = run_keyed(ADAPTER, k)
    st, hd, resp = chat(PROMPTS["short"], lora=None)
    rec["short_base"] = summ(st, hd, resp)
    print(f"KEYLESS short (solo): status={st} gen={rec['short_base']['x_lora_generation']} content={rec['short_base']['content']!r}", flush=True)
    st, hd, resp = http("GET", "/lora_adapters")
    print(f"ADAPTERS: status={st} body={resp}", flush=True)
    rec["adapters"] = resp
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print("WROTE", out_path, flush=True)

def cmd_batch_main(ref_path=None):
    st, hd, resp = load_adapter(ADAPTER)
    print(f"LOAD {ADAPTER}: status={st} body={resp}", flush=True)
    gen = resp.get("generation")
    seq = {}
    for k in PROMPTS:
        seq[k] = run_keyed(ADAPTER, k)
    # concurrent: a (twice, two slots), short, b, c -> 5 requests, 4 slots
    jobs = ["a", "short", "b", "c", "a"]
    results = [None] * len(jobs)
    def worker(i, k):
        st, hd, resp = chat(PROMPTS[k], lora=ADAPTER)
        results[i] = (k, summ(st, hd, resp))
        print(f"CONC[{i}] {k}: status={st} gen={results[i][1]['x_lora_generation']}", flush=True)
    threads = [threading.Thread(target=worker, args=(i, k)) for i, k in enumerate(jobs)]
    t0 = time.time()
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.time() - t0
    conc = {}
    dup_ok = True
    for i, (k, s) in enumerate(results):
        if k == "a" and "a" in conc:
            dup_ok &= (s["content"] == conc["a"]["content"] and s["status"] == 200)
        conc[k] = s
    print(f"CONCURRENT wall={wall:.1f}s duplicate_a_identical={dup_ok}", flush=True)
    fails = []
    for k in PROMPTS:
        same_seq = conc[k]["content"] == seq[k]["content"] and conc[k]["status"] == 200
        gen_ok = conc[k]["x_lora_generation"] == (str(gen) if gen is not None else conc[k]["x_lora_generation"])
        print(f"COMPARE {k}: conc==seq {same_seq} gen_hdr={conc[k]['x_lora_generation']} expect={gen} gen_ok={gen_ok}", flush=True)
        if not (same_seq and gen_ok): fails.append(k)
    if ref_path:
        with open(ref_path) as f:
            ref = json.load(f)
        for k in PROMPTS:
            same_ref = conc[k]["content"] == ref[k]["content"]
            print(f"COMPARE-VS-SOLO {k}: conc==solo_ref {same_ref}", flush=True)
            if not same_ref: fails.append(k + ":solo")
    # keyless while generation selected (full batch mode): served as the base group (generation 0)
    st, hd, resp = chat(PROMPTS["short"], lora=None)
    s = summ(st, hd, resp)
    print(f"KEYLESS-WHILE-SELECTED: status={st} body={str(resp)[:300]}", flush=True)
    verdict = "BATCH_MAIN PASS" if (not fails and dup_ok and st == 200) else "BATCH_MAIN FAIL"
    print(verdict, "fails=", fails, "dup_ok=", dup_ok, "keyless_status=", st, flush=True)
    with open("/tmp/phase5-gate/results/batch_main.json", "w") as f:
        json.dump({"seq": seq, "conc": conc, "keyless": s, "gen": gen, "fails": fails}, f, indent=1, default=str)

def cmd_busy_probe():
    # two long generations occupy slots; mid-batch:
    #  - loading a DIFFERENT adapter must be refused (the engine's all-slots-drained check - Python's users
    #    gate only covers unload; a load of a new name goes straight to the engine),
    #  - unloading the pinned one must be refused 409 (the Python users gate).
    st, hd, resp = http("GET", "/lora_adapters")
    if not [d for d in resp.get("data", []) if d.get("lora_name") == ADAPTER]:
        st, hd, resp = load_adapter(ADAPTER)
        print(f"LOAD {ADAPTER} (setup): status={st} body={resp}", flush=True)
    outs = [None, None]
    def worker(i):
        st, hd, resp = chat(LONG, lora=ADAPTER, max_tokens=2048)
        outs[i] = summ(st, hd, resp)
        print(f"LONG[{i}] done: status={st} gen={outs[i]['x_lora_generation']} len={len(outs[i]['content'] or '')}", flush=True)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in ts: t.start()
    time.sleep(6)
    st, hd, resp = load_adapter(ADAPTER_B)
    print(f"LOAD-B-WHILE-BUSY: status={st} body={resp}", flush=True)
    st2, hd2, resp2 = unload_adapter(ADAPTER)
    print(f"UNLOAD-WHILE-BUSY: status={st2} body={resp2}", flush=True)
    for t in ts: t.join()
    ok = (outs[0]["status"] == 200 and outs[1]["status"] == 200
          and outs[0]["content"] == outs[1]["content"]
          and st >= 400 and st2 == 409)
    print(f"BUSY_PROBE long_identical={outs[0]['content'] == outs[1]['content']} load_status_up={st} unload_status_up={st2}", flush=True)
    # drain check: after the two end, the engine is drained - load B must succeed (and then unload it)
    st, hd, resp = load_adapter(ADAPTER_B)
    print(f"LOAD-B-when-drained: status={st} body={resp}", flush=True)
    st2, hd2, resp2 = unload_adapter(ADAPTER_B)
    print(f"UNLOAD-B-when-drained: status={st2} body={resp2}", flush=True)
    ok &= st == 200 and st2 == 200
    print("BUSY_PROBE PASS" if ok else "BUSY_PROBE FAIL", flush=True)

def convo_turns(lora_name):
    m1 = [{"role": "user", "content": "My favourite colour is indigo. Reply with exactly: noted"}]
    st, hd, r1 = chat("", lora=lora_name, max_tokens=16, messages=m1)
    s1 = summ(st, hd, r1)
    m2 = m1 + [{"role": "assistant", "content": s1["content"] or ""},
               {"role": "user", "content": "What is my favourite colour? Reply briefly."}]
    st, hd, r2 = chat("", lora=lora_name, max_tokens=32, messages=m2)
    s2 = summ(st, hd, r2)
    # repeat turn2 once more: prefix should be warm within the same generation
    st, hd, r3 = chat("", lora=lora_name, max_tokens=32, messages=m2)
    s3 = summ(st, hd, r3)
    return s1, s2, s3

def cmd_switch_probe():
    st, hd, resp = load_adapter(ADAPTER)
    print(f"LOAD {ADAPTER}: status={st} body={resp}", flush=True)
    g1 = resp.get("generation")
    s1, s2, s3 = convo_turns(ADAPTER)
    for tag, s in (("GEN1-T1", s1), ("GEN1-T2", s2), ("GEN1-T2-REPEAT", s3)):
        print(f"{tag}: status={s['status']} gen={s['x_lora_generation']} usage={s['usage']} content={s['content']!r}", flush=True)
    st, hd, resp = unload_adapter(ADAPTER)
    print(f"UNLOAD {ADAPTER}: status={st} body={resp}", flush=True)
    st, hd, resp = chat(PROMPTS["short"], lora=None)
    s = summ(st, hd, resp)
    print(f"KEYLESS-AFTER-UNLOAD: status={st} gen={s['x_lora_generation']} content={s['content']!r} usage={s['usage']}", flush=True)
    st, hd, resp = load_adapter(ADAPTER_B)
    print(f"LOAD {ADAPTER_B}: status={st} body={resp}", flush=True)
    g2 = resp.get("generation")
    t1, t2, t3 = convo_turns(ADAPTER_B)
    for tag, s in (("GEN2-T1", t1), ("GEN2-T2", t2), ("GEN2-T2-REPEAT", t3)):
        print(f"{tag}: status={s['status']} gen={s['x_lora_generation']} usage={s['usage']} content={s['content']!r}", flush=True)
    st, hd, resp = chat(PROMPTS["short"], lora=ADAPTER)
    s = summ(st, hd, resp)
    print(f"STALE-KEY-AFTER-SWITCH: status={st} body={str(resp)[:300]}", flush=True)
    with open("/tmp/phase5-gate/results/switch.json", "w") as f:
        json.dump({"g1": g1, "turns1": [s1, s2, s3], "turns2": [t1, t2, t3], "g2": g2}, f, indent=1, default=str)

def cmd_probe():
    st, hd, resp = http("GET", "/lora_adapters")
    print(f"ADAPTERS status={st} body={resp}", flush=True)
    try:
        req = urllib.request.Request(BASE.rsplit("/v1", 1)[0] + "/metrics", method="GET")
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode(errors="replace")
        for line in text.splitlines():
            low = line.lower()
            if "slot" in low and not line.startswith("# HELP"):
                print("METRIC", line, flush=True)
    except Exception as e:
        print("METRICS_ERR", e, flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    {"solo_ref": lambda: cmd_solo_ref(sys.argv[2]),
     "batch_main": lambda: cmd_batch_main(sys.argv[2] if len(sys.argv) > 2 else None),
     "busy_probe": cmd_busy_probe,
     "switch_probe": cmd_switch_probe,
     "probe": cmd_probe}[mode]()
