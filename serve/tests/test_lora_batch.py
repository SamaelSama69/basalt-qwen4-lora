"""Batch-mode runtime LoRA (Phase 5 single-active-generation): the fake engine speaks the batch protocol
plus lora=1, LORA LOAD/UNLOAD, and the lora=<generation> request key on GEN/SGEN/BGEN heads.

The fake is a copy of test_parallel.py's FAKE_BATCH with LoRA hooks marked "Phase 5":
  * --lora: INFO advertises lora=1 ALONGSIDE batch_slots=N (the engine's co-advertisement).
  * --lora-root DIR: the adapter root (hold/release file lives there) + the generation registry.
  * GEN/SGEN/BGEN heads: lora=<gen> parsed; policy simulated - a keyless TEXT request while a
    generation is selected is refused ("ERR lora: ...", a request fault -> 400), a keyed request
    selects its generation, UNLOAD detaches (selected=0) and drops the entry.
  * The reply reflects the generation: a keyed request answers one token of the adapter's first
    name character then stop; a keyless request keeps the base reply ("ok, done.").
  * --holdme: a prompt containing HOLDME parks until <root>/release exists (the 409-on-held-unload test).
  * --log FILE: every request head (words before the ids field) is appended to FILE.heads, so the
    tests assert the lora=<gen> key actually rode the wire.
"""
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied
from serve.frontend import ChatTemplate
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
LOAD = "/v1/load_lora_adapter"
UNLOAD = "/v1/unload_lora_adapter"
LIST = "/v1/lora_adapters"
CHAT = "/v1/chat/completions"

FAKE_BATCH_LORA = r'''import os, queue, sys, threading, time
from pathlib import Path
_out_lock = threading.Lock()
def print(*a, end="\n", sep=" ", flush=False, file=None):
    out = sys.stdout if file is None else file
    with _out_lock:
        out.write(sep.join(str(x) for x in a) + end)
        if flush:
            out.flush()
args = sys.argv[1:]
slots = int(args[args.index("--max-running") + 1]) if "--max-running" in args else 0
fit = int(args[args.index("--fit") + 1]) if "--fit" in args else slots
TEE = None
if "--log" in args:   # Phase 5 debugging: every emitted line goes to <log>.out too
    TEE = open(args[args.index("--log") + 1] + ".out", "a")
    def print(*a, end="\n", sep=" ", flush=False, file=None):
        out = sys.stdout if file is None else file
        with _out_lock:
            s = sep.join(str(x) for x in a) + end
            out.write(s)
            if TEE is not None and file is None:
                TEE.write(s); TEE.flush()
            if flush:
                out.flush()
fail = "--fail-window" in args        # the first window over two slots fails
ready = int(args[args.index("--ready") + 1]) if "--ready" in args else 4096
MULTI = int(args[args.index("--multi") + 1]) if "--multi" in args else 3
nopp = "--nopp" in args               # no PP lines while a prompt is read: a read beside the windows reports none
bwait = int(args[args.index("--bwait") + 1]) if "--bwait" in args else 0   # admissions beside a running slot answered BWAIT
STEP = 0.02
s0 = "--slot0solo" in args           # slot 0 is the solo session: GEN copies the best slot's conversation over slot 0
CH = 4096 if s0 else 32
sstore = {}                           # slot -> the stream its storage holds (s0 only)
pms = "--pms" in args                 # a run that extends an earlier prompt re-reads next to nothing (0.4 ms), else 500 ms
seen = []                             # prompts (as id lists) of earlier runs
keep = "--reuse" in args              # a conversation cache: a prompt reuses the longest start some earlier stream had
share_head = "--share-head" in args   # PMATCH reports the head a conversation shares with a prompt it does not continue
held = []                             # streams (prompt + tokens read so far) of earlier requests
# Phase 5 hooks
lora_mode = "--lora" in args
holdme = "--holdme" in args
root = Path(args[args.index("--lora-root") + 1]) if "--lora-root" in args else None
entries = {0: "_"}                    # generation -> the first character of its adapter name
selected = 0                          # the engine-wide selection (Bank::selected_)
def lcp(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k
lines, stop = queue.Queue(), threading.Event()
SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"]
def tok(text):             # the engine's tokenizer: one id per UTF-8 byte, the specials as ids >= 256
    out, i = [], 0
    while i < len(text):
        for k, sp in enumerate(SPECIALS):
            if text.startswith(sp, i):
                out.append(256 + k)
                i += len(sp)
                break
        else:
            out.extend(text[i].encode("utf-8"))
            i += 1
    return out
prompts, hseq = {}, 0   # the prompts held by handle
def hold(pids):         # the input thread answers a prompt as soon as it is in, as the engine does
    global hseq
    hseq += 1
    prompts[hseq] = pids
    print(f"PROMPT {hseq} {len(pids)}", flush=True)
def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        l = raw.decode().strip()
        if l == "STOP":
            stop.set()
            continue
        if l.startswith("PROMPT "):                # PROMPT <nbytes> [plain=..] and the text after the line: held at once
            hold(tok(rd.read(int(l.split()[1])).decode()))
            continue
        if l.startswith("PROMPTI"):
            w = l.split()
            hold([int(x) for x in w[-1].split(",")] if len(w) > 1 and w[-1] != "img" else [])
            continue
        lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print("INFO engine=0.0.1" + (" text_prompt=1" if fit >= 2 else "") + (f" batch_slots={fit}" if fit >= 2 else "") +
      (" slot_cache=1" if "--slotcache" in args else "") + (" slot0_solo=1" if s0 else "") +
      (" solo_any_slot=1" if s0 and "--soloany" in args else "") + (" continuous=1" if "--continuous" in args else "") +
      (" lora=1" if lora_mode else ""), flush=True)   # Phase 5: co-advertisement with batch_slots
print(f"READY {ready} stop", flush=True)
LONG = list(b"LONGREPLY")
def reply(ids):            # the rest of the reply after what the prompt already ends with (a request continued)
    ids = [int(x) for x in ids]
    long_one = any(ids[i:i + len(LONG)] == LONG for i in range(len(ids)))
    R = list(b"ok, " + b"la " * 15 + b"done." if long_one else b"ok, done.") + [257]
    k = max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])
    return R[k:]
active = {}          # slot -> [tokens left, max_new, produced, the prompt's ids, every token it will answer]
held_slot = {}       # slot -> the ids its idle conversation holds
def match(b, ids):   # what a slot's idle conversation continues of a prompt: its whole stream when that starts the
    # prompt, else 0 - a shared head alone is another conversation, as the engine reports it
    h = held_slot.get(b, [])
    if h and len(h) < len(ids) and ids[:len(h)] == h:
        return len(h)
    if share_head:              # unless asked: the head it shares, a conversation that holds more than the prompt covers
        k = lcp(h, ids)
        return k if 0 < k < len(ids) - 1 and k < len(h) else 0
    return 0
lp_top = {}          # slot (None: solo) -> the request's logprobs=K
def lp_fields(t, k):
    return f"{t} -0.25" + "".join(f" {t if i == 0 else 32 + i}:{-0.25 - 2 * i}" for i in range(k))
stopped = set()      # BSTOPped slots: they end "cancel"
wins = {}            # slot -> its windows so far (--windows: BDONE and DONE say how many windows the run took)
def window():        # one batch window: every active slot one token
    if fail and len(active) >= 2:     # as the engine: the reason on stdout, then exit code 1
        print("ERR verify batch: layer 34 never rang (graph finished)", flush=True)
        sys.stdout.flush()
        os._exit(1)                       # (the reader thread holds stdin: a normal exit would abort)
    for b in sorted(active):
        left, max_new, produced = active[b][:3]
        got = []
        while True:
            t = left.pop(0) if left else 257
            produced += 1
            got.append(t)
            if t == 257 or produced >= max_new or len(got) >= MULTI:
                break
        if lp_top.get(b) is not None:
            for t2 in got:
                print(f"BP {b} " + lp_fields(t2, lp_top[b]), flush=True)
        print(f"BT {b} " + " ".join(map(str, got)), flush=True)
        wins[b] = wins.get(b, 0) + 1
        if t == 257 or produced >= max_new:
            fin = 'stop' if t == 257 else 'cancel' if b in stopped else 'length'
            stopped.discard(b)
            counts = f" {b + 3} {10 * (b + 1)}" if "--bdone-drafts" in args else ""   # accepted, offered
            if "--draft-counts" in args:      # as the engine: the slot's own windows (not the admission's token)
                counts = f" {produced - 1} {2 * (produced - 1)}"
            if "--windows" in args:
                counts = (counts or " 0 0") + f" {wins.get(b, 0)}"
            wins.pop(b, None)
            print(f"BDONE {b} {produced} {fin} 1.0{counts}", flush=True)
            held_slot[b] = active[b][3] + active[b][4][:produced][:-1]
            del active[b]
        else:
            active[b][:3] = [left, max_new, produced]
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
heads = open(args[args.index("--log") + 1] + ".heads", "a") if "--log" in args else None   # Phase 5: the request heads
while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BYIELD "):
        continue                              # too late: the read it was for has ended
    if line == "STATS":
        continue                              # the console's figures: this stub sends none
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            active[b][1] = 0
            stopped.add(b)
        continue
    if line.startswith("PFREE "):
        prompts.pop(int(line.split()[1]), None)
        if log:
            open(args[args.index("--log") + 1] + ".free", "a").write("PFREE\n")
        continue
    if line.startswith("PMATCH "):
        # item 2: the wire is "PMATCH <handle> <gen>". The fake's slots carry no generation tag, so matching
        # ignores gen's value here (generation filtering is engine-side, covered by C++ tests + real-engine
        # gates); parsing it pins that Python sends the generation - a two-token PMATCH would IndexError here.
        pm = line.split()
        handle = int(pm[1])
        _gen = int(pm[2])   # the <gen> argument is required on the wire now (item 2)
        pids = prompts[handle]
        pairs = " ".join(f"{match(b, pids)}:{len(held_slot.get(b, []))}" for b in range(fit))
        print(f"PMATCH {handle} {pairs}".rstrip(), flush=True)
        continue
    if lora_mode and line.startswith("LORA "):   # Phase 5: LOAD/UNLOAD between requests
        f = line.split()
        if len(f) < 3 or f[1] not in ("LOAD", "UNLOAD"):
            print("LORA ERR expected LOAD <generation> <name> or UNLOAD <generation>", flush=True)
            continue
        gen = int(f[2])
        if f[1] == "LOAD":
            if len(f) != 4:
                print("LORA ERR expected LOAD <generation> <name>", flush=True)
                continue
            if f[3] == "invalid":
                print("LORA ERR invalid PEFT", flush=True)
                continue
            entries[gen] = f[3][0]
        else:
            entries.pop(gen, None)
            selected = 0   # the engine detaches before releasing (change(): set_lora(0) then unload)
        print(f"LORA OK {gen}", flush=True)
        continue
    if line.startswith(("GEN ", "BGEN ", "SGEN ")):
        f = line.split()
        slot = int(f[1]) if f[0] in ("BGEN", "SGEN") else None
        max_new = int(f[2] if slot is not None else f[1])
        bslot = slot if f[0] == "BGEN" else None      # SGEN: a solo run on that slot's own state
        ids = f[-1].split(",")
        if f[-1].startswith("#"):                 # a held prompt, then the ids this run adds after it
            hh, _, more = f[-1][1:].partition("+")
            ids = [str(x) for x in prompts[int(hh)]] + [x for x in more.split(",") if x]
        if heads:                                 # Phase 5: the head as it rode the wire (keys included)
            heads.write(" ".join(f[:-1]) + "\n")
            heads.flush()
        gk = next((int(x[5:]) for x in f if x.startswith("lora=")), None)   # Phase 5: the request's key
        if lora_mode:
            if gk is None:
                if selected:
                    print(f"ERR lora: batch mode runs one adapter generation (generation {selected} is "
                          f"selected); a text request without a lora key would run the base model - send the "
                          f"key, or unload the adapter", flush=True)
                    continue
            elif gk not in entries:
                print("ERR lora: LoRA generation is not loaded", flush=True)
                continue
            else:
                selected = gk   # the bind selects engine-wide (a drained switch; the fake has no in-flight windows)
        if slot is not None:
            held_slot.pop(slot, None)             # the run overwrites what the slot held
        lp = next((int(x[9:]) for x in f if x.startswith("logprobs=")), None)
        lp_top[None] = lp
        if bslot is not None:
            lp_top[bslot] = lp
        if lp is not None and bytes(int(x) & 255 for x in ids).find(b"PIPELINED") >= 0:   # as a layer-split engine
            print("ERR sampling logprobs: pipelined batch groups are not supported", flush=True)
            continue
        if bslot is not None and bwait > 0 and active:   # no KV room beside the running slots: nothing ran
            bwait -= 1
            if log:
                log.write(f"BWAIT {slot}\n"); log.flush()
            print(f"BWAIT {slot}", flush=True)
            continue
        if bytes(int(x) & 255 for x in ids).find(b"REFUSEME") >= 0:   # refused up front, then idle (no DONE)
            print("ERR refused: images are not enabled", flush=True)
            continue
        if holdme and root is not None and bytes(int(x) & 255 for x in ids).find(b"HOLDME") >= 0:
            (root / "held").touch()               # Phase 5: park while the test holds the pin
            end = time.monotonic() + 10
            while not (root / "release").exists() and time.monotonic() < end:
                time.sleep(0.01)
        if log:
            log.write(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}\n"); log.flush()
        toks = reply(ids)
        if lora_mode and gk is not None:          # Phase 5: the reply reflects the bound generation
            toks = [ord(entries[gk]), 257]
        reused = min(max([lcp([int(x) for x in ids], h) for h in held], default=0), len(ids) - 1) if keep else 0
        if s0:
            src = [sstore.get(slot, [])] if slot is not None else list(sstore.values())
            reused = min(max([lcp([int(x) for x in ids], h) for h in src], default=0), len(ids) - 1)
        stop.clear()
        # the prompt read: CH tokens a chunk, a PP line each; a BYIELD <s> gives way at a chunk boundary
        given = None
        for q in range(CH * (reused // CH + 1) if s0 else CH, len(ids) - 1, CH):
            time.sleep(STEP / 2)
            if not nopp:
                print(f"PP {q} {len(ids)} 1 1", flush=True)
            held = []
            while True:
                try:
                    l2 = lines.get_nowait()
                except queue.Empty:
                    break
                if l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None:
                        given = (ys, q)
                else:
                    held.append(l2)
            for l2 in held:
                lines.put(l2)
            if given:
                break
            if active and (q // CH) % 4 == 0:     # the slots decode between the prompt's chunks (as the engine)
                window()
        if given:
            if log:
                log.write(f"YIELD {given[0]} {given[1]}\n"); log.flush()
            if slot is not None:
                held_slot[slot] = [int(x) for x in ids][:given[1]]     # the part read so far stays in the slot
            print(f"YIELDED {given[0]} {given[1]}", flush=True)
            print(f"DONE 0 {len(ids)} 5.0 0.0 cancel 0 0 0", flush=True)
            if bslot is not None:
                print(f"BADM {slot} 0", flush=True)
            continue
        n = 1 if bslot is not None else max_new
        out = 0
        for t in toks[:n]:
            if stop.is_set():
                break
            if lp is not None:
                print("P " + lp_fields(t, lp), flush=True)
            print(f"T {t}", flush=True)
            out += 1
            time.sleep(STEP)
        fin = "stop" if out and toks[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
        dc = f"{out} {2 * out}" if "--draft-counts" in args and bslot is None else "0 0"   # a solo run drafts
        mine_ids = [int(x) for x in ids]
        pm = (0.4 if any(mine_ids[:len(h)] == h for h in seen) else 500.0) if pms else 5.0
        seen.append(mine_ids)
        win = f" 0 0 0 0 0.0 {len(ids) - reused} 0 {-(-out // MULTI)}" if "--windows" in args else ""   # a solo window keeps MULTI
        print(f"DONE {out} {len(ids)} {pm} {out * STEP * 1000:.1f} {fin} {dc} {reused}{win}", flush=True)
        if slot is not None and bslot is None:         # a solo run in a slot keeps its conversation there
            held_slot[slot] = [int(x) for x in ids] + toks[:out][:-1]
        if s0:
            sstore[0 if slot is None else slot] = [int(x) for x in ids] + toks[:-1]
        if keep:
            mine = [int(x) for x in ids] + toks[:out]
            held[:] = [h for h in held if mine[:len(h)] != h] + [mine]
        if bslot is not None:
            cont = fin == "length" and max_new > 1
            if cont:
                active[slot] = [toks[1:], max_new, 1, [int(x) for x in ids], toks]
            else:
                held_slot[slot] = [int(x) for x in ids] + toks[:out][:-1]
            print(f"BADM {slot} {1 if cont else 0}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:20], flush=True)
        continue
    window()
sys.stdout.flush()
os._exit(0)
'''


class BatchLoRA(unittest.TestCase):
    """The real ProcessEngine and Service over HTTP, the batch+LoRA fake behind them."""

    def start(self, slots=4, holdme=False):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "adapters"
        for name in ("A", "B", "invalid"):
            d = self.root / name
            d.mkdir(parents=True)
            (d / "adapter_config.json").write_text("{}")
            (d / "adapter_model.safetensors").write_bytes(b"fixture")
        script = Path(self.tmp.name) / "fake_engine.py"
        script.write_text(FAKE_BATCH_LORA, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        extra = ["--lora-root", str(self.root), "--lora", "--max-running", str(slots), "--fit", str(slots),
                 "--log", str(self.log)]
        if holdme:
            extra.append("--holdme")
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = ProcessEngine("basalt", extra)
        self.addCleanup(self.engine.close)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def call(self, path, body=None, expect=200):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code != expect:
                self.fail(f"{path}: expected {expect}, got {e.code}: {e.read().decode()[:300]}")
            return e.code, json.loads(e.read().decode())

    def chat(self, text="hello", lora=None, max_tokens=64):
        body = {"model": "basalt", "messages": [{"role": "user", "content": text}],
                "max_tokens": max_tokens, "reasoning_effort": "none"}
        if lora is not None:
            body["lora"] = lora
        status, out = self.call(CHAT, body)
        self.assertEqual(status, 200, out)
        return out

    def heads(self):
        p = Path(str(self.log) + ".heads")
        return p.read_text().splitlines() if p.exists() else []

    def test_load_and_list_with_batch_advertisement(self):
        self.start()
        self.assertEqual(self.engine.info.get("lora"), 1)          # co-advertisement parsed
        self.assertEqual(self.engine.batch, 4)                     # batch_slots parsed alongside it
        status, out = self.call(LOAD, {"lora_name": "A"})
        self.assertEqual((status, out), (200, {"lora_name": "A", "generation": 1}))
        status, out = self.call(LIST)
        self.assertEqual(out["data"], [{"lora_name": "A", "generation": 1}])

    def test_keyed_request_carries_the_key_and_reflects_the_generation(self):
        self.start()
        self.call(LOAD, {"lora_name": "A"})
        out = self.chat(lora="A")
        self.assertEqual(out["choices"][0]["message"]["content"], "A")   # one token of the adapter's character
        self.assertTrue(any("lora=1" in h for h in self.heads()), self.heads())

    def test_concurrent_requests_share_one_adapter(self):
        self.start(slots=4)
        self.call(LOAD, {"lora_name": "A"})
        results = []
        def one():
            results.append(self.chat(lora="A")["choices"][0]["message"]["content"])
        threads = [threading.Thread(target=one) for _ in range(3)]
        for t in threads: t.start()
        for t in threads: t.join(timeout=30)
        # Wiring proof, not token accounting: every concurrent request completed on the adapter
        # (content starts with the adapter's character; the base reply starts with "o").  The fake's
        # bare-T-line accounting across the BGEN admission/window boundary is approximate under
        # ultra-fast concurrent requests (a crossed admission token can double a character);
        # token-exact batched-vs-solo equality is the real engine's gate (design test 2a/2b).
        self.assertEqual(len(results), 3, results)
        self.assertTrue(all(c.startswith("A") for c in results), results)
        keyed = [h for h in self.heads() if "lora=1" in h]
        self.assertGreaterEqual(len(keyed), 3, self.heads())   # the key rode every concurrent request

    def test_unload_while_a_request_holds_it_is_409(self):
        self.start(holdme=True)
        self.call(LOAD, {"lora_name": "A"})
        done = threading.Event()
        def held_request():
            self.chat("HOLDME please continue", lora="A")
            done.set()
        t = threading.Thread(target=held_request)
        t.start()
        deadline = time.monotonic() + 10
        while not (self.root / "held").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue((self.root / "held").exists(), "the request never reached the engine's hold")
        status, _ = self.call(UNLOAD, {"lora_name": "A"}, expect=409)   # the pin holds the adapter
        self.assertEqual(status, 409)
        (self.root / "release").touch()
        t.join(timeout=30)
        self.assertTrue(done.is_set())
        status, out = self.call(UNLOAD, {"lora_name": "A"})
        self.assertEqual((status, out), (200, {"lora_name": "A", "generation": 1}))

    def test_keyless_text_is_refused_while_a_generation_is_selected(self):
        self.start()
        self.call(LOAD, {"lora_name": "A"})
        self.assertEqual(self.chat(lora="A")["choices"][0]["message"]["content"], "A")   # selects gen 1
        status, out = self.call(CHAT, {"model": "basalt", "max_tokens": 16,
                                       "messages": [{"role": "user", "content": "hello"}]}, expect=400)
        self.assertEqual(status, 400)                              # a request fault (REQUEST_ERRS "lora: ")
        self.assertIn("batch mode runs one adapter generation", json.dumps(out))

    def test_keyless_works_after_the_adapter_is_unloaded(self):
        self.start()
        self.call(LOAD, {"lora_name": "A"})
        self.assertEqual(self.chat(lora="A")["choices"][0]["message"]["content"], "A")
        self.call(UNLOAD, {"lora_name": "A"})                      # detaches (selected=0) and drops the entry
        self.assertEqual(self.chat()["choices"][0]["message"]["content"], "ok, done.")   # the base reply

    def test_keyed_batch_chat_sends_pmatch_with_generation(self):
        # item 2: PMATCH is generation-aware now - the Python batch layer sends "PMATCH <handle> <gen>" under
        # runtime LoRA (the wire carries the request's generation; the engine's matcher skips slots tagged for a
        # different generation). The fake parses gen (fails if Python forgot it) and answers with matches, so keyed
        # chat succeeds. This INVERTS the old "never send PMATCH" pin, which was for the pre-item-2 engine that
        # refused PMATCH under LoRA ("PMATCH is unavailable with runtime LoRA").
        self.start()
        self.call(LOAD, {"lora_name": "A"})
        self.assertEqual(self.chat(lora="A")["choices"][0]["message"]["content"], "A")
        self.assertEqual(self.chat(lora="A")["choices"][0]["message"]["content"], "A")   # second turn too

    def test_unloaded_generation_is_not_loadable_key(self):
        self.start()
        self.call(LOAD, {"lora_name": "A"})
        self.chat(lora="A")
        self.call(UNLOAD, {"lora_name": "A"})
        # re-registering the same name gets a NEW generation (retired generations are never reused)
        status, out = self.call(LOAD, {"lora_name": "A"})
        self.assertEqual((status, out), (200, {"lora_name": "A", "generation": 2}))
        self.assertEqual(self.chat(lora="A")["choices"][0]["message"]["content"], "A")


if __name__ == "__main__":
    unittest.main()